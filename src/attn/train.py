"""Contrastive pretraining: EEG <-> cardiac (and optionally GSR).

    python -m attn.train --config configs/pretrain.yaml
    python -m attn.train --config configs/smoke.yaml        # 5 steps on CPU

Writes runs/<name>/seed<k>/{last.pt, history.json, training.json}. Re-running resumes from
last.pt, which matters on Kaggle where a session can stop at 12 h.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from attn.common import REPO, cfg, runs_dir, seed_everything, write_json
from attn.encoders import BodyEncoder, EEGEncoder, augment_eeg
from attn.loss import MaskedInfoNCE
from attn.metrics import rank_of_target, retrieval_report
from attn.windows import GroupBatchSampler, Store, negative_mask, pretrain_mask


def build_models(n_channels: int, modalities: list[str], temperature: float):
    m = {"eeg": EEGEncoder(n_channels), "cardiac": BodyEncoder(in_ch=2)}
    if "gsr" in modalities:
        m["gsr"] = BodyEncoder(in_ch=1)
    m["loss_cardiac"] = MaskedInfoNCE(temperature)
    if "gsr" in modalities:
        m["loss_gsr"] = MaskedInfoNCE(temperature)
    return torch.nn.ModuleDict(m)


def make_batch(store: Store, win, idx: np.ndarray, with_gsr: bool, gsr_lag: float):
    rows = win.iloc[idx]
    eeg = np.stack([store.eeg(r, t) for r, t in zip(rows["rec_id"], rows["start"])]).astype(np.float32)
    car = np.stack([store.body(r, t, "ibi_z") for r, t in zip(rows["rec_id"], rows["start"])])
    out = {"eeg": torch.from_numpy(eeg), "cardiac": torch.from_numpy(car.astype(np.float32)),
           "groups": rows["group"].to_numpy(), "rec": rows["rec_id"].to_numpy(),
           "start": rows["start"].to_numpy(float)}
    if with_gsr:
        g = [store.body(r, t, "gsr_z", lag=gsr_lag) for r, t in zip(rows["rec_id"], rows["start"])]
        has = np.array([x is not None for x in g])
        out["gsr_rows"] = np.flatnonzero(has)
        if has.any():
            out["gsr"] = torch.from_numpy(np.stack([x for x in g if x is not None]).astype(np.float32))
    return out


@torch.no_grad()
def embed_pairs(models, store, win, device, batch: int = 256):
    """Projection-space embeddings for EEG and cardiac of every row in `win`."""
    models.eval()
    ze, zc = [], []
    for a in range(0, len(win), batch):
        b = make_batch(store, win, np.arange(a, min(a + batch, len(win))), False, 0.0)
        ze.append(models["eeg"](b["eeg"].to(device))[1].float().cpu())
        zc.append(models["cardiac"](b["cardiac"].to(device))[1].float().cpu())
    return torch.cat(ze).numpy(), torch.cat(zc).numpy()


def within_group_retrieval(models, store, win, device) -> dict:
    """EEG -> cardiac retrieval, ranked only among windows of the same person-session."""
    if len(win) == 0:
        return {}
    ze, zc = embed_pairs(models, store, win.reset_index(drop=True), device)
    ranks, chance = [], []
    for g in win["group"].unique():
        ix = np.flatnonzero(win["group"].to_numpy() == g)
        if len(ix) < 5:
            continue
        ranks.append(rank_of_target(ze[ix], zc[ix], np.arange(len(ix))))
        chance.append(np.full(len(ix), (len(ix) + 1) / 2))
    rep = retrieval_report(np.concatenate(ranks))
    rep["chance_median_rank"] = float(np.median(np.concatenate(chance)))
    return rep


def train_one(conf: dict, seed: int, store: Store | None = None) -> Path:
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = runs_dir() / conf["name"] / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    store = store or Store()
    w = cfg()["windows"]
    with_gsr = "gsr" in conf["modalities"]

    win = store.windows
    ok_body = store.has_body(win, "ibi_z", conf["min_cardiac_valid"])
    train = win[pretrain_mask(win) & ok_body].reset_index(drop=True)
    val = win[(win["dataset"] == "cogbci") & win["session"].isin(conf["val_sessions"]) & ok_body]
    val = val.reset_index(drop=True)
    print(f"train windows {len(train)} in {train['group'].nunique()} groups | val windows {len(val)}")

    n_ch = next(iter(store.data.values()))["eeg"].shape[0]
    models = build_models(n_ch, conf["modalities"], conf["temperature"]).to(device)
    opt = torch.optim.AdamW(models.parameters(), lr=conf["lr"], weight_decay=conf["weight_decay"])
    sampler = GroupBatchSampler(train["group"].to_numpy(), conf["groups_per_batch"], conf["per_group"], seed)
    steps_per_epoch = min(len(sampler), conf.get("max_steps", 10**9))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, conf["lr"], total_steps=conf["epochs"] * steps_per_epoch,
                                                pct_start=0.1)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, history = 0, []
    ckpt = out / "last.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        models.load_state_dict(state["models"]); opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"]); scaler.load_state_dict(state["scaler"])
        start_epoch, history = state["epoch"] + 1, state["history"]
        print(f"resumed from epoch {start_epoch}")

    t0 = time.time()
    for epoch in range(start_epoch, conf["epochs"]):
        models.train()
        sampler.seed = seed * 1000 + epoch
        sampler.rng = np.random.default_rng(sampler.seed)
        losses = []
        for step, idx in enumerate(sampler):
            if step >= steps_per_epoch:
                break
            b = make_batch(store, train, idx, with_gsr, w["gsr_lag"])
            x = b["eeg"].to(device, non_blocking=True)
            if conf.get("augment"):
                x = augment_eeg(x)
            mask = torch.from_numpy(negative_mask(b["groups"], b["rec"], b["start"], w["neg_exclusion"])).to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                _, ze = models["eeg"](x)
                _, zc = models["cardiac"](b["cardiac"].to(device))
                loss = models["loss_cardiac"](ze, zc, mask)
                if with_gsr and len(b["gsr_rows"]) >= 4:
                    r = torch.from_numpy(b["gsr_rows"]).to(device)
                    _, zg = models["gsr"](b["gsr"].to(device))
                    loss = loss + conf.get("gsr_weight", 0.5) * models["loss_gsr"](ze[r], zg, mask[r][:, r])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(models.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            losses.append(loss.item())
        rec = {"epoch": epoch, "loss": float(np.mean(losses)) if losses else None,
               "temperature": float(1 / models["loss_cardiac"].logit_scale.exp().item()),
               "val_retrieval": within_group_retrieval(models, store, val, device),
               "elapsed_s": round(time.time() - t0, 1)}
        history.append(rec)
        print(f"epoch {epoch}: loss {rec['loss']:.4f}  val {rec['val_retrieval']}", flush=True)
        torch.save({"models": models.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "history": history,
                    "conf": conf, "n_channels": n_ch}, ckpt)

    write_json(out / "history.json", history)
    write_json(out / "training.json", {
        "config": conf, "seed": seed, "train_windows": len(train), "train_groups": int(train["group"].nunique()),
        "val_windows": len(val), "device": torch.cuda.get_device_name(0) if use_amp else "CPU",
        "params": sum(p.numel() for p in models.parameters()), "torch": torch.__version__,
        "date": time.strftime("%Y-%m-%d"),
    })
    return out


def load_trained(run_dir: Path, device="cpu"):
    state = torch.load(Path(run_dir) / "last.pt", map_location=device, weights_only=False)
    models = build_models(state["n_channels"], state["conf"]["modalities"], state["conf"]["temperature"])
    models.load_state_dict(state["models"])
    return models.to(device).eval()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pretrain.yaml")
    args = ap.parse_args()
    path = Path(args.config)
    conf = yaml.safe_load((path if path.exists() else REPO / path).read_text())
    store = Store()
    for k in range(conf.get("num_seeds", 1)):
        print("run ->", train_one(conf, conf["seed"] + k, store))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
