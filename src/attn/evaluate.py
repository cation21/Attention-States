"""Frozen-encoder readouts, baselines and the aperiodic analysis.

    python -m attn.evaluate --run runs/eeg_cardiac/seed13

Every readout is a standardised logistic regression on frozen features; no encoder is retrained.
Feature sets compared on each task:
  contrastive   EEG encoder features after pretraining (256-d)
  random_init   the same encoder with untrained weights (does pretraining matter?)
  periodic      FOOOF-style periodic band power per region (the 2023 cross-day baseline)
  raw_psd       raw log band power per region
  alpha         posterior alpha power alone
  heart / gaze  cheap-sensor baselines (phone dataset)
Writes <run>/results.json and <run>/RESULTS.md.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from attn.common import processed_dir, seed_everything, splits, write_json
from attn.metrics import balanced_accuracy
from attn.train import build_models, load_trained, within_group_retrieval
from attn.windows import Store


@torch.no_grad()
def eeg_features(model, store: Store, win: pd.DataFrame, device, batch: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for a in range(0, len(win), batch):
        rows = win.iloc[a: a + batch]
        x = np.stack([store.eeg(r, t) for r, t in zip(rows["rec_id"], rows["start"])]).astype(np.float32)
        out.append(model(torch.from_numpy(x).to(device))[0].float().cpu().numpy())
    return np.concatenate(out)


def clf():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))


def loso(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict:
    ok = np.isfinite(X).all(1)
    X, y, groups = X[ok], y[ok], groups[ok]
    if len(np.unique(y)) < 2 or len(np.unique(groups)) < 3:
        return {"n": int(len(y)), "note": "too few classes or groups"}
    pred = cross_val_predict(clf(), X, y, groups=groups, cv=LeaveOneGroupOut())
    per = [balanced_accuracy(y[groups == g], pred[groups == g]) for g in np.unique(groups)
           if len(np.unique(y[groups == g])) == 2]
    return {"balanced_acc": balanced_accuracy(y, pred), "per_subject_mean": float(np.mean(per)) if per else None,
            "n": int(len(y)), "n_subjects": int(len(np.unique(groups)))}


def cross_session(X, y, subj, sess, train_s, test_s) -> dict:
    """Train on session `train_s`, test on `test_s`: per subject, and pooled over subjects."""
    ok = np.isfinite(X).all(1)
    per = []
    for s in np.unique(subj):
        tr = ok & (subj == s) & (sess == train_s)
        te = ok & (subj == s) & (sess == test_s)
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        m = clf().fit(X[tr], y[tr])
        per.append(balanced_accuracy(y[te], m.predict(X[te])))
    tr, te = ok & (sess == train_s), ok & (sess == test_s)
    pooled = None
    if len(np.unique(y[tr])) == 2 and len(np.unique(y[te])) == 2:
        pooled = balanced_accuracy(y[te], clf().fit(X[tr], y[tr]).predict(X[te]))
    return {"per_subject_mean": float(np.mean(per)) if per else None,
            "per_subject_sd": float(np.std(per)) if per else None, "n_subjects": len(per),
            "pooled": pooled, "chance": 0.5}


def explained_variance(E: np.ndarray, target: np.ndarray, groups: np.ndarray) -> float | None:
    """Cross-validated R^2 (grouped by subject) of a ridge regression from embedding to target."""
    ok = np.isfinite(target) & np.isfinite(E).all(1)
    if ok.sum() < 30 or len(np.unique(groups[ok])) < 3:
        return None
    k = min(5, len(np.unique(groups[ok])))
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13)))
    pred = cross_val_predict(model, E[ok], target[ok], groups=groups[ok], cv=GroupKFold(k))
    t = target[ok]
    return float(1 - np.sum((t - pred) ** 2) / np.sum((t - t.mean()) ** 2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    seed_everything(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = Store()
    win = store.windows.copy()
    feats = pd.read_parquet(processed_dir() / "features.parquet")
    win = win.merge(feats, on=["rec_id", "start"], how="left")

    trained = load_trained(run, device)
    rand = build_models(trained["eeg"].spatial[0].in_channels, ["cardiac"], 0.07).to(device)
    sets = {
        "contrastive": eeg_features(trained["eeg"], store, win, device),
        "random_init": eeg_features(rand["eeg"], store, win, device),
        "periodic": win.filter(regex=r"^per_").to_numpy(float),
        "raw_psd": win.filter(regex=r"^raw_").to_numpy(float),
        "alpha": win[["alpha_posterior"]].to_numpy(float),
    }
    if win.filter(regex=r"^hr_").shape[1]:
        sets["heart"] = win.filter(regex=r"^hr_").to_numpy(float)
    if win.filter(regex=r"^gz_").shape[1]:
        sets["gaze"] = win.filter(regex=r"^gz_").to_numpy(float)
    np.save(run / "embeddings_contrastive.npy", sets["contrastive"])
    win[["rec_id", "start", "dataset", "subject", "session", "task", "label"]].to_parquet(run / "embedding_index.parquet")

    ev = splits()["evaluation"]
    res: dict = {}
    subj, sess = win["subject"].to_numpy(), win["session"].to_numpy()

    # 1. phone use vs nature video (leave one person out)
    m = (win["dataset"] == "phone").to_numpy()
    y = (win.loc[m, "label"] == "phone").astype(int).to_numpy()
    res["phone_vs_video"] = {k: loso(X[m], y, subj[m]) for k, X in sets.items()}

    # 2. reels vs gaming during phone use (between-person label, leave one person out)
    app = ev["reels_vs_gaming"]["app_types"]
    m = ((win["dataset"] == "phone") & (win["label"] == "phone") & win["meta_app_type"].isin(list(app))).to_numpy() \
        if "meta_app_type" in win else np.zeros(len(win), bool)
    y = win.loc[m, "meta_app_type"].map(app).to_numpy() if m.any() else np.array([])
    res["reels_vs_gaming"] = {k: loso(X[m], y, subj[m]) for k, X in sets.items()} if m.any() else {}

    # 3. N-back 0 vs 2, train session 1 -> test session 3
    nb = ev["nback_cross_session"]
    m = ((win["dataset"] == "cogbci") & win["label"].isin(list(nb["classes"]))).to_numpy()
    y = win.loc[m, "label"].map(nb["classes"]).to_numpy()
    res["nback_cross_session"] = {k: cross_session(X[m], y, subj[m], sess[m], nb["train_session"], nb["test_session"])
                                  for k, X in sets.items() if k not in ("gaze",)}

    # 4. mind wandering vs focus from pre-probe windows (zero-shot encoder, leave one person out)
    mw = ev["mind_wandering"]
    m = ((win["dataset"] == "meditation") & win["mw"].notna()).to_numpy() if "mw" in win else np.zeros(len(win), bool)
    if m.any():
        r = win.loc[m, "mw"].to_numpy()
        keep = (r <= mw["focus_mw_max"]) | (r >= mw["wander_mw_min"])
        idx = np.flatnonzero(m)[keep]
        y = (r[keep] >= mw["wander_mw_min"]).astype(int)
        res["mind_wandering"] = {k: loso(X[idx], y, subj[idx]) for k, X in sets.items() if k not in ("gaze",)}

    # 5. how much of the exponent / alpha peak each embedding carries, per dataset
    res["aperiodic_r2"] = {}
    for ds in win["dataset"].unique():
        m = (win["dataset"] == ds).to_numpy()
        res["aperiodic_r2"][ds] = {
            k: {t: explained_variance(sets[k][m], win.loc[m, t].to_numpy(float), subj[m])
                for t in ["aperiodic_exponent", "alpha_peak_power"]}
            for k in ("contrastive", "random_init")}

    # 6. pretraining sanity: EEG -> heart retrieval on held-out week 3
    held = win[(win["dataset"] == "cogbci") & (win["session"] == nb["test_session"])]
    held = held[store.has_body(held, "ibi_z", 0.8)]
    res["retrieval_week3"] = within_group_retrieval(trained, store, held, device)

    write_json(run / "results.json", res)
    (run / "RESULTS.md").write_text(to_markdown(res))
    print(to_markdown(res))
    return 0


def to_markdown(res: dict) -> str:
    def fmt(v):
        return "-" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)
    lines = ["# Results", ""]
    for task, key in [("phone_vs_video", "balanced_acc"), ("reels_vs_gaming", "balanced_acc"),
                      ("nback_cross_session", "per_subject_mean"), ("mind_wandering", "balanced_acc")]:
        if not res.get(task):
            continue
        lines += [f"## {task}", "", "| features | score | detail |", "|---|---|---|"]
        for k, r in res[task].items():
            extra = ", ".join(f"{a}={fmt(b)}" for a, b in r.items() if a != key)
            lines.append(f"| {k} | {fmt(r.get(key))} | {extra} |")
        lines.append("")
    lines += ["## aperiodic_r2 (cross-validated R^2 from embedding)", "",
              "| dataset | features | exponent | alpha peak |", "|---|---|---|---|"]
    for ds, d in res.get("aperiodic_r2", {}).items():
        for k, r in d.items():
            lines.append(f"| {ds} | {k} | {fmt(r['aperiodic_exponent'])} | {fmt(r['alpha_peak_power'])} |")
    lines += ["", "## retrieval_week3 (EEG -> heart, within person-session)", "",
              ", ".join(f"{a}={fmt(b)}" for a, b in res.get("retrieval_week3", {}).items()), ""]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
