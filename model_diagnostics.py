"""复算报告 5.4 节引用的模型诊断指标，并核对 results/compas_reproducibility.json。

输出：
  - 训练集（1,000 人）AUC、Brier；
  - 有限总体（4,278 人）AUC、Brier；
  - 有限总体 10 等宽分箱 ECE（以及非空箱数）。

运行：python model_diagnostics.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
RACES = ["African-American", "Caucasian"]
TRAIN_N = 1000
SPLIT_SEED = 20261221


def main() -> None:
    raw = pd.read_csv(ROOT / "data" / "compas-scores-two-years.csv")
    mask = (
        raw["days_b_screening_arrest"].between(-30, 30)
        & (raw["is_recid"] != -1)
        & (raw["c_charge_degree"] != "O")
        & (raw["score_text"] != "NA")
    )
    base = raw.loc[mask & raw["race"].isin(RACES)].copy().reset_index(drop=True)

    train_idx, holdout_idx = train_test_split(
        np.arange(len(base)),
        train_size=TRAIN_N,
        random_state=SPLIT_SEED,
        stratify=base["two_year_recid"].to_numpy(),
    )
    train = base.iloc[train_idx].copy()
    holdout = base.iloc[holdout_idx].copy()

    model = Pipeline([
        ("scale", StandardScaler()),
        ("logistic", LogisticRegression(
            solver="lbfgs", max_iter=2000, random_state=SPLIT_SEED,
        )),
    ])
    model.fit(train[["decile_score"]], train["two_year_recid"])

    diagnostics = {}
    for name, df in [("train", train), ("holdout", holdout)]:
        y = df["two_year_recid"].to_numpy(dtype=float)
        p = model.predict_proba(df[["decile_score"]])[:, 1]
        diagnostics[name] = {
            "auc": float(roc_auc_score(y, p)),
            "brier": float(np.mean((p - y) ** 2)),
            "n": int(len(df)),
        }

    y = holdout["two_year_recid"].to_numpy(dtype=float)
    p = model.predict_proba(holdout[["decile_score"]])[:, 1]
    bins = np.clip(np.floor(p * 10).astype(int), 0, 9)
    ece = sum(
        float((bins == b).mean()) * abs(float(y[bins == b].mean()) - float(p[bins == b].mean()))
        for b in np.unique(bins)
    )
    diagnostics["holdout"]["ece_10_equal_width"] = float(ece)
    diagnostics["holdout"]["ece_n_bins_nonempty"] = int(len(np.unique(bins)))

    print(json.dumps(diagnostics, ensure_ascii=False, indent=2))
    print(
        "报告四舍五入：训练 AUC 0.703 / Brier 0.217；"
        "有限总体 AUC 0.713 / Brier 0.215 / ECE 0.017"
    )

    meta_path = ROOT / "results" / "compas_reproducibility.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    stored = metadata.get("model_diagnostics")
    if stored is not None:
        for name in ("train", "holdout"):
            assert stored[name]["n"] == diagnostics[name]["n"]
            for key in ("auc", "brier"):
                assert np.isclose(
                    stored[name][key], diagnostics[name][key], atol=1e-9, rtol=1e-9
                ), (name, key)
        assert (
            stored["holdout"]["ece_n_bins_nonempty"]
            == diagnostics["holdout"]["ece_n_bins_nonempty"]
        )
        assert np.isclose(
            stored["holdout"]["ece_10_equal_width"],
            diagnostics["holdout"]["ece_10_equal_width"],
            atol=1e-9,
            rtol=1e-9,
        )
        print("PASS: 与 compas_reproducibility.json 的 model_diagnostics 一致。")


if __name__ == "__main__":
    main()
