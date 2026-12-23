"""独立核验 compas_validation.py 的数据、真值、逐 trial 结果与汇总表。

运行：python verify_compas_validation.py
本脚本不调用 compas_validation.py 的函数，避免用同一套计算逻辑自我验证。
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
RACES = ["African-American", "Caucasian"]
AGES = ["Less than 25", "25 - 45", "Greater than 45"]
SEXES = ["Female", "Male"]


def close(a, b, tol=1e-12):
    assert np.isclose(float(a), float(b), atol=tol, rtol=tol), (a, b)


def ids(value):
    if pd.isna(value) or value == "":
        return []
    return [int(x) for x in str(value).split(";")]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


raw = pd.read_csv(ROOT / "data" / "compas-scores-two-years.csv")
assert raw.shape == (7214, 53)
assert raw.id.is_unique and not raw.duplicated().any()
mask = (
    raw.days_b_screening_arrest.between(-30, 30)
    & (raw.is_recid != -1)
    & (raw.c_charge_degree != "O")
    & (raw.score_text != "NA")
)
filtered = raw.loc[mask].copy()
assert len(filtered) == 6172
base = filtered.loc[filtered.race.isin(RACES)].copy().reset_index(drop=True)
assert len(base) == 5278
required = ["race", "age_cat", "sex", "decile_score", "two_year_recid"]
assert not base[required].isna().any().any()

split = pd.read_csv(RES / "compas_split_assignments.csv")
assert len(split) == 5278 and split.id.is_unique
assert set(split.id) == set(base.id)
assert set(split.split) == {"train", "finite_population"}
train_idx, holdout_idx = train_test_split(
    np.arange(len(base)), train_size=1000, random_state=20261221,
    stratify=base.two_year_recid.to_numpy(),
)
expected_train = set(base.iloc[train_idx].id)
expected_holdout = set(base.iloc[holdout_idx].id)
assert set(split.loc[split.split == "train", "id"]) == expected_train
assert set(split.loc[split.split == "finite_population", "id"]) == expected_holdout
assert len(expected_train) == 1000 and len(expected_holdout) == 4278
assert not expected_train & expected_holdout

pred = pd.read_csv(RES / "compas_holdout_predictions.csv")
assert len(pred) == 4278 and pred.id.is_unique
assert set(pred.id) == expected_holdout
merged = pred.merge(base[["id"] + required], on="id", suffixes=("", "_raw"), validate="one_to_one")
assert len(merged) == len(pred)
for col in required:
    assert merged[col].equals(merged[col + "_raw"]), col
assert np.array_equal(pred.high_risk.to_numpy(), (pred.prediction_probability >= 0.5).astype(int))
assert np.array_equal(pred.high_risk.to_numpy(), (pred.decile_score >= 5).astype(int))
assert np.allclose(pred.brier_loss, (pred.prediction_probability - pred.two_year_recid) ** 2)

truth = pd.read_csv(RES / "compas_ground_truth.csv")
assert len(truth) == 24
truth_map = {}
for metric in ["brier", "fpr"]:
    pop = pred if metric == "brier" else pred.loc[pred.two_year_recid == 0].copy()
    epsilon = 0.0 if metric == "brier" else 0.05
    loss = pop.brier_loss.to_numpy() if metric == "brier" else pop.high_risk.to_numpy()
    theta = float(loss.mean())
    assert len(pop) == (4278 if metric == "brier" else 2265)
    group_id = 0
    alternatives = set()
    for race in RACES:
        for age in AGES:
            for sex in SEXES:
                select = (pop.race == race) & (pop.age_cat == age) & (pop.sex == sex)
                values = loss[select.to_numpy()]
                assert len(values) > 0 and np.var(values, ddof=1) > 0
                delta = float(values.mean() - theta)
                row = truth.loc[(truth.metric == metric) & (truth.group_id == group_id)]
                assert len(row) == 1
                row = row.iloc[0]
                assert row.group == f"{race} | {age} | {sex}"
                assert int(row.group_n) == len(values)
                close(row.theta_population, theta)
                close(row.group_loss_mean, values.mean())
                close(row.group_loss_variance, np.var(values, ddof=1))
                close(row.delta_population, delta)
                assert bool(row.is_alternative) == (delta > epsilon)
                if delta > epsilon:
                    alternatives.add(group_id)
                group_id += 1
    assert group_id == 12
    truth_map[metric] = {"theta": theta, "alternatives": alternatives, "epsilon": epsilon}
assert len(truth_map["brier"]["alternatives"]) == 8
assert len(truth_map["fpr"]["alternatives"]) == 5

trials = pd.read_csv(RES / "compas_real_trials.csv")
results = pd.read_csv(RES / "compas_real_results.csv")
assert len(trials) == 800 and len(results) == 8
assert not trials.duplicated(["metric", "n", "trial"]).any()
for metric in ["brier", "fpr"]:
    alternatives = truth_map[metric]["alternatives"]
    for n in [800, 1600]:
        block = trials.loc[(trials.metric == metric) & (trials.n == n)].sort_values("trial")
        assert len(block) == 200
        assert block.trial.tolist() == list(range(200))
        metric_idx = ["brier", "fpr"].index(metric)
        n_idx = [800, 1600].index(n)
        expected_seeds = 21_000_000 + metric_idx * 1_000_000 + n_idx * 10_000 + np.arange(200)
        assert np.array_equal(block.seed.to_numpy(), expected_seeds)
        assert (block.known_empty_groups == 0).all()
        assert (block.known_small_groups_le_25 >= 0).all()
        for mode in ["known", "estimated"]:
            total_flags = total_false = 0
            for row in block.itertuples(index=False):
                flagged = set(ids(getattr(row, f"{mode}_flagged_group_ids")))
                false = set(ids(getattr(row, f"{mode}_false_group_ids")))
                flags = int(getattr(row, f"{mode}_flags"))
                false_n = int(getattr(row, f"{mode}_false_flags"))
                assert len(flagged) == flags and len(false) == false_n
                assert false == flagged - alternatives
                assert all(g not in alternatives for g in false)
                expected_fdp = false_n / flags if flags else 0.0
                expected_power = len(flagged & alternatives) / len(alternatives)
                close(getattr(row, f"{mode}_fdp"), expected_fdp)
                close(getattr(row, f"{mode}_power"), expected_power)
                total_flags += flags
                total_false += false_n
            summary = results.loc[
                (results.metric == metric) & (results.n == n) & (results["mode"] == mode)
            ]
            assert len(summary) == 1
            summary = summary.iloc[0]
            close(summary.total_flags, total_flags)
            close(summary.total_false_flags, total_false)
            close(summary.mean_flags, block[f"{mode}_flags"].mean())
            close(summary.mean_false_flags, block[f"{mode}_false_flags"].mean())
            close(summary.mean_fdp, block[f"{mode}_fdp"].mean())
            close(summary.mean_power, block[f"{mode}_power"].mean())
            close(summary.pooled_fdr, total_false / total_flags if total_flags else 0.0)
            close(summary.mean_sample_theta, block.sample_theta.mean())
        known = results.loc[(results.metric == metric) & (results.n == n) & (results["mode"] == "known")].iloc[0]
        estimated = results.loc[(results.metric == metric) & (results.n == n) & (results["mode"] == "estimated")].iloc[0]
        for field, delta_prefix in [("flags", "delta_flags"), ("power", "delta_power"), ("fdp", "delta_fdp")]:
            diff = block[f"estimated_{field}"].to_numpy() - block[f"known_{field}"].to_numpy()
            se = diff.std(ddof=1) / np.sqrt(len(diff))
            for row in [known, estimated]:
                close(row[delta_prefix], diff.mean())
                close(row[f"{delta_prefix}_se"], se)
                close(row[f"{delta_prefix}_ci_low"], diff.mean() - 1.96 * se)
                close(row[f"{delta_prefix}_ci_high"], diff.mean() + 1.96 * se)

metadata = json.loads((RES / "compas_reproducibility.json").read_text(encoding="utf-8"))
assert metadata["data_sha256"] == sha256(ROOT / "data" / "compas-scores-two-years.csv")
assert metadata["script_sha256"] == sha256(ROOT / "compas_validation.py")
for key, filename in {
    "results": "compas_real_results.csv",
    "trials": "compas_real_trials.csv",
    "ground_truth": "compas_ground_truth.csv",
    "split": "compas_split_assignments.csv",
    "predictions": "compas_holdout_predictions.csv",
}.items():
    assert metadata["output_sha256"][key] == sha256(RES / filename), key
print("PASS: raw/filter/split, 12 exhaustive groups, ground truth, 800 paired trials, 8 summaries, CIs and hashes all verified.")
