"""
COMPAS 真实数据 / 真实模型验证：theta_P known vs estimated。

目的
----
把原论文 Folktables 实验的“有限总体 + 有放回抽样”评估口径迁移到 COMPAS，
检验同一留出样本估计总体目标值时，fairaudit 的标记数、FDR 与 power 如何变化。
这不是原论文 COMPAS 审计的原样复现。

数据与模型
----------
1. 读取 data/compas-scores-two-years.csv，沿用 fairaudit 官方 COMPAS notebook 的筛选规则。
2. 为避免稀疏交叉单元，限定到原文重点比较的 African-American 与 Caucasian。
3. 以 two_year_recid 分层抽取固定 1,000 个训练样本；其余 4,278 人为有限总体。
4. 仅用 decile_score 拟合 logistic 概率校准模型。有限总体不参与拟合。
5. race × age_cat × sex 形成 12 个互斥且穷尽的交叉单元。
6. Brier：全部有限总体，L=(p-Y)^2，epsilon=0，检验是否高于总体平均 Brier。
   FPR：仅 Y=0 的有限总体，L=1{p>=0.5}，epsilon=0.05；本模型中 p>=0.5
   等价于原论文的 decile_score>=5。

复现
----
python compas_validation.py --quick   # 5 trials，B=100；写单独 quick 文件
python compas_validation.py           # 200 trials，B=500；写正式结果

输出（results/）
--------------
compas_ground_truth.csv          固定有限总体的 12 个群体真值（按指标分别列出）
compas_real_results.csv          汇总结果、配对差值及 95% Monte Carlo CI
compas_real_trials.csv           每次 paired trial 的样本种子与 known/estimated 结果
compas_split_assignments.csv     训练 / 有限总体划分（仅 id 与 split）
compas_holdout_predictions.csv   有限总体预测与分组字段（不含姓名）
compas_reproducibility.json      数据哈希、模型参数、软件版本和运行配置
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import fairaudit
from fairaudit import Auditor, Metric
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ALPHA = 0.1
TRAIN_N = 1000
SPLIT_SEED = 20261221
TRIAL_SEED_BASE = 21_000_000
NS = [800, 1600]
METRICS = ["brier", "fpr"]
RACES = ["African-American", "Caucasian"]
AGES = ["Less than 25", "25 - 45", "Greater than 45"]
SEXES = ["Female", "Male"]
DATA_URL = "https://raw.githubusercontent.com/jjcherian/fairaudit/main/data/compas-scores-two-years.csv"
EXPECTED_RAW_ROWS = 7214
EXPECTED_FILTERED_ROWS = 6172
EXPECTED_TWO_RACE_ROWS = 5278
EXPECTED_HOLDOUT_ROWS = 4278


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_and_split(project: Path):
    """应用固定筛选、训练/有限总体划分，并拟合概率校准模型。"""
    data_path = project / "data" / "compas-scores-two-years.csv"
    raw = pd.read_csv(data_path)
    assert raw.shape == (EXPECTED_RAW_ROWS, 53), raw.shape
    assert raw["id"].is_unique, "原始 id 必须唯一"
    assert not raw.duplicated().any(), "原始数据不应含完全重复行"

    keep_columns = [
        "age", "c_charge_degree", "race", "age_cat", "score_text", "sex",
        "priors_count", "days_b_screening_arrest", "decile_score", "is_recid",
        "two_year_recid", "c_jail_in", "c_jail_out",
    ]
    df = raw[keep_columns].copy()
    mask = (
        df["days_b_screening_arrest"].between(-30, 30)
        & (df["is_recid"] != -1)
        & (df["c_charge_degree"] != "O")
        & (df["score_text"] != "NA")
    )
    filtered = df.loc[mask].copy()
    assert len(filtered) == EXPECTED_FILTERED_ROWS, len(filtered)
    required = ["race", "age_cat", "sex", "decile_score", "two_year_recid"]
    assert not filtered[required].isna().any().any(), "关键字段不应缺失"

    # id 只用于固定训练/评估划分；不作为模型特征。
    filtered["_source_id"] = raw.loc[filtered.index, "id"].astype(int)
    base = filtered.loc[filtered["race"].isin(RACES)].copy().reset_index(drop=True)
    assert len(base) == EXPECTED_TWO_RACE_ROWS, len(base)
    assert set(base["age_cat"]) == set(AGES)
    assert set(base["sex"]) == set(SEXES)
    assert set(base["two_year_recid"]) == {0, 1}
    assert base["decile_score"].between(1, 10).all()

    train_idx, holdout_idx = train_test_split(
        np.arange(len(base)),
        train_size=TRAIN_N,
        random_state=SPLIT_SEED,
        stratify=base["two_year_recid"].to_numpy(),
    )
    train = base.iloc[train_idx].copy()
    holdout = base.iloc[holdout_idx].copy().reset_index(drop=True)
    assert len(train) == TRAIN_N and len(holdout) == EXPECTED_HOLDOUT_ROWS
    assert not set(train["_source_id"]) & set(holdout["_source_id"])

    model = Pipeline([
        ("scale", StandardScaler()),
        ("logistic", LogisticRegression(
            solver="lbfgs", max_iter=2000, random_state=SPLIT_SEED,
        )),
    ])
    model.fit(train[["decile_score"]], train["two_year_recid"])
    p = model.predict_proba(holdout[["decile_score"]])[:, 1]
    assert np.isfinite(p).all() and ((p > 0) & (p < 1)).all()
    holdout["prediction_probability"] = p

    # 校准模型的 0.5 阈值在本数据上应与原文高风险定义完全等价。
    assert np.array_equal(p >= 0.5, holdout["decile_score"].to_numpy() >= 5)

    split = base[["_source_id"]].rename(columns={"_source_id": "id"}).copy()
    split["split"] = "finite_population"
    split.loc[split["id"].isin(train["_source_id"]), "split"] = "train"
    assert split["split"].value_counts().to_dict() == {
        "finite_population": EXPECTED_HOLDOUT_ROWS, "train": TRAIN_N
    }
    return data_path, raw, filtered, train, holdout, split, model


def make_groups(df: pd.DataFrame):
    """返回固定顺序的 12 个互斥、穷尽三维交叉群体及标签。"""
    labels = [f"{r} | {a} | {s}" for r in RACES for a in AGES for s in SEXES]
    columns = []
    for r in RACES:
        for a in AGES:
            for s in SEXES:
                columns.append(
                    (df["race"].to_numpy() == r)
                    & (df["age_cat"].to_numpy() == a)
                    & (df["sex"].to_numpy() == s)
                )
    groups = np.column_stack(columns).astype(bool)
    assert groups.shape == (len(df), 12)
    assert np.all(groups.sum(axis=1) == 1), "每个体必须且只能属于一个交叉群体"
    assert np.all(groups.sum(axis=0) > 0), "有限总体中不允许空群体"
    return groups, labels


def metric_population(holdout: pd.DataFrame, kind: str):
    """构造单一指标的固定有限总体、损失、真值和群体指示。"""
    if kind == "brier":
        pop = holdout.copy()
        z = pop["prediction_probability"].to_numpy(dtype=float)
        y = pop["two_year_recid"].to_numpy(dtype=float)
        loss = (z - y) ** 2
        epsilon = 0.0
    elif kind == "fpr":
        pop = holdout.loc[holdout["two_year_recid"] == 0].copy().reset_index(drop=True)
        z = (pop["prediction_probability"].to_numpy(dtype=float) >= 0.5).astype(float)
        y = pop["two_year_recid"].to_numpy(dtype=float)
        loss = z  # Y=0 子总体上的高风险指示即 false-positive 指示
        epsilon = 0.05
    else:
        raise ValueError(kind)

    groups, labels = make_groups(pop)
    theta = float(loss.mean())
    group_sizes = groups.sum(axis=0).astype(int)
    group_means = np.array([loss[groups[:, j]].mean() for j in range(groups.shape[1])])
    group_variances = np.array([loss[groups[:, j]].var(ddof=1) for j in range(groups.shape[1])])
    assert np.all(group_variances > 0), "Proposition 8 要求各群体损失方差为正"
    delta = group_means - theta
    truth = pd.DataFrame({
        "metric": kind,
        "population_n": len(pop),
        "epsilon": epsilon,
        "theta_population": theta,
        "group_id": np.arange(len(labels)),
        "group": labels,
        "group_n": group_sizes,
        "group_loss_mean": group_means,
        "group_loss_variance": group_variances,
        "delta_population": delta,
        "is_alternative": delta > epsilon,
    })
    assert len(truth) == 12
    if kind == "brier":
        assert int(truth["is_alternative"].sum()) == 8
    else:
        assert int(truth["is_alternative"].sum()) == 5
    x = pop[["race", "age_cat", "sex"]].astype("category").copy()
    for col, categories in (("race", RACES), ("age_cat", AGES), ("sex", SEXES)):
        x[col] = pd.Categorical(x[col], categories=categories)
    codes = np.column_stack([x[c].cat.codes.to_numpy() for c in ["race", "age_cat", "sex"]]).astype(float)
    return {
        "kind": kind, "population": pop, "X": codes, "Y": y, "Z": z,
        "loss": loss, "groups": groups, "labels": labels, "truth": truth,
        "theta": theta, "delta": delta, "epsilon": epsilon,
    }


def make_fairaudit_metric(kind: str, mode: str, theta: float):
    """known 固定总体目标值；estimated 在当前样本及 bootstrap 样本中重估。"""
    if kind == "brier":
        fn = lambda z, y: (z - y) ** 2
    elif kind == "fpr":
        fn = lambda z, y: (z >= 0.5).astype(float)
    else:
        raise ValueError(kind)

    if mode == "known":
        threshold_fn = lambda z, y, x=None, th=float(theta): np.full(len(z), th, dtype=float)
    elif mode == "estimated":
        threshold_fn = lambda z, y, x=None: fn(z, y)
    else:
        raise ValueError(mode)
    return Metric(
        name=f"compas_{kind}_{mode}",
        evaluation_function=fn,
        threshold_function=threshold_fn,
    )


def run_one_audit(spec, n: int, mode: str, seed: int, b: int):
    """从有限总体有放回抽样；known/estimated 必须使用同一个 seed。"""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(spec["Y"]), size=n, replace=True)
    x = spec["X"][idx]
    y = spec["Y"][idx]
    z = spec["Z"][idx]
    groups = spec["groups"][idx]
    group_sizes = groups.sum(axis=0).astype(int)
    sample_theta = float(spec["loss"][idx].mean())
    metric = make_fairaudit_metric(spec["kind"], mode, spec["theta"])
    auditor = Auditor(x, y, z, metric)
    with warnings.catch_warnings():
        # 空小组时 fairaudit 的返回 metric_values 会出现 0/0；本实验另行记录空组，
        # 并断言空组/小组不会被标记，不让该显示值参与任何判定。
        warnings.filterwarnings("ignore", category=RuntimeWarning, module="fairaudit.metrics")
        flags, _ = auditor.flag_groups(
            groups,
            type="lower",
            alpha=ALPHA,
            epsilon=spec["epsilon"],
            bootstrap_params={
                "seed": int(seed) % (2**31 - 1),
                "B": b,
                "student": "mad",
                "student_threshold": 1e-8,
                "prob_threshold": 25.0 / n,
            },
        )
    flags = np.asarray(flags, dtype=bool)
    assert flags.shape == (12,) and np.isfinite(flags.astype(int)).all()
    assert not np.any(flags & (group_sizes == 0)), "空群体不应被标记"
    assert not np.any(flags & (group_sizes <= 25)), "prob_threshold 下小群体不应被标记"
    is_false = flags & (spec["delta"] <= spec["epsilon"])
    is_true = flags & (spec["delta"] > spec["epsilon"])
    n_flags = int(flags.sum())
    n_false = int(is_false.sum())
    n_alt = int((spec["delta"] > spec["epsilon"]).sum())
    return {
        "fdp": float(n_false / max(n_flags, 1)),
        "flags": n_flags,
        "false": n_false,
        "power": float(is_true.sum() / max(n_alt, 1)),
        "sample_theta": sample_theta,
        "empty_groups": int((group_sizes == 0).sum()),
        "small_groups_le_25": int((group_sizes <= 25).sum()),
        "flagged_group_ids": ";".join(map(str, np.flatnonzero(flags).tolist())),
        "false_group_ids": ";".join(map(str, np.flatnonzero(is_false).tolist())),
    }


def summarize_pair(spec, n: int, trials: int, b: int, acc, elapsed):
    """生成两种模式各一行，并附 estimated-known 的逐 trial 配对区间。"""
    rows = []
    delta_stats = {}
    for field in ["flags", "power", "fdp", "sample_theta"]:
        diff = np.asarray(acc["estimated"][field]) - np.asarray(acc["known"][field])
        mean = float(diff.mean())
        se = float(diff.std(ddof=1) / np.sqrt(trials))
        delta_stats[field] = (mean, se, mean - 1.96 * se, mean + 1.96 * se)

    for mode in ["known", "estimated"]:
        a = acc[mode]
        total_flags = int(np.sum(a["flags"]))
        total_false = int(np.sum(a["false"]))
        row = {
            "metric": spec["kind"],
            "n": n,
            "mode": mode,
            "theta_known": mode == "known",
            "population_n": len(spec["Y"]),
            "epsilon": spec["epsilon"],
            "n_groups": 12,
            "n_alternatives": int((spec["delta"] > spec["epsilon"]).sum()),
            "trials": trials,
            "B": b,
            "alpha": ALPHA,
            "pooled_fdr": float(total_false / max(total_flags, 1)),
            "mean_fdp": float(np.mean(a["fdp"])),
            "mean_flags": float(np.mean(a["flags"])),
            "mean_false_flags": float(np.mean(a["false"])),
            "total_flags": total_flags,
            "total_false_flags": total_false,
            "mean_power": float(np.mean(a["power"])),
            "mean_sample_theta": float(np.mean(a["sample_theta"])),
            "trials_with_empty_groups": int(np.sum(np.asarray(a["empty_groups"]) > 0)),
            "mean_small_groups_le_25": float(np.mean(a["small_groups_le_25"])),
            "runtime_sec": round(elapsed[mode], 3),
        }
        for field in ["flags", "power", "fdp", "sample_theta"]:
            mean, se, lo, hi = delta_stats[field]
            row[f"delta_{field}"] = mean
            row[f"delta_{field}_se"] = se
            row[f"delta_{field}_ci_low"] = lo
            row[f"delta_{field}_ci_high"] = hi
        rows.append(row)
    return rows


def run_experiment(holdout: pd.DataFrame, trials: int, b: int):
    specs = {kind: metric_population(holdout, kind) for kind in METRICS}
    result_rows, trial_rows = [], []
    for metric_idx, kind in enumerate(METRICS):
        spec = specs[kind]
        for n_idx, n in enumerate(NS):
            acc = {
                mode: {key: [] for key in [
                    "fdp", "flags", "false", "power", "sample_theta",
                    "empty_groups", "small_groups_le_25",
                ]}
                for mode in ["known", "estimated"]
            }
            elapsed = {"known": 0.0, "estimated": 0.0}
            for trial in range(trials):
                seed = TRIAL_SEED_BASE + metric_idx * 1_000_000 + n_idx * 10_000 + trial
                pair = {}
                for mode in ["known", "estimated"]:
                    start = time.perf_counter()
                    output = run_one_audit(spec, n, mode, seed, b)
                    elapsed[mode] += time.perf_counter() - start
                    pair[mode] = output
                    for key in acc[mode]:
                        acc[mode][key].append(output[key])
                assert pair["known"]["sample_theta"] == pair["estimated"]["sample_theta"]
                assert pair["known"]["empty_groups"] == pair["estimated"]["empty_groups"]
                assert pair["known"]["small_groups_le_25"] == pair["estimated"]["small_groups_le_25"]
                trial_rows.append({
                    "metric": kind, "n": n, "trial": trial, "seed": seed,
                    "known_fdp": pair["known"]["fdp"],
                    "estimated_fdp": pair["estimated"]["fdp"],
                    "known_flags": pair["known"]["flags"],
                    "estimated_flags": pair["estimated"]["flags"],
                    "known_false_flags": pair["known"]["false"],
                    "estimated_false_flags": pair["estimated"]["false"],
                    "known_power": pair["known"]["power"],
                    "estimated_power": pair["estimated"]["power"],
                    "sample_theta": pair["estimated"]["sample_theta"],
                    "known_empty_groups": pair["known"]["empty_groups"],
                    "known_small_groups_le_25": pair["known"]["small_groups_le_25"],
                    "known_flagged_group_ids": pair["known"]["flagged_group_ids"],
                    "estimated_flagged_group_ids": pair["estimated"]["flagged_group_ids"],
                    "known_false_group_ids": pair["known"]["false_group_ids"],
                    "estimated_false_group_ids": pair["estimated"]["false_group_ids"],
                })
            result_rows.extend(summarize_pair(spec, n, trials, b, acc, elapsed))
            print(
                f"[{kind} n={n}] "
                f"flags known/estimated={np.mean(acc['known']['flags']):.3f}/"
                f"{np.mean(acc['estimated']['flags']):.3f}; "
                f"power={np.mean(acc['known']['power']):.3f}/"
                f"{np.mean(acc['estimated']['power']):.3f}",
                flush=True,
            )
    truth = pd.concat([specs[k]["truth"] for k in METRICS], ignore_index=True)
    return pd.DataFrame(result_rows), pd.DataFrame(trial_rows), truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="5 trials、B=100，写 quick 文件")
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--B", type=int, default=None)
    args = parser.parse_args()
    trials = args.trials or (5 if args.quick else 200)
    b = args.B or (100 if args.quick else 500)
    assert trials >= 2 and b >= 100

    project = Path(__file__).resolve().parent
    out = project / "results"
    out.mkdir(exist_ok=True)
    data_path, raw, filtered, train, holdout, split, model = load_and_split(project)
    results, trials_df, truth = run_experiment(holdout, trials, b)

    suffix = "_quick" if args.quick else ""
    predictions = holdout[[
        "_source_id", "race", "age_cat", "sex", "decile_score",
        "two_year_recid", "prediction_probability",
    ]].rename(columns={"_source_id": "id"}).copy()
    predictions["high_risk"] = (predictions["prediction_probability"] >= 0.5).astype(int)
    predictions["brier_loss"] = (
        predictions["prediction_probability"] - predictions["two_year_recid"]
    ) ** 2

    paths = {
        "results": out / f"compas_real_results{suffix}.csv",
        "trials": out / f"compas_real_trials{suffix}.csv",
        "ground_truth": out / f"compas_ground_truth{suffix}.csv",
        "split": out / f"compas_split_assignments{suffix}.csv",
        "predictions": out / f"compas_holdout_predictions{suffix}.csv",
        "metadata": out / f"compas_reproducibility{suffix}.json",
    }
    results.to_csv(paths["results"], index=False)
    trials_df.to_csv(paths["trials"], index=False)
    truth.to_csv(paths["ground_truth"], index=False)
    split.to_csv(paths["split"], index=False)
    predictions.to_csv(paths["predictions"], index=False)

    fairaudit_dir = Path(fairaudit.__file__).resolve().parent
    fairaudit_hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(fairaudit_dir.glob("*.py"))
    }
    metadata = {
        "script_sha256": hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
        "fairaudit_commit": "3791fadc8ddf8b0027fed1ae6b35bf99b3352256",
        "fairaudit_local_py_sha256": fairaudit_hashes,
        "requirements_file": "requirements-compas.txt",
        "design_status": "new real-data validation; not an exact reproduction of the paper's COMPAS audit",
        "data_source_url": DATA_URL,
        "local_data_file": "data/compas-scores-two-years.csv",
        "data_sha256": sha256_file(data_path),
        "raw_shape": list(raw.shape),
        "filtered_n": len(filtered),
        "two_race_n": len(filtered.loc[filtered["race"].isin(RACES)]),
        "train_n": len(train),
        "finite_population_n": len(holdout),
        "finite_population_y0_n": int((holdout["two_year_recid"] == 0).sum()),
        "races": RACES,
        "ages": AGES,
        "sexes": SEXES,
        "n_groups": 12,
        "groups_are_mutually_exclusive_and_exhaustive": True,
        "train_features": ["decile_score"],
        "model": "StandardScaler + LogisticRegression(default L2; alpha=1.0 in sklearn>=1.10, equivalent to legacy C=1.0; solver=lbfgs, max_iter=2000)",
        "model_parameters": {key: str(value) for key, value in model.named_steps["logistic"].get_params().items()},
        "split_seed": SPLIT_SEED,
        "split_stratify": "two_year_recid",
        "p_ge_0.5_equals_decile_score_ge_5": True,
        "metrics": {
            "brier": {"population": "all finite-population rows", "epsilon": 0.0},
            "fpr": {"population": "finite-population rows with two_year_recid=0", "epsilon": 0.05},
        },
        "sample_sizes": NS,
        "trials": trials,
        "bootstrap_B": b,
        "alpha": ALPHA,
        "sampling": "with replacement from the fixed finite population; known and estimated use identical indices and bootstrap seed",
        "seed_formula": "21000000 + metric_index*1000000 + n_index*10000 + trial; metric order=[brier,fpr], n order=[800,1600]",
        "studentization": {"student": "mad", "student_threshold": 1e-8, "prob_threshold": "25/n"},
        "false_flag_definition": "population delta <= epsilon; no-flag FDP=0",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ["numpy", "pandas", "scikit-learn", "scipy", "statsmodels", "fairaudit"]
        },
        "outputs": {key: str(path.relative_to(project)) for key, path in paths.items()},
        "output_sha256": {
            key: sha256_file(path) for key, path in paths.items() if key != "metadata"
        },
    }
    paths["metadata"].write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + results[[
        "metric", "n", "mode", "pooled_fdr", "mean_fdp", "mean_flags",
        "mean_false_flags", "mean_power", "trials_with_empty_groups",
        "mean_small_groups_le_25",
    ]].to_string(index=False))
    print("\nSaved:")
    for path in paths.values():
        print(path)


if __name__ == "__main__":
    main()
