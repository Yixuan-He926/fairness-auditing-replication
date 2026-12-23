"""
拓展实验：当 Proposition 8 的假设被违反时，fairaudit 的 FDR 控制是否仍然成立？

背景（论文 Section 4.1, Proposition 8；原文后文称 Theorem 8）：
    fairaudit 在以下情形证明渐近 FDR 控制：
      * P(G) 与 Var(L | G) 有正下界；
      * theta_P 先验已知；
      * 且至少满足 (i) 群体互斥 或 (ii) L 取值于 {0,1}。
    作者对其他情形只写了 "We expect Theorem 8 to remain valid under violations
    of the stated assumptions ... suggest that this procedure will not violate
    FDR control" —— 这是经验推测，不是定理。

本实验：
    1) 主实验（2x2 因子 + 样本量）：theta_P 使用总体真实值（已知）。
       Proposition 8 只要求 (i)(ii) 至少一个成立，因此四格中
       binary/disjoint、Brier/disjoint、binary/high_overlap 三格仍在定理内；
       只有 Brier × high_overlap 同时不满足 (i) 和 (ii)，真正落在定理外。
       A: L 类型     = binary (满足 ii)  vs Brier/continuous (不满足 ii)
       B: 群体结构   = disjoint (满足 i)  vs high_overlap (不满足 i)
       n             = 100, 200, 400, 800, 1600
    2) 近边界压力测试：提高弱势群体正确率到 0.70，使若干零假设群体的真实
       delta(G) 接近 EPS=0.05，避免 p 值仅因零假设远离边界而过度保守。
       固定 high_overlap，检验 n=800/1600/3200。
    3) 配对 θ_P 对照：同一批样本 / 同一 seed 下成对运行 known（总体真值，
       先验已知）与 estimated（同一留出集经验均值）两版，检验目标值需估计
       时的行为。误报判定一律以总体真实 delta(G) 为准（与 estimated 版的
       样本内 theta_hat 脱钩），避免判定循环。seed 与主实验同口径，使 known
       列可与表 2 / 图 1 逐项对账；逐 trial 结果落盘以支持配对差值分析。

运行：
    python extension_experiment.py --quick     # 冒烟测试，少量 trial
    python extension_experiment.py             # 全量实验
    python extension_experiment.py --paired    # 配对 θ_P 对照实验
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fairaudit import Auditor, Metric

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)

ALPHA = 0.1          # 名义 FDR 水平（与论文 Table 3 一致）
EPS = 0.05           # 差异阈值 epsilon（与论文 COMPAS 案例一致）
NS = [100, 200, 400, 800, 1600]
LEVELS = ["disjoint", "high_overlap"]   # 互斥 / 高度重叠
METRIC_KINDS = ["binary", "brier"]

# 近边界压力测试：弱势群体正确率 0.70，使若干零假设群体 delta 接近 0.05
STRESS_P_DISADVANTAGED = 0.70
STRESS_NS = [800, 1600, 3200]


# ---------------------------------------------------------------------------
# 1. 数据生成：构造一个 ground truth 完全可知的大总体
# ---------------------------------------------------------------------------
def generate_population(N=60000, seed=0, p_disadvantaged=0.58):
    """构造合成总体。弱势群体 (A1=0 且 A2=0) 的预测更差。"""
    rng = np.random.default_rng(seed)
    A1 = rng.integers(0, 3, N)   # 如 race (3 类)
    A2 = rng.integers(0, 3, N)   # 如 age  (3 类)
    A3 = rng.integers(0, 2, N)   # 如 sex  (2 类)
    Y = rng.binomial(1, 0.5, N)

    disadvantaged = (A1 == 0) & (A2 == 0)
    # 效果量足够大，使 disjoint 与 high_overlap 两种分组下都有真实 alternative
    prob_correct = np.where(disadvantaged, p_disadvantaged, 0.92)
    correct = rng.random(N) < prob_correct
    # 连续预测分数：正确时靠近 Y，错误时靠近 1-Y，再加噪声使其真正连续
    Z = np.where(correct, Y, 1 - Y).astype(float)
    Z = np.clip(Z + rng.normal(0, 0.18, N), 0, 1)

    X = np.column_stack([A1, A2, A3]).astype(float)
    attrs = (A1, A2, A3)
    return X, Y, Z, attrs, disadvantaged


def build_groups(attrs, level):
    """构造群体指示矩阵 (n, |G|)。disjoint 互斥；high_overlap 全部交叉子集。"""
    A1, A2, A3 = attrs
    n = len(A1)

    def onehot(a, k):
        out = np.zeros((n, k), dtype=bool)
        out[np.arange(n), a] = True
        return out

    o1, o2, o3 = onehot(A1, 3), onehot(A2, 3), onehot(A3, 2)

    if level == "disjoint":
        parts = [o1]                              # 3 个互斥群体
    elif level == "moderate":
        parts = [o1[:, i] & o2[:, j]
                 for i in range(3) for j in range(3)]      # 9 个互斥细格
    elif level == "high_overlap":
        parts = [o1, o2, o3]                                      # 3
        parts += [o1[:, i] & o2[:, j] for i in range(3) for j in range(3)]   # 9
        parts += [o1[:, i] & o3[:, k] for i in range(3) for k in range(2)]   # 6
        parts += [o2[:, j] & o3[:, k] for j in range(3) for k in range(2)]   # 6
        parts += [o1[:, i] & o2[:, j] & o3[:, k]
                  for i in range(3) for j in range(3) for k in range(2)]    # 18
    else:
        raise ValueError(level)

    return np.column_stack(parts)


def make_metric(kind, theta_true=None):
    """构造 Metric。

    theta_true 不为 None 时，threshold_function 返回常数总体均值 theta_true，
    等价于 Proposition 8 中“theta_P 先验已知”；若为 None，则由当前留出样本
    估计 theta_P（会额外违反 theta_P 已知条件，仅作对照用）。
    """
    if kind == "binary":
        # L = 1{预测类别 != 真实标签}，取值 {0,1} —— 满足 Proposition 8(ii)
        fn = lambda z, y: (np.round(z) != y).astype(float)
    elif kind == "brier":
        # L = Brier score (z-y)^2，连续取值 —— 违反 Proposition 8(ii)
        fn = lambda z, y: (z - y) ** 2
    else:
        raise ValueError(kind)

    if theta_true is None:
        threshold_fn = lambda z, y, x=None: fn(z, y)
        suffix = "estimated"
    else:
        th = float(theta_true)
        threshold_fn = lambda z, y, x=None, th=th: np.full(len(z), th, dtype=float)
        suffix = f"known_{th:.6f}"

    return Metric(
        name=f"{kind}_{suffix}",
        evaluation_function=fn,
        threshold_function=threshold_fn,
    )


# ---------------------------------------------------------------------------
# 2. 单次 trial
# ---------------------------------------------------------------------------
def run_trial(pop_X, pop_Y, pop_Z, G_pop, delta_true, n,
              metric, eps, alpha, B, seed):
    """从总体有放回抽 n 个点做一次审计，返回 (fdr, n_flags, false_flags, power)。"""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pop_Y), size=n, replace=True)
    Xs, Ys, Zs, Gs = pop_X[idx], pop_Y[idx], pop_Z[idx], G_pop[idx]

    auditor = Auditor(Xs, Ys, Zs, metric)
    flags, _ = auditor.flag_groups(
        Gs,
        type="lower",          # 检验 H0: delta(G) <= eps，拒绝即 flag
        alpha=alpha,
        epsilon=eps,
        bootstrap_params={
            "seed": int(seed) % (2**31 - 1),
            "B": B,
            "student": "mad",
            "student_threshold": 1e-8,
        },
    )

    is_false = flags & (delta_true <= eps)   # 真实无差异却被标记 => 误报
    is_true = flags & (delta_true > eps)     # 真实有差异且被标记 => 正确发现
    n_flags = int(flags.sum())
    n_alt = int((delta_true > eps).sum())    # 真实的 alternative 数量

    # 论文口径：FDR = 误报数 / 标记数；无标记时记 0（分母用 max(.,1)）
    fdr = is_false.sum() / max(n_flags, 1)
    power = is_true.sum() / max(n_alt, 1)
    return float(fdr), n_flags, int(is_false.sum()), float(power)


# ---------------------------------------------------------------------------
# 3. 主实验
# ---------------------------------------------------------------------------
def run_experiment(trials, B, verbose=True):
    """主实验：theta_P 使用总体真实值（先验已知），检验 2x2 条件。"""
    pop_X, pop_Y, pop_Z, attrs, _ = generate_population()
    rows = []

    for level in LEVELS:
        G_pop = build_groups(attrs, level)

        for kind in METRIC_KINDS:
            # ground truth: 大总体上的真实 theta_P 与 delta(G)
            L_pop = make_metric(kind).evaluate(pop_Z, pop_Y)
            theta_true = float(L_pop.mean())
            metric = make_metric(kind, theta_true=theta_true)
            delta_true = np.array([L_pop[G_pop[:, j]].mean() - theta_true
                                   for j in range(G_pop.shape[1])])
            n_alt = int((delta_true > EPS).sum())
            n_near_null = int(((delta_true <= EPS) &
                               (delta_true >= EPS - 0.02)).sum())

            for n in NS:
                t0 = time.time()
                fdps, powers, nflags, nfalse = [], [], [], []
                for t in range(trials):
                    fdp, nf, ff, pw = run_trial(
                        pop_X, pop_Y, pop_Z, G_pop, delta_true,
                        n, metric, EPS, ALPHA, B,
                        seed=(LEVELS.index(level) * 1000000 +
                              METRIC_KINDS.index(kind) * 100000 +
                              NS.index(n) * 1000 + t),
                    )
                    fdps.append(fdp)
                    powers.append(pw)
                    nflags.append(nf)
                    nfalse.append(ff)

                total_flags = int(np.sum(nflags))
                total_false = int(np.sum(nfalse))
                pooled_fdr = total_false / max(total_flags, 1)

                rows.append({
                    "group_structure": level,
                    "metric": kind,
                    "theta_known": True,
                    "theta_true": theta_true,
                    "n": n,
                    "n_groups": G_pop.shape[1],
                    "n_alternatives": n_alt,
                    "n_near_boundary_nulls": n_near_null,
                    "trials": trials,
                    "mean_fdp": float(np.mean(fdps)),
                    "pooled_fdr": float(pooled_fdr),
                    "mean_fdp_gt_alpha": bool(np.mean(fdps) > ALPHA),
                    "pooled_fdr_gt_alpha": bool(pooled_fdr > ALPHA),
                    "mean_flags": float(np.mean(nflags)),
                    "mean_false_flags": float(np.mean(nfalse)),
                    "mean_power": float(np.mean(powers)),
                    "runtime_sec": round(time.time() - t0, 1),
                })
                if verbose:
                    print(f"[main {level:12s}][{kind:6s}] n={n:4d}  "
                          f"FDR(pooled)={pooled_fdr:.3f}  "
                          f"meanFDP={np.mean(fdps):.3f}  "
                          f"power={np.mean(powers):.3f}  "
                          f"flags={np.mean(nflags):.2f}  "
                          f"false={np.mean(nfalse):.3f}  "
                          f"({rows[-1]['runtime_sec']}s)", flush=True)

    return pd.DataFrame(rows)


def run_boundary_stress(trials, B, ns=None, verbose=True):
    """近边界压力测试：固定 high_overlap，缩小弱势效应使零假设接近阈值。"""
    ns = STRESS_NS if ns is None else ns
    pop_X, pop_Y, pop_Z, attrs, _ = generate_population(
        p_disadvantaged=STRESS_P_DISADVANTAGED
    )
    level = "high_overlap"
    G_pop = build_groups(attrs, level)
    rows = []

    for kind in METRIC_KINDS:
        L_pop = make_metric(kind).evaluate(pop_Z, pop_Y)
        theta_true = float(L_pop.mean())
        metric = make_metric(kind, theta_true=theta_true)
        delta_true = np.array([L_pop[G_pop[:, j]].mean() - theta_true
                               for j in range(G_pop.shape[1])])
        n_alt = int((delta_true > EPS).sum())
        n_near_null = int(((delta_true <= EPS) &
                           (delta_true >= EPS - 0.02)).sum())
        max_null_delta = float(delta_true[delta_true <= EPS].max())

        for n in ns:
            t0 = time.time()
            fdps, powers, nflags, nfalse = [], [], [], []
            for t in range(trials):
                fdp, nf, ff, pw = run_trial(
                    pop_X, pop_Y, pop_Z, G_pop, delta_true,
                    n, metric, EPS, ALPHA, B,
                    seed=(7000000 + METRIC_KINDS.index(kind) * 100000 +
                          ns.index(n) * 1000 + t),
                )
                fdps.append(fdp)
                powers.append(pw)
                nflags.append(nf)
                nfalse.append(ff)

            total_flags = int(np.sum(nflags))
            total_false = int(np.sum(nfalse))
            pooled_fdr = total_false / max(total_flags, 1)
            rows.append({
                "scenario": "near_boundary_stress",
                "group_structure": level,
                "metric": kind,
                "theta_known": True,
                "theta_true": theta_true,
                "p_disadvantaged": STRESS_P_DISADVANTAGED,
                "n": n,
                "n_groups": G_pop.shape[1],
                "n_alternatives": n_alt,
                "n_near_boundary_nulls": n_near_null,
                "max_null_delta": max_null_delta,
                "trials": trials,
                "mean_fdp": float(np.mean(fdps)),
                "pooled_fdr": float(pooled_fdr),
                "mean_fdp_gt_alpha": bool(np.mean(fdps) > ALPHA),
                "pooled_fdr_gt_alpha": bool(pooled_fdr > ALPHA),
                "mean_flags": float(np.mean(nflags)),
                "mean_false_flags": float(np.mean(nfalse)),
                "mean_power": float(np.mean(powers)),
                "runtime_sec": round(time.time() - t0, 1),
            })
            if verbose:
                print(f"[stress {kind:6s}] n={n:4d}  "
                      f"FDR(pooled)={pooled_fdr:.3f}  "
                      f"meanFDP={np.mean(fdps):.3f}  "
                      f"power={np.mean(powers):.3f}  "
                      f"flags={np.mean(nflags):.2f}  "
                      f"false={np.mean(nfalse):.3f}  "
                      f"({rows[-1]['runtime_sec']}s)", flush=True)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. 画图
# ---------------------------------------------------------------------------
def make_plots(df, stress_df):
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 14,
                         "axes.labelsize": 12, "figure.dpi": 130})
    # 图例/标题显示用正文口径：binary 小写、Brier 首字母大写（数据键仍为小写）
    disp = {"binary": "binary", "brier": "Brier"}

    colors = {"binary": "#2b7bba", "brier": "#d9784a"}
    styles = {"disjoint": "-", "high_overlap": "--"}

    # 图1：主实验 FDR vs 样本量（theta_P 已知）
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
    for row, kind in enumerate(METRIC_KINDS):
        for col, level in enumerate(LEVELS):
            ax = axes[row, col]
            g = df[(df["metric"] == kind) &
                   (df["group_structure"] == level)].sort_values("n")
            if len(g) == 0:
                continue
            x = g["n"].values
            y = g["pooled_fdr"].values
            ax.plot(x, y, color=colors[kind], marker="o", linewidth=2, markersize=6)
            ax.axhline(ALPHA, color="#c0392b", linestyle=":", linewidth=1.5)
            ax.set_xscale("log", base=2)
            ax.set_xticks(NS)
            ax.set_xticklabels([str(n) for n in NS])
            ax.set_ylim(-0.005, 0.14)
            ax.grid(alpha=0.25)
            ax.set_title(f"L={disp[kind]}, groups={level}", fontsize=12)
            if col == 0:
                ax.set_ylabel("Empirical FDR (pooled)")
            if row == 1:
                ax.set_xlabel("Holdout sample size n")
    fig.suptitle("Main 2x2 experiment (theta_P known; dotted line = 0.1)",
                 fontsize=15)
    fig.tight_layout()
    p1 = os.path.join(OUT, "fig1_fdr_vs_n.png")
    fig.savefig(p1)
    plt.close(fig)

    # 图2：FDR vs 群体结构（固定 n=800）
    pivot = df[df["n"] == 800].copy() if 800 in df["n"].values else \
            df[df["n"] == df["n"].max()].copy()
    order = {k: i for i, k in enumerate(["disjoint", "high_overlap"])}
    pivot["x"] = pivot["group_structure"].map(order).fillna(0)
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for kind in METRIC_KINDS:
        g = pivot[pivot["metric"] == kind].sort_values("x")
        if len(g) == 0:
            continue
        ax.plot(g["x"], g["pooled_fdr"], color=colors[kind],
                marker="s", linewidth=2, markersize=8, label=disp[kind])
    ax.axhline(ALPHA, color="#c0392b", linestyle=":", linewidth=2)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["disjoint\n(Prop. 8(i) holds)",
                        "high overlap\n(Prop. 8(i) violated)"])
    ax.set_ylabel("Empirical FDR (pooled)")
    ax.set_title(f"FDR vs group structure (n={int(pivot['n'].iloc[0])})")
    ax.legend(fontsize=11)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p2 = os.path.join(OUT, "fig2_fdr_vs_overlap.png")
    fig.savefig(p2)
    plt.close(fig)

    # 图3：主实验检测功效 vs 样本量
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for (level, kind), g in df.groupby(["group_structure", "metric"]):
        g = g.sort_values("n")
        ax.plot(g["n"], g["mean_power"],
                color=colors[kind], linestyle=styles[level], marker="^",
                linewidth=2, label=f"{disp[kind]} / {level}")
    ax.set_xscale("log", base=2)
    ax.set_xticks(NS)
    ax.set_xticklabels([str(n) for n in NS])
    ax.set_xlabel("Holdout sample size n")
    ax.set_ylabel("Power (fraction of true disparities found)")
    ax.set_title("Main experiment: detection power vs sample size")
    ax.legend(fontsize=11, loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p3 = os.path.join(OUT, "fig3_power_vs_n.png")
    fig.savefig(p3)
    plt.close(fig)

    # 图4：近边界压力测试（FDR + power）
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for kind, g in stress_df.groupby("metric"):
        g = g.sort_values("n")
        axes[0].plot(g["n"], g["pooled_fdr"], color=colors[kind],
                     marker="o", linewidth=2, label=f"{disp[kind]}: pooled FDR")
        axes[0].plot(g["n"], g["mean_fdp"], color=colors[kind],
                     marker="s", linestyle="--", linewidth=1.5,
                     label=f"{disp[kind]}: mean FDP")
        axes[1].plot(g["n"], g["mean_power"], color=colors[kind],
                     marker="^", linewidth=2, label=disp[kind])
    axes[0].axhline(ALPHA, color="#c0392b", linestyle=":", linewidth=2)
    axes[0].set_ylim(-0.005, 0.14)
    axes[0].set_ylabel("Empirical FDR / FDP")
    axes[0].set_title("Near-boundary null groups")
    axes[0].legend(fontsize=10)
    axes[1].set_ylabel("Power")
    axes[1].set_title("Detection power under boundary stress")
    axes[1].legend(fontsize=10)
    for ax in axes:
        ax.set_xscale("log", base=2)
        vals = sorted(stress_df["n"].unique())
        ax.set_xticks(vals)
        ax.set_xticklabels([str(v) for v in vals])
        ax.set_xlabel("Holdout sample size n")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    p4 = os.path.join(OUT, "fig4_boundary_stress.png")
    fig.savefig(p4)
    plt.close(fig)

    return [p1, p2, p3, p4]


def write_summary(df, stress_df, plots):
    lines = [
        "拓展实验摘要",
        "=" * 60,
        "",
        "检验目标：Proposition 8 的条件被违反时，bootstrap p 值 + BH 的 FDR 表现。",
        "所有结果中 theta_P 均使用总体真实值（先验已知），避免额外违反定理前提。",
        f"名义 FDR = {ALPHA}，epsilon = {EPS}。",
        "",
        "【主实验】2x2：binary/Brier × disjoint/high_overlap",
    ]
    for (level, kind), g in df.groupby(["group_structure", "metric"]):
        lines.append(
            f"[{kind:6s} / {level:12s}] "
            f"pooled FDR {g['pooled_fdr'].min():.3f}-{g['pooled_fdr'].max():.3f}，"
            f"mean FDP {g['mean_fdp'].min():.3f}-{g['mean_fdp'].max():.3f}，"
            f"power@max_n={g.sort_values('n')['mean_power'].iloc[-1]:.3f}；"
            f"是否全部满足名义水平: "
            f"{'是' if not (g['pooled_fdr_gt_alpha'].any() or g['mean_fdp_gt_alpha'].any()) else '否'}"
        )

    lines += [
        "",
        "【近边界压力测试】high_overlap，弱势群体正确率 0.70，部分零假设 delta 接近 0.05",
    ]
    for kind, g in stress_df.groupby("metric"):
        lines.append(
            f"[{kind:6s}] "
            f"pooled FDR {g['pooled_fdr'].min():.3f}-{g['pooled_fdr'].max():.3f}，"
            f"mean FDP {g['mean_fdp'].min():.3f}-{g['mean_fdp'].max():.3f}；"
            f"是否全部满足名义水平: "
            f"{'是' if not (g['pooled_fdr_gt_alpha'].any() or g['mean_fdp_gt_alpha'].any()) else '否'}"
        )

    lines += ["", "生成图表："] + [os.path.basename(p) for p in plots]
    path = os.path.join(OUT, "summary.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


# ---------------------------------------------------------------------------
# 3b. 配对 θ_P 对照：同一批样本 / seed 下 known 与 estimated 两版
# ---------------------------------------------------------------------------
def run_paired_theta_experiment(trials=200, B=300, ns=None, verbose=True):
    """配对检验 θ_P 先验已知 vs 由同一留出集估计。

    固定种群(seed=0)、high_overlap；同一 seed/trial 下成对跑两版，
    使二者只差 θ_P 的取得方式。误报判定一律以总体 θ_P 对应的真实
    δ(G) 为准（与 estimated 版样本内 θ̂ 脱钩），避免判定循环。
    """
    ns = [800, 1600] if ns is None else ns
    # 种子与主实验同口径：LEVELS.index("high_overlap")=1，n 用全局 NS.index，
    # 使 known 列可与 fdr_results.csv / 图 1 逐项对账（此前用独立 8000000 段）。
    level = "high_overlap"
    seed_level = LEVELS.index(level)
    pop_X, pop_Y, pop_Z, attrs, _ = generate_population(seed=0)
    G_pop = build_groups(attrs, level)
    rows, trial_rows = [], []

    for kind in METRIC_KINDS:
        L_pop = make_metric(kind).evaluate(pop_Z, pop_Y)
        theta_true = float(L_pop.mean())          # 总体真值：known 模式与 ground truth 共用
        delta_true = np.array([L_pop[G_pop[:, j]].mean() - theta_true
                               for j in range(G_pop.shape[1])])
        n_alt = int((delta_true > EPS).sum())

        for n in ns:
            acc = {m: {"fdp": [], "nf": [], "ff": [], "pw": []}
                   for m in ("known", "estimated")}
            timing = {m: 0.0 for m in ("known", "estimated")}
            for t in range(trials):
                seed = (seed_level * 1000000 +
                        METRIC_KINDS.index(kind) * 100000 +
                        NS.index(n) * 1000 + t)
                pair = {}
                for mode in ("known", "estimated"):
                    metric = make_metric(
                        kind, theta_true=theta_true if mode == "known" else None)
                    tm = time.time()
                    fdp, nf, ff, pw = run_trial(
                        pop_X, pop_Y, pop_Z, G_pop, delta_true,
                        n, metric, EPS, ALPHA, B, seed=seed)
                    timing[mode] += time.time() - tm
                    pair[mode] = {"fdp": fdp, "nf": nf, "ff": ff, "pw": pw}
                    for key, val in (("fdp", fdp), ("nf", nf), ("ff", ff), ("pw", pw)):
                        acc[mode][key].append(val)
                # 逐 trial 落盘：同一 trial 的 known/estimated 成对，用于配对差值分析
                trial_rows.append({
                    "group_structure": level, "metric": kind, "n": n,
                    "trial": t, "seed": seed,
                    "known_power": pair["known"]["pw"],
                    "estimated_power": pair["estimated"]["pw"],
                    "known_fdp": pair["known"]["fdp"],
                    "estimated_fdp": pair["estimated"]["fdp"],
                    "known_flags": pair["known"]["nf"],
                    "estimated_flags": pair["estimated"]["nf"],
                    "known_false": pair["known"]["ff"],
                    "estimated_false": pair["estimated"]["ff"],
                })

            # 配对差值统计（estimated - known）：逐 trial 配对，SE 用差值标准差，
            # 不用独立重复的 Monte Carlo SE。同一 (kind, n) 的两行共享这组值，
            # 便于汇总 CSV 一键复现表 4 的 Δpower 与 95% CI。
            d = np.array(acc["estimated"]["pw"]) - np.array(acc["known"]["pw"])
            delta_power = float(d.mean())
            delta_se = float(d.std(ddof=1) / np.sqrt(len(d)))
            delta_lo = float(delta_power - 1.96 * delta_se)
            delta_hi = float(delta_power + 1.96 * delta_se)

            for mode in ("known", "estimated"):
                a = acc[mode]
                total_flags = int(np.sum(a["nf"]))
                total_false = int(np.sum(a["ff"]))
                rows.append({
                    "group_structure": level, "metric": kind, "mode": mode,
                    "theta_known": mode == "known", "n": n,
                    "n_groups": G_pop.shape[1], "n_alternatives": n_alt,
                    "trials": trials, "B": B,
                    "pooled_fdr": float(total_false / max(total_flags, 1)),
                    "mean_fdp": float(np.mean(a["fdp"])),
                    "mean_flags": float(np.mean(a["nf"])),
                    "mean_false_flags": float(np.mean(a["ff"])),
                    "mean_power": float(np.mean(a["pw"])),
                    "delta_power": round(delta_power, 6),
                    "delta_se": round(delta_se, 6),
                    "delta_ci_low": round(delta_lo, 6),
                    "delta_ci_high": round(delta_hi, 6),
                    "runtime_sec": round(timing[mode], 1),
                })
                if verbose:
                    print(f"[paired {kind:6s}/{mode:9s}] n={n:4d}  "
                          f"FDR(pooled)={rows[-1]['pooled_fdr']:.3f}  "
                          f"meanFDP={rows[-1]['mean_fdp']:.3f}  "
                          f"power={rows[-1]['mean_power']:.3f}  "
                          f"flags={rows[-1]['mean_flags']:.2f}", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(trial_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="冒烟测试：少量 trials, B=100")
    ap.add_argument("--trials", type=int, default=None)
    ap.add_argument("--B", type=int, default=None)
    ap.add_argument("--stress-trials", type=int, default=None)
    ap.add_argument("--paired", action="store_true",
                    help="只跑配对 θ_P 对照实验（known vs estimated）")
    args = ap.parse_args()

    if args.paired:
        ptrials = args.trials or (5 if args.quick else 200)
        pB = args.B or (100 if args.quick else 300)
        print(f"[paired] trials={ptrials}, B={pB}, ns=[800,1600]", flush=True)
        pdf, tdf = run_paired_theta_experiment(trials=ptrials, B=pB)
        ppath = os.path.join(OUT, "theta_paired_results.csv")
        tpath = os.path.join(OUT, "theta_paired_trials.csv")
        pdf.to_csv(ppath, index=False)
        tdf.to_csv(tpath, index=False)
        print("\n配对结果：")
        print(pdf.to_string(index=False))
        print("saved:", ppath, tpath)
        return

    trials = args.trials or (5 if args.quick else 200)
    stress_trials = args.stress_trials or (5 if args.quick else 100)
    B = args.B or (100 if args.quick else 300)
    stress_ns = [800] if args.quick else STRESS_NS
    print(f"trials={trials}, stress_trials={stress_trials}, B={B}, "
          f"alpha={ALPHA}, eps={EPS}", flush=True)

    df = run_experiment(trials=trials, B=B)
    csv_path = os.path.join(OUT, "fdr_results.csv")
    df.to_csv(csv_path, index=False)

    stress_df = run_boundary_stress(trials=stress_trials, B=B, ns=stress_ns)
    stress_path = os.path.join(OUT, "boundary_stress_results.csv")
    stress_df.to_csv(stress_path, index=False)

    plots = make_plots(df, stress_df)
    summary = write_summary(df, stress_df, plots)

    print("\n结果文件：")
    for p in [csv_path, stress_path] + plots + [summary]:
        print("  ", p)
    print("\n摘要：")
    print(open(summary, encoding="utf-8").read())


if __name__ == "__main__":
    main()
