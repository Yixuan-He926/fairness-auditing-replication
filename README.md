# 公平性审计的统计推断：拓展实验与 COMPAS 真实数据验证

本仓库是课程期末项目（方向二）报告《公平性审计的统计推断——论文评述与 FDR 条件缺口的合成及真实数据验证》的复现代码与结果包。

所评述论文：Cherian & Candès, *Statistical Inference for Fairness Auditing*, JMLR 25(149): 1–49, 2024。

本仓库只包含**本文自己的**拓展实验与 COMPAS 验证代码、结果；原论文源码在原作者的 [`jjcherian/fairaudit`](https://github.com/jjcherian/fairaudit) 仓库（本仓库安装时固定使用其 commit `3791fadc8ddf8b0027fed1ae6b35bf99b3352256`）。

## 1. 仓库内容

| 路径 | 说明 |
|---|---|
| `extension_experiment.py` | 合成数据拓展实验：2×2 处理组合（binary/Brier × disjoint/high_overlap）、近边界压力测试（n=800/1600/3200）、配对 θ_P 对照（`--paired`）。输出 `results/fdr_results.csv`、`results/boundary_stress_results.csv`、`results/theta_paired_results.csv` 与逐 trial 文件 |
| `compas_validation.py` | COMPAS 真实数据上的有限总体验证（报告 5.4 节、表 5）：按 `two_year_recid` 分层抽 1,000 人训练 logistic 概率校准模型，其余 4,278 人作为有限总体；paired known/estimated 两版 FDR 审计。输出 `results/compas_*` |
| `model_diagnostics.py` | 复算报告 5.4 节模型诊断：训练集/有限总体 AUC、Brier，有限总体 10 等宽分箱 ECE；并与 `results/compas_reproducibility.json` 的 `model_diagnostics` 字段核对 |
| `verify_compas_validation.py` | 独立核验脚本：不调用主实验函数，重新检查原始筛选、训练/评估划分、12 个群体真值、800 个 paired trials、8 行汇总、配对 95% 置信区间及输出文件 SHA256；成功输出 `PASS` |
| `requirements-compas.txt` | 正式运行环境（Python 3.13.14，依赖版本见文件；`fairaudit` 固定到上述 commit） |
| `requirements.txt` | 在 `requirements-compas.txt` 基础上加 `matplotlib`（仅 `extension_experiment.py` 画图需要） |
| `COMPAS真实数据验证复现说明.md` | COMPAS 验证的完整口径、结果表、输出文件清单与复核记录 |
| `data/compas-scores-two-years.csv` | COMPAS 原始数据（7,214 行 × 53 列），来源见第 3 节 |
| `results/` | 正式结果文件（见第 5 节） |

## 2. 环境与安装

建议使用独立虚拟环境（Python 3.13）：

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

只复现 COMPAS 验证可只装 `requirements-compas.txt`（不含 matplotlib）。

## 3. 数据来源与校验

- 文件：`data/compas-scores-two-years.csv`
- 来源（原作者仓库提供）：<https://raw.githubusercontent.com/jjcherian/fairaudit/main/data/compas-scores-two-years.csv>
- SHA256：`c451db85908b2f7fef1d83203bedf6b71ecda0d5af468d82ae62178f91d0cc7d`（与 `results/compas_reproducibility.json` 中 `data_sha256` 一致）
- 原始规模 7,214 行 × 53 列，`id` 唯一、无完全重复行。
- 按官方 notebook 规则筛选（`-30 <= days_b_screening_arrest <= 30`、`is_recid != -1`、`c_charge_degree != "O"`、`score_text != "NA"`）后得 6,172 人；限定 African-American 与 Caucasian 后 5,278 人，构成 12 个互斥且穷尽的 `race × age × sex` 群体。

## 4. 一键复现

先核验随包结果（不需要重跑实验）：

```bash
python verify_compas_validation.py
# 预期输出：PASS: raw/filter/split, 12 exhaustive groups, ground truth, 800 paired trials, 8 summaries, CIs and hashes all verified.
```

重跑 COMPAS 实验（正式设置：n=800/1600，每格 200 trials，B=500，alpha=0.1）：

```bash
python compas_validation.py
python verify_compas_validation.py
python model_diagnostics.py
```

重跑合成数据拓展实验（正式全量；`--quick` 仅冒烟测试，数值不可引用）：

```bash
python extension_experiment.py            # 主实验 + 近边界压力测试
python extension_experiment.py --paired   # 配对 θ_P 对照（known vs estimated）
```

> 重跑注意：`compas_validation.py` 会覆盖 `results/` 下文件，`runtime_sec` 列每次运行不同，`compas_reproducibility.json` 中的 `output_sha256` 与 `script_sha256` 也会随之变化（属预期）。**如需保留随包结果，请先备份 `results/` 再重跑**；除 `runtime_sec` 与上述哈希外，所有数值列与逐 trial 结果在固定随机种子下应逐位一致。`verify_compas_validation.py` 的哈希校验针对随包原始文件。

## 5. 结果文件与报告对照

- `results/compas_real_results.csv`：8 行汇总（Brier/FPR × n=800/1600 × known/estimated），含 paired 差值、标准误与 95% CI → 报告表 5
- `results/compas_real_trials.csv`：800 行逐 trial 配对结果（含标记与误报群体 ID）
- `results/compas_ground_truth.csv`：两个指标各自 12 个群体的真值（24 行）
- `results/compas_split_assignments.csv`：1,000 训练 / 4,278 有限总体的划分（仅 `id` 与 `split`）
- `results/compas_holdout_predictions.csv`：有限总体预测与分组字段（不含姓名）
- `results/compas_reproducibility.json`：数据/脚本/fairaudit 源码/输出哈希、模型参数、模型诊断（`model_diagnostics`：AUC/Brier/ECE）与软件版本
- `results/fdr_results.csv`、`results/boundary_stress_results.csv`、`results/theta_paired_results.csv`（及 `theta_paired_trials.csv`）：合成数据拓展实验结果 → 报告表 2–4 与图 1–2
- 图片输出：运行 `extension_experiment.py` 会生成 `results/fig1_fdr_vs_n.png`、`fig2_fdr_vs_overlap.png`、`fig3_power_vs_n.png`、`fig4_boundary_stress.png`；报告图 1（power vs n）对应 `fig3_power_vs_n.png`，报告图 2（近边界压力测试双面板）对应 `fig4_boundary_stress.png`。PNG 不随仓库提交，运行脚本后生成。

## 6. 结论边界

- 本验证把原论文 Section 4.2.1（Folktables）的“固定有限总体 + 有放回抽样 + 按有限总体真值判定误报”口径迁移到 COMPAS，**不是原论文 Section 4.2.2 COMPAS 审计的原样复现**；本数据筛选后为 6,172 人，与原论文 COMPAS 审计的 6,781 人不同，不应直接比较人员名单或标记数量。
- 模型只使用 `decile_score` 拟合 logistic 概率校准模型，不是对 COMPAS 内部算法的重建。
- 200 次重复中零误报不能证明真实 FDR 精确为 0；Brier 指标 power 很低，应解释为当前固定模型与群体设计下的保守性，而非“连续指标普遍低效”。

## 7. 引用

- Cherian, J. J. & Candès, E. J. (2024). Statistical Inference for Fairness Auditing. *Journal of Machine Learning Research*, 25(149), 1–49.
- COMPAS 数据：ProPublica, *COMPAS Recidivism Risk Score Data and Analysis*（经原作者仓库分发）。