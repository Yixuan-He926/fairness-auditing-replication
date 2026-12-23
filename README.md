# 公平性审计的统计推断：COMPAS 真实数据验证

本仓库是课程期末项目（方向二）报告《公平性审计的统计推断——论文评述与 FDR 条件缺口的合成及真实数据验证》的 **COMPAS 验证复现代码与结果包**。

所评述论文：Cherian & Candès, *Statistical Inference for Fairness Auditing*, JMLR 25(149): 1–49, 2024。

本仓库只包含**本文自己的** COMPAS 验证代码、说明与汇总结果；原论文源码在原作者的 [`jjcherian/fairaudit`](https://github.com/jjcherian/fairaudit) 仓库（本仓库安装时固定使用其 commit `3791fadc8ddf8b0027fed1ae6b35bf99b3352256`）。

## 1. 仓库内容

| 路径 | 说明 |
|---|---|
| `compas_validation.py` | COMPAS 真实数据上的有限总体验证（报告 5.4 节、表 5）：按 `two_year_recid` 分层抽 1,000 人训练 logistic 概率校准模型，其余 4,278 人作为有限总体；paired known/estimated 两版 FDR 审计。输出 `results/compas_*` |
| `verify_compas_validation.py` | 独立核验脚本：不调用主实验函数，重新检查原始筛选、训练/评估划分、12 个群体真值、800 个 paired trials、8 行汇总、配对 95% 置信区间及输出文件 SHA256；成功输出 `PASS` |
| `download_data.py` | 从原作者仓库下载 COMPAS 原始 CSV 到 `data/compas-scores-two-years.csv`，并校验 SHA256 |
| `requirements-compas.txt` | 正式运行环境（Python 3.13.14，依赖版本见文件；`fairaudit` 固定到上述 commit） |
| `COMPAS真实数据验证复现说明.md` | COMPAS 验证的完整口径、结果表、输出文件清单与复核记录 |
| `results/compas_real_results.csv` | 随包附带的正式汇总结果（表 5 的 8 行；其余逐 trial 大文件由 `compas_validation.py` 重新生成） |

> 体积原因，原始 CSV（约 2.5 MB）和逐 trial 输出（共约 0.6 MB）未直接入库；`download_data.py` 会下载并校验原始数据，`compas_validation.py` 会完整重新生成所有结果文件。

## 2. 环境与安装

建议使用独立虚拟环境（Python 3.13；`fairaudit` 通过 `git+https` 安装，需要本机装有 Git）：

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-compas.txt
```

## 3. 数据来源与校验

- 文件：`data/compas-scores-two-years.csv`
- 来源（原作者仓库提供）：<https://raw.githubusercontent.com/jjcherian/fairaudit/main/data/compas-scores-two-years.csv>
- SHA256：`c451db85908b2f7fef1d83203bedf6b71ecda0d5af468d82ae62178f91d0cc7d`
- 原始规模 7,214 行 × 53 列，`id` 唯一、无完全重复行。
- 按官方 notebook 规则筛选（`-30 <= days_b_screening_arrest <= 30`、`is_recid != -1`、`c_charge_degree != "O"`、`score_text != "NA"`）后得 6,172 人；限定 African-American 与 Caucasian 后 5,278 人，构成 12 个互斥且穷尽的 `race × age × sex` 群体。

## 4. 一键复现

```bash
python download_data.py          # 下载并校验数据
python compas_validation.py      # 正式运行：n=800/1600，每格 200 trials，B=500，alpha=0.1
python verify_compas_validation.py   # 独立核验，预期输出 PASS
```

快速检查（不作为报告结果；输出带 `_quick` 后缀，数值不可引用）：

```bash
python compas_validation.py --quick
```

> 说明：`compas_validation.py` 会重写 `results/` 下的结果与 `compas_reproducibility.json`（含 `runtime_sec` 与文件哈希），属预期行为；重新生成后 `verify_compas_validation.py` 会按新生成的元数据校验。

## 5. 结果文件与报告对照

- `results/compas_real_results.csv`：8 行汇总（Brier/FPR × n=800/1600 × known/estimated），含 paired 差值、标准误与 95% CI → 报告表 5（仓库随包附带）
- `results/compas_real_trials.csv`：800 行逐 trial 配对结果（含标记与误报群体 ID）
- `results/compas_ground_truth.csv`：两个指标各自 12 个群体的真值（24 行）
- `results/compas_split_assignments.csv`：1,000 训练 / 4,278 有限总体的划分（仅 `id` 与 `split`）
- `results/compas_holdout_predictions.csv`：有限总体预测与分组字段（不含姓名）
- `results/compas_reproducibility.json`：数据/脚本/fairaudit 源码/输出哈希、模型参数与软件版本

## 6. 结论边界

- 本验证把原论文 Section 4.2.1（Folktables）的“固定有限总体 + 有放回抽样 + 按有限总体真值判定误报”口径迁移到 COMPAS，**不是原论文 Section 4.2.2 COMPAS 审计的原样复现**；本数据筛选后为 6,172 人，与原论文 COMPAS 审计的 6,781 人不同，不应直接比较人员名单或标记数量。
- 模型只使用 `decile_score` 拟合 logistic 概率校准模型，不是对 COMPAS 内部算法的重建。
- 200 次重复中零误报不能证明真实 FDR 精确为 0；Brier 指标 power 很低，应解释为当前固定模型与群体设计下的保守性，而非“连续指标普遍低效”。

## 7. 引用

- Cherian, J. J. & Candès, E. J. (2024). Statistical Inference for Fairness Auditing. *Journal of Machine Learning Research*, 25(149), 1–49.
- COMPAS 数据：ProPublica, *COMPAS Recidivism Risk Score Data and Analysis*（经原作者仓库分发）。