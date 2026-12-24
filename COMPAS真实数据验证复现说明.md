# COMPAS 真实数据验证：复现说明

## 1. 实验定位

本实验把原论文 Section 4.2.1（Folktables）的“固定有限总体 + 有放回抽样 + 按有限总体真值判定误报”口径迁移到 COMPAS，属于新增验证，**不是原论文 Section 4.2.2 COMPAS 审计的原样复现**。

本地官方仓库数据按官方 notebook 的规则筛选后为 6,172 人，与原论文 COMPAS 审计所写的 6,781 人不同。因此不应直接比较二者的人员名单或标记数量。

## 2. 数据核验

- 文件：`data/compas-scores-two-years.csv`
- 来源：https://raw.githubusercontent.com/jjcherian/fairaudit/main/data/compas-scores-two-years.csv
- SHA256：`c451db85908b2f7fef1d83203bedf6b71ecda0d5af468d82ae62178f91d0cc7d`
- 原始规模：7,214 行、53 列；`id` 唯一，无完全重复行。
- 官方 notebook 筛选：`-30 <= days_b_screening_arrest <= 30`、`is_recid != -1`、`c_charge_degree != "O"`、`score_text != "NA"`；筛选后 6,172 人。
- 为避免全部种族直接交叉产生极稀疏单元，限定 African-American 与 Caucasian，共 5,278 人。
- `race × age_cat × sex` 为 2×3×2=12 个互斥且穷尽的群体；关键字段无缺失。

## 3. 固定模型与有限总体

- 按 `two_year_recid` 分层，以 seed=20261221 固定抽取 1,000 人训练；其余 4,278 人完全不参与拟合，作为有限总体。
- 模型只使用 `decile_score`：标准化后拟合 logistic 概率校准模型。它不是对 COMPAS 内部算法的重建。
- 在有限总体上，`prediction_probability >= 0.5` 与原文的 `decile_score >= 5` 完全等价。
- 模型诊断（报告 5.4 节）：训练集 AUC 0.703、Brier 0.217；有限总体 AUC 0.713、Brier 0.215；有限总体 10 等宽分箱 ECE 0.017（7 个非空箱）。`model_diagnostics.py` 可复算，`compas_reproducibility.json` 的 `model_diagnostics` 字段保存完整精度。
- Brier：在 4,278 人上计算，epsilon=0，theta_P=0.214995，8 个真实备择。若机械使用 epsilon=0.05，则没有真实备择，故不与 FPR 共用阈值。
- FPR：在有限总体中 `Y=0` 的 2,265 人上计算，损失为 `1{p>=0.5}`，epsilon=0.05，theta_P=0.333775，5 个真实备择。
- 两个指标的总体、epsilon 和真实备择不同，power 不应直接作因果解释。

## 4. 一键复现

建议使用独立虚拟环境。当前正式运行的软件版本已写入 `requirements-compas.txt` 和 `results/compas_reproducibility.json`。

```powershell
python -m pip install -r requirements-compas.txt
python compas_validation.py
python verify_compas_validation.py
python model_diagnostics.py
```

快速检查（不作为报告结果）：

```powershell
python compas_validation.py --quick
```

`--quick` 输出带 `_quick` 后缀（5 trials、B=100），只用于检查代码能否跑通，数值与正式结果不同，不能引用。本次交付的正式结果目录只保留正式文件，不包含 `--quick` 冒烟测试输出。

正式设置：n=800/1600，每格 200 次 paired trials，B=500，alpha=0.1。known 与 estimated 在同一次 trial 中共用抽样索引和 bootstrap seed；estimated 在当前样本及 bootstrap 样本中重新估计目标值。误报只按有限总体真值判定。

独立核验脚本不调用主实验函数，而是重新检查原始筛选、训练/评估划分、12 个群体真值、800 个 paired trials、8 行汇总、配对 95% 置信区间及输出文件 SHA256。成功时输出 `PASS`。

## 5. 正式结果

各数值单元格均为 known / estimated。

| 指标 | n | pooled FDR | 平均标记数 | power |
|---|---:|---:|---:|---:|
| Brier | 800 | 0.000 / 0.000 | 0.145 / 0.155 | 0.018 / 0.019 |
| Brier | 1600 | 0.000 / 0.000 | 0.460 / 0.580 | 0.058 / 0.073 |
| FPR | 800 | 0.000 / 0.000 | 1.370 / 1.590 | 0.274 / 0.318 |
| FPR | 1600 | 0.000 / 0.000 | 3.510 / 3.660 | 0.702 / 0.732 |

estimated 的平均标记数在四个条件下均增加。Brier n=800 的 Delta power=+0.00125，配对 95% CI 为 [-0.00652, 0.00902]，未排除 0；其余三格依次为 +0.015 [0.00408, 0.02592]、+0.044 [0.02157, 0.06643]、+0.030 [0.01563, 0.04437]。

所有条件均未观察到误报，但 200 次重复中的零误报不能证明真实 FDR 精确为 0。Brier 的功效很低，应如实解释为当前固定模型与群体设计下的保守性，而不是“连续指标普遍低效”。新实验使用互斥群体，不能替代“连续指标 × 重叠群体”的联合偏离测试。

## 6. 输出文件

- `results/compas_real_results.csv`：8 行正式汇总及 paired 差值、标准误、95% CI。
- `results/compas_real_trials.csv`：800 行逐 trial 配对结果，含实际标记与误报群体 ID。
- `results/compas_ground_truth.csv`：两个指标各自的 12 个群体真值。
- `results/compas_split_assignments.csv`：训练/有限总体划分，只含 `id` 和 `split`。
- `results/compas_holdout_predictions.csv`：有限总体预测与分组字段，不含姓名。
- `results/compas_reproducibility.json`：数据、脚本、fairaudit 源码及输出哈希，模型参数、模型诊断（`model_diagnostics`）和软件版本。
- `verify_compas_validation.py`：独立复算与一致性核验。
- `model_diagnostics.py`：复算 AUC/Brier/ECE 并与 `compas_reproducibility.json` 核对。

说明：`compas_real_results.csv` 的 `runtime_sec` 列记录实际运行耗时，重跑时每次不同；`compas_reproducibility.json` 中的 `output_sha256` 对应本次交付文件的字节内容。重跑后除 `runtime_sec` 与上述哈希外，所有数值列与 `compas_real_trials.csv` 应逐位一致（随机种子固定）。

## 7. 复核记录（2026-12-21）

- 原始数据：7,214×53，`id` 唯一、无完全重复行，SHA256 与记录一致；筛选得 6,172 人，限定两种族后 5,278 人，关键字段无缺失。
- 划分：训练 1,000 人 / 有限总体 4,278 人，互不重叠；`two_year_recid` 阳性率分别为训练 0.4700、全体 0.4704、有限总体 0.4705，符合按该字段分层。
- 模型：仅用 1,000 人独立重拟合，预测与 `compas_holdout_predictions.csv` 最大差 1.1e-16；若误用全部 5,278 人拟合则预测最大差 8.2e-3，说明文件确实只用了训练集；`p>=0.5` 与 `decile_score>=5` 完全等价。
- 群体真值：24 行（2 指标×12 组）逐组复算组规模、均值、方差、总体差与备择标记均一致；Brier 总体 4,278 人、最小组 49 人、8 个备择；FPR 总体 2,265 人、最小组 39 人、5 个备择。
- 逐 trial：800 行（4 块×200）无缺失、无重复，seed 公式正确；逐行复算 `flags`、`false_flags`、`fdp`、`power` 均自洽，所有标记组都属于真实备择，误报为 0。
- 抽样重放：按每行 seed 重放全部 800 次抽样，`sample_theta` 最大差 0，空组数、小组（≤25）数完全吻合，且没有任何 ≤25 人的小组被标记。
- fairaudit 复核：每个条件随机抽 2 个 trial（共 16 次已知/估计审计）重跑，`flags`、误报数、标记组 ID 与记录逐项一致。
- 汇总与区间：8 行汇总的 `total_flags`、`mean_*`、`pooled_fdr` 与逐 trial 一致；`delta_*`、配对标准误及 95% CI 由逐 trial 独立复算一致。
- 报告：表 5 与 `compas_real_results.csv` 四舍五入一致；正文关键数字（0.214995、0.333775、6172、6781、4278、2265、+0.00125、0.073、0.732 等）核对一致。
- 模型诊断：由固定训练/有限总体划分复算 AUC 0.7029/0.7133、Brier 0.2174/0.2150、有限总体 10 等宽分箱 ECE 0.0169，报告四舍五入为 0.703/0.713、0.217/0.215、0.017。