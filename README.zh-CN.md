# E-DAIC 核心评分与复现

[English](README.md)

主流程生成初始总分和八个条目分，依据访谈片段中的支持和否认证据做方向约束修正，再通过有界投影协调条目分数与更新总分。固定总分对照比较翻转证据方向、重新分配证据前后的条目误差。

## 第 24 轮最终模型与复现范围

正文表 3 比较了基础模型和第 24 轮最终模型。下表为官方 56 人划分的回顾性结果。前期开发已参考该划分，不能据此认定模型在新样本上的优势。去掉一名受试者后，两项总分增益均反转。

| 模型 | 总分 MAE | 总分 RMSE | 总分 CCC | 平均条目 CCC | 条目 MSE |
|---|---:|---:|---:|---:|---:|
| 校准加性模型 | 3.219 | 4.104 | 0.763 | 0.568 | 0.6508 |
| 基础模型 | 3.244 | 4.124 | 0.752 | 0.556 | 0.6503 |
| 第 24 轮 | 3.216 | 4.063 | 0.757 | 0.561 | 0.6281 |

本次[表 S1 复核](workbench/sensitivity/)涵盖条目重选、语音消融和统一预处理。逐一剔除参与者后，精炼模型的条目 MSE 仍低于基础模型。运行 `python workbench/sensitivity/verify.py` 可直接核对[汇总结果](supplement/aggregate/sensitivity/)，无需访谈数据。

1. `run_edaic.py` 运行基础模型及固定总分下的对照实验。`demo.py` 用合成数据验证评分约束。
2. [条目重分配](workbench/profile24.py)和[总分调整](workbench/score24.py)分别计算。[最终组合](workbench/freeze24.py)执行有界投影。[评估](workbench/test24.py)中 `primary`、`profile`、`total_only`、`combined` 依次表示基础模型、仅重分配、仅调总分和最终模型。
3. [嵌套选择](workbench/nested24.py)、[语音分析](workbench/speech26.py)、[中文分析](workbench/chinese27.py)与[后续复核](workbench/audit27.py)用于探索和敏感性分析。第 25–27 轮未替换论文主模型。
4. [补充分析入口](supplement/run_tables.py)使用授权数组复算部分分组和配对结果。运行 `python supplement/run_tables.py --help` 查看参数。`--project` 需要原始研究工作区和旧版分析模块。

研究脚本沿用原有目录。请在隔离的工作副本中运行，部分脚本会写入本地结果。完整复算需要授权语料、预计算特征、前序轮次缓存和表格、模型权重及锁定预测。原数据目录为 `F:/dataset`，语音编码器读取 `hf_cache/hub` 下的 audeering 快照。仓库不分发这些输入。

### 固定总分下的说话人敏感性分析

在 188 场 Wizard-of-Oz 访谈中，屏蔽对齐到访谈者的局部证据前后，反转证据方向导致的条目 MSE 增量均为 0.0451（保留四位小数）。仅保留对齐到参与者的局部证据时，反转和重分配仍使条目 MSE 分别增加 0.0328 和 0.0186。该事后分析保留了共享特征和相邻上下文，第 24 轮模型不变。

[正文第 4.2.3 节和表 S3B 的复现说明](supplement/speaker.md)列出[实验脚本](supplement/speaker.py)与[汇总结果](supplement/aggregate/speaker_summary.json)。无授权数据时，可运行 `python supplement/check_speaker.py` 核对六组估计值和区间端点。

### 精神科医生标记与片段检索

在 182 场可按访谈和词数匹配的访谈中，检索话轮与医生标记重合的平均比例为 40.77%，未检索对照为 27.32%。178 场访谈的配对保留与移除实验未显示两组条目误差有明确差异。片段标记不提供症状归属或证据方向。

在仓库根目录运行 `python supplement/check_passages.py` 核对[检索结果](supplement/aggregate/retrieval.csv)和[表 S3B](supplement/aggregate/S3B.csv)。有授权数据及特征缓存时，可按[复现说明](supplement/passages.md)从基础模型重新计算。此分析不改变第 24 轮方案。

在仓库根目录检查主要入口的导入情况。

```shell
python -c "import sys; sys.path.insert(0, 'workbench'); import freeze24, test24, speech26, chinese27"
```

## 先运行合成示例

在本目录运行下列命令。依赖版本已在 Python 3.13 下验证。

```powershell
python -m pip install -r requirements.txt
python demo.py
```

## 运行正式评估

```powershell
python run_edaic.py --dataset-dir "E:/data/E-DAIC" --feature-cache-dir "E:/data/edaic_features" --evidence-dir "E:/data/edaic_evidence" --split official
```

把三个路径换为本机的授权数据和缓存目录。程序在终端输出汇总指标。

| `--split` 参数 | 评估范围 |
| --- | --- |
| `official` | 官方划分的 56 场访谈，按论文作回顾性评估 |
| `development` | 218 人开发集，三次重复五折交叉验证 |
| `holdout` | 按访谈方式留出 30 场自主访谈，用其余 188 场拟合 |

使用原始缓存复核基础模型时，官方划分总分 MAE 为 3.2437，平均条目 CCC 为 0.5556，对应论文中舍入后的 3.244 和 0.556。

## 数据目录和缓存

`--dataset-dir` 指向 E-DAIC 发布目录，其中包括 `labels/detailed_lables.csv` 和 `data/<id>_P/<id>_Transcript.csv`。转录表包含 `Text` 列。标签文件名中的 `lables` 是运行入口使用的拼写。

`--feature-cache-dir` 下的受试者行顺序以 `edaic_m3.npz` 为准。运行入口会检查带受试者 ID 的缓存。

| 文件 | 数组键 |
| --- | --- |
| `edaic_m3.npz` | `pids`、`split`、`y`、`ST` |
| `edaic_utt_m3.npz` | `pids`、`flat`、`off` |
| `edaic_large.npz` | `GP` |
| `edaic_large_extra.npz` | `c4` |
| `edaic_large_chunks.npz` | `c10`、`tm` |
| `edaic_large_long.npz` | `GP`、`chunk` |
| `edaic_large_pool.npz` | `maxp`、`topic`、`tfidf` |
| `edaic_av.npz` | `audio`、`visual` |
| `edaic_w2v.npz` | `w2v` |
| `edaic_utt.npz` | `U`、`mask` |
| `edaic_stats_rich.npz` | `stats` |

证据缓存按以下相对路径放在 `--evidence-dir` 下。

| 相对路径 | 数组键 |
| --- | --- |
| `dual_polarity/posterior_inputs.npz` | `pids`、`real_rows`、`budget`、`positive`、`paraphrase` |
| `edaic_target_context_attribution/development_directions.npz` | `ids`、`budget`、`turns`、`target`、`neighbors` |
| `edaic_bounded_official_evaluation/heldout_directions.npz` | `ids`、`budget`、`turns`、`target`、`neighbors` |

也可以安装 PyTorch 和 Transformers，用 `--bge-checkpoint` 和 `--nli-checkpoint` 指向本地模型，再重新给访谈片段打分。模型版本见 [evidence.py](evidence.py)。已有片段向量须与转录话轮逐行对应。

## 各文件负责什么

| 文件 | 作用 |
| --- | --- |
| [run_edaic.py](run_edaic.py) | 加载输入，按指定划分评估 |
| [global_scores.py](global_scores.py) | 构建折内特征并估计初始总分与条目分 |
| [evidence.py](evidence.py) | 检索片段，计算或读取证据分数 |
| [directional.py](directional.py) | 拟合方向约束修正并执行有界投影 |
| [comparisons.py](comparisons.py) | 匹配调整幅度，计算配对比较和汇总指标 |
| [demo.py](demo.py) | 用合成输入核对评分流程 |

E-DAIC 数据、特征缓存、逐人预测和模型权重由使用者在本地准备。论文中的 CMDC 和 PDCH 分析使用各自的数据处理流程。
