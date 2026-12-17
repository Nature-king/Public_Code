# E-DAIC 核心评分与复现

[English](README.md)

主流程生成初始总分和八个条目分，依据访谈片段中的支持和否认证据做方向约束修正，再通过有界投影协调条目分数与更新总分。固定总分对照比较翻转证据方向、重新分配证据前后的条目误差。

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

使用原始缓存复核时，官方划分总分 MAE 为 3.2437，平均条目 CCC 为 0.5556，对应论文中舍入后的 3.244 和 0.556。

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
