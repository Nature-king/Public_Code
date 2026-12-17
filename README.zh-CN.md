# 从多模态访谈估计 PHQ-8 症状分数

[English](README.md)

两段访谈的 PHQ-8 总分可以相同，具体症状却可能不同。这里公开论文在 E-DAIC 上使用的逐项评分代码，以及固定总分后翻转证据方向、调换证据归属的对照实验。

## 先跑示例

在仓库根目录运行以下命令。依赖版本已在 Python 3.13 下验证。

```sh
python -m pip install -r requirements.txt
python demo.py
```

示例使用合成输入，检查八项分数是否在允许范围内，以及加总是否等于目标总分。

## 复现 E-DAIC 实验

使用已获授权的 E-DAIC 数据。运行入口需要 *labels/detailed_lables.csv*、带 *Text* 列的受试者转录文件，以及按受试者对齐的特征和证据缓存。

```sh
python run_edaic.py --dataset-dir path/to/EDAIC --feature-cache-dir path/to/feature_caches --evidence-dir path/to/evidence_caches --split official
```

*official* 对应论文的官方划分回顾性评估。*development* 运行重复五折验证，*holdout* 运行按访谈方式留出的评估。程序输出汇总指标。

特征文件、数组键和证据缓存的路径见[英文版的输入说明](README.md#feature-caches)。如果需要重新给访谈片段打分，可安装 PyTorch 和 Transformers，并使用 *--bge-checkpoint* 和 *--nli-checkpoint* 替代 *--evidence-dir*。BGE-M3 片段向量需要与转录话轮逐行对应。

| 文件 | 用途 |
| --- | --- |
| [run_edaic.py](run_edaic.py) | 加载输入并按指定划分评估 |
| [directional.py](directional.py) | 拟合方向约束修正并执行有界投影 |
| [global_scores.py](global_scores.py) | 构建折内特征，估计初始总分和条目分 |
| [evidence.py](evidence.py) | 检索访谈片段，计算或读取证据分数 |
| [comparisons.py](comparisons.py) | 匹配修正幅度，计算配对比较和评分指标 |
| [demo.py](demo.py) | 用合成输入检查评分流程 |

数据、缓存、逐人预测和模型权重由使用者在本地准备。CMDC 和 PDCH 的实验使用各自的数据处理流程。
