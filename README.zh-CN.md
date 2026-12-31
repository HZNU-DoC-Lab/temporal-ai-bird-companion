# Temporal AI Birds｜任务结构与时间动力学

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat)](#快速上手)
[![Release](https://img.shields.io/badge/release-v0.1.3-286090?style=flat)](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion/releases/tag/v0.1.3)
[![Code license](https://img.shields.io/badge/code-MIT-22863a?style=flat)](LICENSE)
[![Data license](https://img.shields.io/badge/data-CC%20BY%204.0-007C83?style=flat)](data/LICENSE.md)
[![Repository size](https://img.shields.io/github/repo-size/HZNU-DoC-Lab/temporal-ai-bird-companion?style=flat)](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion)
[![Stars](https://img.shields.io/github/stars/HZNU-DoC-Lab/temporal-ai-bird-companion?style=flat)](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion/stargazers)
[![Forks](https://img.shields.io/github/forks/HZNU-DoC-Lab/temporal-ai-bird-companion?style=flat)](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion/forks)

[English](README.md) · [主要发现](#主要发现) · [快速上手](#快速上手) · [图表与分析](#图表与分析) · [复现范围](#复现范围) · [数据获取](#数据获取)

**论文** · *Task structure predicts temporal dynamics in artificial networks with limited transfer to neural recordings*

## 研究概述

同样是 2.4 秒，一次计完和分三次计完，人实际用的时间会一样吗？对计时网络来说，知道任务要求它响应几次、收到提示的概率有多大，能帮助我们预测它的活动吗？

我们先用试次时长和间隔模式预测网络活动的六项特征，再加入目标响应次数和提示概率。在留出的计时任务中，平均绝对误差在 GRU 中降低了 **21.02%**，在 LSTM 中降低了 **26.17%**。

我们还检验了人工网络中观察到的规律能否推广到脑记录。这项分析沿用早期基于 575 个模型选定的高斯过程模型。在猕猴和人类数据中，它的预测误差都高于直接用均值预测的误差。

## 主要发现

**怎样读图 2** · 先看加入两项任务要求后，六项活动特征的预测误差分别改变了多少，再比较 GRU 和 LSTM 的结果。图 2 衡量的是对网络活动的预测。人的实际计时结果见图 4。

[![Figure 2](figures/main/Figure_2.png)](docs/paper_figures/README.md)

**源数据** · [图 2 · 各项指标的误差](data/aggregates/figures/data/metric-errors.csv) · [分架构、分折结果](data/reference/main.csv) · [跨系统预测](data/reference/biological.csv)

我们将等价任务整组留出，分别检验各类架构，再将网络结果与人类行为和神经记录比较。

| 研究问题 | 比较方法 | 主要发现与适用范围 |
| --- | --- | --- |
| 任务要求能帮助预测新任务中的网络活动吗？ | 我们共评估 4,262 个 GRU 和 LSTM 模型。主分析纳入五个种子齐全的 4,160 个模型，合并两种架构拟合岭回归。等价任务整组留出，分架构评分。 | GRU 的 367 个任务组中，标准化平均绝对误差从 0.5013 降至 0.3959，在 LSTM 的 374 个任务组中从 0.6373 降至 0.4705。两种架构的每一折误差都比基线低。 |
| 哪些特征的预测改善最大？ | 我们逐项比较六个特征，并检查没有检测到响应的任务组。 | 对神经单元在试次内依次活动的预测改善最大，GRU 和 LSTM 的误差分别下降 56.18% 和 50.74%。GRU 的边界收敛误差却上升 30.00%。未检测到响应的任务组也有总体增益。 |
| 换一种网络结构，结果还成立吗？ | 我们在 12 个代表条件下分别拟合预测模型，比较放电率循环网络与因果时间卷积网络（TCN）。 | 放电率循环网络的误差增加 0.53%（五个种子）。TCN 的误差降低 23.39%，只测了种子 0。 |
| 分三次计时会改变人的表现吗？ | 23 人分别复现一个或三个间隔，目标总时长依次为 1.6、2.4 和 3.6 秒。同时检查 20 人的脑磁图（MEG）。 | 分三次计时平均分别多用 249、369、430 毫秒。原分析的 MEG 差异未通过 Holm 校正。ICA 后，1.6 秒条件下调整实际完成时间的起终点距离差异在两种梯度计阈值下均通过 144 项 Holm 校正，未调整差异均未通过。 |
| 人工网络中的规律能推广到脑记录吗？ | 我们将基于 575 个模型选定并冻结的高斯过程模型与均值基线比较。这项分析和主分析中的岭回归分别评估。 | 猕猴背内侧额叶皮层（DMFC）的预测误差比均值基线高 3.29%，15 人脑电（EEG）高 13.63%。探索性 EEG 和 MEG 再校准也未显示一致优势。 |

我们还分析了 128 组 GRU 和 LSTM 训练对照、432 种简单机制条件、240 组时间常数扰动以及其他动物数据。各项比较的样本量与不确定性见[完整结果](docs/manuscript/RESULTS.md)和[图表索引](docs/results-map.md)。

[研究细节与补充结果](docs/analysis-guide.zh-CN.md)

### 敏感性分析

100 ms 时能检出反应的 8 个任务中，7 个在 120 ms 时序列性上升。平均增加 0.009，检出率下降 14.95 个百分点。MEG 在 3、4、5 pT 下的神经差异均未通过多重比较校正。5 pT 下，模型在可用样本中优于全部打乱结果。只比较各阈值下均符合条件的同一批 12 人时，有 104 次打乱的误差更低。

[方法与 20 份敏感性分析 CSV](docs/sensitivity.md) · [逐任务变化](data/sensitivity/rate_tasks.csv) · [MEG 样本](data/sensitivity/meg_counts.csv) · [置换检验](data/sensitivity/permutation.csv)

[ICA 敏感性分析](docs/sensitivity.md#post-hoc-ica-sensitivity-in-supplementary-note-5) · [代码](scripts/meg_ica.py) · [模型预测](data/sensitivity/ica_H2_comparison.csv) · [轨迹差异](data/sensitivity/ica_H3_comparison.csv)

1.6 秒条件下，逐人剔除的 40 次回归估计均为正。每套设置下只有 3 人在三间隔条件中没有多用时间。[全部 144 项比较](data/sensitivity/meg_holm144.csv) · [逐人剔除汇总](data/sensitivity/ica_loo.csv)

## 快速上手

### 环境与命令

在仓库根目录使用独立的 Python 3.12 环境，先检查发布包，再复算公开统计。

~~~bash
python -m pip install -r requirements.txt
python run.py verify
python run.py statistics
~~~

### 预期输出

命令核对文件清单并报告 140 张绘图表和 32 个原始面板。每次运行都会打印在 `outputs/` 下创建的独立目录。统计命令会[重算图 1h 的 1,000 次任务打乱](src/temporal_ai_birds/analysis/task_shuffles.py)，将每次误差和汇总写入本次运行目录内的 `outputs/shuffles/`。

### 重绘论文图表

Python 绘图使用独立环境。Windows 用户请将下方的 `.venv-fig/bin/python` 替换为 `.venv-fig/Scripts/python.exe`。

~~~bash
python -m venv .venv-fig
.venv-fig/bin/python -m pip install -r configs/requirements-figures.txt
python run.py figures --figure-python .venv-fig/bin/python
~~~

在打印出的目录内打开 `visualization/build-statistics/`，可查看 5 幅主图和 4 幅补图。图 1 从 b 面板开始，a 面板需要单独授权。

如需一次运行以上三步，请使用 `python run.py reproduce --figure-python .venv-fig/bin/python`。原始流程见[命令指南](docs/runtime.md)。

## 图表与分析

| 图号 | 分析 | 源数据 | 代码 |
| --- | --- | --- | --- |
| [图 1b–h](figures/main/Figure_1b-h.png) | 留出任务上的预测 | [面板数据](docs/figure-inputs.zh-CN.md#图-1) | [绘图脚本](src/temporal_ai_birds/visualization/redraw.py) |
| [图 2](figures/main/Figure_2.png) | 六种活动特征的预测误差 | [面板数据](docs/figure-inputs.zh-CN.md#图-2) | [绘图脚本](src/temporal_ai_birds/visualization/redraw.py) |
| [图 3](figures/main/Figure_3.png) | 架构与任务效应 | [面板数据](docs/figure-inputs.zh-CN.md#图-3) | [绘图脚本](src/temporal_ai_birds/visualization/redraw.py) |
| [图 4](figures/main/Figure_4.png) | 时距复现与脑磁反应 | [面板数据](docs/figure-inputs.zh-CN.md#图-4) | [绘图脚本](src/temporal_ai_birds/visualization/redraw.py) |
| [图 5](figures/main/Figure_5.png) | 神经活动预测与校准 | [面板数据](docs/figure-inputs.zh-CN.md#图-5) | [绘图脚本](src/temporal_ai_birds/visualization/redraw.py) |
| [图 S1](figures/supplementary/Supplementary_Figure_1.png) | 训练与检出对照 | [面板数据](docs/figure-inputs.zh-CN.md#图-s1) | [绘图脚本](src/temporal_ai_birds/visualization/redraw.py) |
| [图 S2](figures/supplementary/Supplementary_Figure_2.png) | 试次时序与干预 | [面板数据](docs/figure-inputs.zh-CN.md#图-s2) | [绘图脚本](src/temporal_ai_birds/visualization/redraw.py) |
| [图 S3](figures/supplementary/Supplementary_Figure_3.png) | 行为与脑磁对比 | [面板数据](docs/figure-inputs.zh-CN.md#图-s3) | [绘图脚本](src/temporal_ai_birds/visualization/redraw.py) |
| [图 S4](figures/supplementary/Supplementary_Figure_4.png) | 不同动物系统的时间特征 | [面板数据](docs/figure-inputs.zh-CN.md#图-s4) | [绘图脚本](src/temporal_ai_birds/visualization/redraw.py) |

[敏感性分析与迁移检验](docs/methods.md#sensitivity-checks-and-transfer)

## 复现范围

| 复现任务 | 已提供材料 | 额外条件 |
| --- | --- | --- |
| L1 · 重绘图表 | [面板表](data/panels) · [绘图代码](src/temporal_ai_birds/visualization/build.py) | Python 绘图环境，图 1a 需单独授权 |
| L2 · 核对统计 | [任务预测与跨系统比较](docs/analysis-guide.zh-CN.md) | 重建 19,968 个预测误差。重新拟合模型需要原始输入。 |
| L3 · 重跑实验 | [方法与输入要求](docs/data-availability.md) | 原始记录、任务定义和模型检查点 |

[详细方法、结果与局限](docs/analysis-guide.zh-CN.md)

[统计重算与原始输入条件](docs/analysis-reproduction.md) · 主网格从公开模型特征重拟合。图 5 的原始高斯过程拟合需要外部输入。

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| [run.py](run.py) | 运行入口 |
| [configs](configs) | 命令、依赖与原始路径 |
| [src/temporal_ai_birds](src/temporal_ai_birds) | 科研与绘图代码 |
| [scripts](scripts) | 流程工具 |
| [data/aggregates](data/aggregates) | 汇总输入 |
| [data/panels](data/panels) | 图源表与面板索引 |
| [data/reference](data/reference) | 参考结果 |
| [figures/main](figures/main) | 主图 |
| [figures/supplementary](figures/supplementary) | 补图 |
| [figures/analysis](figures/analysis) | 其他分析图 |
| [tests](tests) | 软件检查 |
| [docs](docs) | 方法与复现说明 |

## 数据获取

我们提供 194 份分析和绘图 CSV 以及 99 个图件文件。[记录来源](docs/DATA_SOURCES.md)列出了猕猴和人类原始数据的获取途径。图 1a 的[单独授权插图](docs/third-party-notices.md)未随包提供。

[下载源数据](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion/releases/download/v0.1.3/plotting-data.zip) · [下载图件](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion/releases/download/v0.1.3/figures.zip) · [数据来源与条款](docs/data-availability.md) · [全部下载](DOWNLOADS.md)

## 引用

引用软件时，请按 [CITATION.cff](CITATION.cff) 引用 HZNU-DoC-Lab 发布的 [v0.1.3](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion/releases/tag/v0.1.3)。使用神经记录时，请同时引用[原始研究及对应数据版本](docs/DATA_SOURCES.md)。

首次发布 · 2026-12-21 UTC

## 许可

作者编写的代码采用 [MIT 许可](LICENSE)。作者原创的汇总数据和图表采用 [CC BY 4.0 许可](data/LICENSE.md)。第三方数据、模型及其他材料沿用各自的许可条款。

## 联系与反馈

如有复现问题，请在 [Issue](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion/issues) 中注明软件版本、运行命令、相关图号或分析及实际输出。请勿附上个人数据或受限材料。
