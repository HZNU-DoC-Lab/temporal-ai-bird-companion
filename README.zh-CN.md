# Temporal AI Birds｜任务结构与时间动力学

**Task structure predicts temporal dynamics in artificial networks with limited transfer to neural recordings** 的论文配套代码及衍生研究结果。

[English](README.md) · [复现](docs/reproduction.md) · [方法](docs/methods.md) · [数据](docs/data-availability.md) · [论文图件](paper_figures/README.md)

## 研究问题

在计时任务中，除了试次持续时间和间隔模板，计时次数和外部提示概率是否能够帮助预测网络内部活动？本研究训练 GRU 和 LSTM，比较代表条件下的 rate-RNN 和因果 TCN，并分析已有的人类和动物神经记录。

在已评价的 4,262 个 GRU/LSTM 模型中，主分析纳入具有完整五种子的 4,160 个模型。等价任务条件整组留出，合并拟合 Ridge 后分别评价两种架构。代表条件比较包含 12 个条件，三种循环网络使用五个种子，TCN 使用首种子。

## 主要发现

- 加入计时次数和提示概率后，相对于时长与模板基线，GRU 和 LSTM 的标准化留出误差分别下降 **21.02%** 和 **26.17%**。全试次序列性的预测增益最大，分别为 56.18% 和 50.74%。
- 零检出任务组中也有预测增益。代表条件下首种子 TCN 改善 **23.39%**，五种子 rate-RNN 的整体增益为 −0.53%。
- 冻结映射预测猕猴 DMFC 和 15 名人类 EEG 时，误差分别比均值基线高 3.29% 和 13.63%。探索性 EEG 和 MEG 校准未显示一致的预测优势。
- 相同目标总时长下，人类三次计时的平均完成时间分别延长 249、369 和 430 毫秒。MEG 神经差异未通过 Holm 多重比较校正。

其他结果包含 128 个 GRU/LSTM 对照位置、432 项简单机制、240 项代表模型时间常数扰动和动物补充分析。[完整统计报告](STATISTICAL_RESULTS_REPORT.md)提供分母、效应量与不确定性。

## 快速开始

从仓库根目录使用 Python 3.12。

```bash
python -m pip install -r requirements.txt
python scripts/check_release.py
python scripts/reproduce.py --review-dir outputs/review
```

CPU 流程核验数据、重算分组统计和代表条件 Ridge 回归，并重绘统计审阅图集、生成 PDF。产物写入忽略的 outputs 目录；重复运行时选择新的审阅输出目录。

## 复现范围

| 路线 | 本库提供 | 其他所需输入 |
| --- | --- | --- |
| 主网格与代表条件 | 模型汇总、留出误差、预测器与核验 | 已验证的汇总复算无需其他输入 |
| 数据图与图集 | 140 份 CSV、索引、论文数据图及可重绘图集 | Figure 1a 待出版许可；论文组合版式独立制作 |
| 循环网络与 TCN | 原任务、训练、评价、几何等科学实现与配置 | PyTorch 环境、检查点、原数值资格资料 |
| 生物分析 | 汇总结果、原数据来源及部分方法代码 | 原始记录、映射输入和源分析环境 |

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| scripts/ | 公开版核验和统计复现入口 |
| research/ | 分组预测和行为协变量分析 |
| data/、results/ | 数值输入、绘图表与参考结果 |
| paper_figures/ | 当前论文数据图及来源映射 |
| publication/、figures/ | 统计审阅图集与重绘代码 |
| development/ | 原科研方法实现 |
| docs/、reproducibility/ | 数据、方法与复现说明 |

<a id="gallery"></a>

## 图表与数据

- [全部 140 份绘图 CSV 与索引](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion/releases/download/v0.1.0/plotting-data.zip)
- [全部 99 个图件文件](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion/releases/download/v0.1.0/figures.zip)
- [逐张图、逐份 CSV 下载](DOWNLOADS.md)
- [当前论文图件与对应输入](paper_figures/README.md)
- [原始数据来源](docs/data-availability.md)

## 引用

[CITATION.cff](CITATION.cff) 提供软件引用信息，[v0.1.0](https://github.com/HZNU-DoC-Lab/temporal-ai-bird-companion/releases/tag/v0.1.0) 为固定发布版本。使用源记录时引用相应数据集。

## 许可

本项目自有软件采用 [MIT License](LICENSE)，第三方源记录及图件遵循原许可。见[第三方声明](docs/third-party-notices.md)。
