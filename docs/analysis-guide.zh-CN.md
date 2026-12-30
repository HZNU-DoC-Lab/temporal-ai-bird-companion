# 研究细节与原始命令

[首页](../README.zh-CN.md) · [运行路径](runtime.md)

以下原始命令在 `python run.py prepare --out outputs/native` 创建的目录中运行。链接指向当前版本中相应的文件。

## 主要发现

**怎样读图 2** · 先看加入两项任务要求后，六项活动特征的预测误差分别改变了多少，再比较 GRU 和 LSTM 的结果。图 2 衡量的是对网络活动的预测。人的实际计时结果见图 4。

[![Figure 2](../figures/main/Figure_2.png)](paper_figures/README.md)

**源数据** · [图 2 · 各项指标的误差](../data/aggregates/figures/data/metric-errors.csv) · [分架构、分折结果](../data/reference/main.csv) · [跨系统预测](../data/reference/biological.csv)

| 研究问题 | 怎样比较 | 结果及适用范围 |
| --- | --- | --- |
| 任务要求能帮助预测新任务中的网络活动吗？ | 我们共评估 4,262 个 GRU 和 LSTM 模型。主分析纳入五个种子齐全的 4,160 个模型，合并两种架构拟合岭回归。等价任务整组留出，分架构评分。 | GRU 的 367 个任务组中，标准化平均绝对误差从 0.5013 降至 0.3959，在 LSTM 的 374 个任务组中从 0.6373 降至 0.4705。两种架构的每一折误差都比基线低。 |
| 哪些特征的预测改善最大？ | 我们逐项比较六个特征，并检查没有检测到响应的任务组。 | 对神经单元在试次内依次活动的预测改善最大，GRU 和 LSTM 的误差分别下降 56.18% 和 50.74%。GRU 的边界收敛误差却上升 30.00%。未检测到响应的任务组也有总体增益。 |
| 换一种网络结构，结果还成立吗？ | 我们在 12 个代表条件下分别拟合预测模型，比较放电率循环网络与因果时间卷积网络（TCN）。 | 放电率循环网络的误差增加 0.53%（五个种子）。TCN 的误差降低 23.39%，只测了种子 0。 |
| 分三次计时会改变人的表现吗？ | 23 人分别复现一个或三个间隔，目标总时长依次为 1.6、2.4 和 3.6 秒。同时检查 20 人的脑磁图（MEG）。 | 分三次计时平均分别多用 249、369、430 毫秒。原分析的 MEG 差异未通过 Holm 校正。ICA 后，1.6 秒条件下调整实际完成时间的起终点距离差异在两种梯度计阈值下均通过校正。 |
| 人工网络中的规律能推广到脑记录吗？ | 我们将基于 575 个模型选定并冻结的高斯过程模型与均值基线比较。这项分析和主分析中的岭回归分别评估。 | 猕猴背内侧额叶皮层（DMFC）的预测误差比均值基线高 3.29%，15 人脑电（EEG）高 13.63%。探索性 EEG 和 MEG 再校准也未显示一致优势。 |

我们还分析了 128 组 GRU 和 LSTM 训练对照、432 种简单机制条件、240 组时间常数扰动以及其他动物数据。各项比较的样本量与不确定性见[完整结果](manuscript/RESULTS.md)和[图表索引](results-map.md)。

## 快速上手

### 环境与命令

在仓库根目录使用独立的 Python 3.12 环境运行下列命令。

```bash
python -m pip install -r requirements.txt
python scripts/check_release.py
python scripts/reproduce.py --review-dir outputs/review
```

### 预期输出

CPU 流程核验发布表、复算分组统计与代表条件下的岭回归，重绘统计审阅图集并生成 PDF。示例写入 [outputs/review/](../scripts/reproduce.py)，再次执行时请为 `--review-dir` 指定新目录。

### 重绘论文图表

[论文绘图流程](visualization/README.md)使用[聚合 CSV](../data/panels/index.csv)直接生成图 1b–h、图 2–5、补图 S1–S4 的 59 个定量面板及 13 张补充表。结果写入 [visualization/build-statistics/](../src/temporal_ai_birds/visualization/build.py)。

```bash
python -m pip install -r visualization/requirements.txt
python visualization/build.py
```

## 图表与分析

[绘图流程](reproducibility/PLOTTING.md) · [统计代码](../src/temporal_ai_birds/analysis/analysis.py)

| 图号 | 怎样比较 | 结果与依据 |
| --- | --- | --- |
| [图 1b–h](../figures/main/Figure_1b-h.png) | 在留出的任务中比较两组预测变量。 | 加入目标响应次数和提示概率后，两种架构的平均预测误差都下降了。 [源数据](../data/aggregates/figures/data/primary.csv) |
| [图 2](../figures/main/Figure_2.png) | 分别比较六项活动特征的预测误差。 | 神经单元依次活动的程度最能体现两组预测变量的差别。 [源数据](../data/aggregates/figures/data/metric-errors.csv) |
| [图 3](../figures/main/Figure_3.png) | 在代表条件下比较不同架构。 | TCN 的误差下降，放电率循环网络的误差略有上升。 [源数据](../data/aggregates/figures/data/predictions.csv) |
| [图 4](../figures/main/Figure_4.png) | 比较同一人一次和分三次计时的总用时。 | 三个目标总时长下，分三次计时的平均用时都更长。 [源数据](../data/aggregates/figures/review/tables/T15-times.csv) |
| [图 5](../figures/main/Figure_5.png) | 比较冻结的高斯过程模型与均值基线对脑记录的预测。 | 在猕猴和人类数据中，均值基线的误差都更低。 [源数据](../data/aggregates/figures/data/H2-decomposition.csv) |

图 1a 未公开。[论文图件](paper_figures/README.md)和[统计复核图集](reproducibility/PLOTTING.md)采用不同编号。

## 复现范围

| 复现目标 | 现有材料 | 还需要什么 |
| --- | --- | --- |
| 主网格与代表条件 | 模型汇总、留出误差、预测器与核验 | 已验证的汇总复算无需其他输入 |
| 数据图与图集 | 140 份原发布 CSV、32 份论文图版聚合 CSV、索引及两套可重绘图集 | Figure 1a 待出版许可 |
| 循环网络与 TCN | 原任务、训练、评价、几何等科学实现与配置 | PyTorch 环境、检查点、原数值资格资料 |
| 生物分析 | 汇总结果、原数据来源及部分方法代码 | 原始记录、映射输入和源分析环境 |
[研究方法](methods.md) · [图表与分析](results-map.md) · [复现说明](reproduction.md) · [数据来源](data-availability.md) · [下载](../DOWNLOADS.md)
