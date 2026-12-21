# Figure source data · 绘图数据

[English](../README.md) · [中文](../README.zh-CN.md) · [Reproduction](../docs/reproduction.md) · [Results](../paper_figures/README.md) · [Data](../docs/data-availability.md)

[统计报告](../STATISTICAL_RESULTS_REPORT.md) · [论文面板索引](../publication/panels.csv) · [R 读表与绘图](redraw.R)

**直接使用**　克隆本分支即有 [140 份绘图和统计 CSV](../data/figures/index.csv)，包括 12 张总览、44 份论文面板、15 份统计表、11 份重算表、1 份运行索引、46 份来源表和 11 份人类结果汇总。可从索引的 path 列读取全表。无需下载附件或重新训练。

从仓库根目录运行 `Rscript reproducibility/redraw.R`。示例只使用基础 R，按索引检查行列数，再将大网格预测、MEG 时长调整、EEG 和 MEG 的打乱分布写进 `outputs/birds-replot.pdf`。用 RStudio 时请先把工作目录设为仓库根目录。单读一个文件可用 `read.csv("data/figures/F01.csv", encoding="UTF-8", check.names=FALSE)`。

## 按用途选表

| 需要的内容 | 文件和粒度 |
| --- | --- |
| [总览图](../figures/) | data/figures 中的 F01–F12，每行是一个系列中的一个点。`category` 为横向条形图的分组，`series` 为图例，`estimate` 是估计值，`lower/upper` 的含义见 `note`。 |
| [论文分图](../publication/source/) | F1a–F7b、S1a–S9b，每个面板一个 CSV。图号与总览图独立。[面板词典](../publication/panels.csv) 列出单位和原表。 |
| [统计表](../publication/tables/) | T1–T12，沿用 12 月 19 日图版。最新人类结果见下。 |
| [模型和生物源表](../data/figures/data/) | 原 TSV 转 CSV，保留原列及精度。逐模型 `data/figures/data/model-inputs.csv`、行为 `data/figures/data/paired_behavior.csv`、逐指标留出误差 `data/figures/data/metric-errors.csv`、时间常数 `data/figures/data/rate-tau.csv`、小鼠 `data/figures/data/H4-intervention-main-table.csv`。 |
| 冻结附表 `data/figures/publication/frozen/` | 旧 EEG、行为、fMRI、动物对照。paired 的 excess 为模型误差减参照误差。 |
| [汇总与重算](../results/) | 主结果、逐条件差异、共同支持、基线和效应。不同表有重叠，不能相加。 |

## 12 月 20 日新增人类结果

MEG 评分 `data/figures/human/meg_scores.csv` · EEG 评分 `data/figures/human/eeg_scores.csv` · MEG 任务均值 `data/figures/human/meg_cells.csv` · EEG 任务均值 `data/figures/human/eeg_cells.csv` · MEG 配对及校正 `data/figures/human/meg_duration.csv`

- `*_scores` 按 mode 与 context 唯一。pooled 对人等权。mean、total、duration、model 分别是均值、总时长、基础时长和人工模型的标准化绝对误差。vs_total 为模型减总时长，total_lo/hi 为差值的重抽样区间。frozen 为原值，scale 为留人尺度校准，scale_cue 额外调整 EEG 提示截距。
- `*_cells` 每种方法、情境、计时次数、总时长、指标一行。observed 和四列预测在指标自身尺度，loss_ 前缀为该组平均标准化绝对误差。缺测使每格人数不同，整体结果以 scores 为准。
- `*_null` 每种方法保留相同的 1,000 个打乱位置，编号从 1 起。不要把不同方法堆成更多独立打乱。null_better 按严格小于计算，绝对差不超过 1e−12 算持平。
- `*_H2` 为原冻结逐指标与合并结果。meg_H3 和 eeg_cues 保留原配对对比。meg_duration 为不同目标总时长下三段减单段，dt 以秒计，low/high 为逐项 95% 区间，holm12 与 holm24 分别是分方法与合并校正。空缺不可填零。
- 来源为 birds-calibration-eeg-c9eb8b2db378、birds-sss-summary-6c484817e272、birds-duration-d30dff3daf17、birds-public-local-eeg-neural-7a864ea7f95e。在授权环境用 原始信号处理须取得源数据 依次传入上述四个结果目录，在独立输出目录运行。归档仅含汇总，不含原始信号、参与者标识和逐试次数据。

## 回读

从根目录运行 `python reproducibility/verify.py`、`python reproducibility/plot_overview.py` 和 `python reproducibility/plot_tables.py`。后两项分别校验总览图绘图值、所有 TSV 转换和面板行数。索引的 path 相对仓库根，fields 以竖线分隔，rows 不含标题。两张原始图号系统共用部分统计结果，按分析目的选用一套即可。
