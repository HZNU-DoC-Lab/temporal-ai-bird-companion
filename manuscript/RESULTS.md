# Results by original stage

[English](../README.md) · [中文](../README.zh-CN.md) · [Reproduction](../docs/reproduction.md) · [Results](../paper_figures/README.md) · [Data](../docs/data-availability.md)

[12 月 19 日补充](../publication/README.md) · Stage09–15 新增行为和公开数据诊断，Stage16–17 增补独立图表和复现检查。Herbst 的同人配对只覆盖行为，猕猴跨任务对应仍缺材料。

[Statistical report](../README.md) · [Methods](../research/METHODS.md) · [Figure index](../README.en.md#gallery)

| Stage | 原任务 | 本版实际结果与证据 | 范围 |
| --- | --- | --- | --- |
| 00 | 原方案与来源 | [版本与结果身份](../reproducibility/version.json) | 原始方案在受控位置 |
| 01 | 读入与预处理 | [数据来源与单位](../docs/DATA.md) | 导出指标，保留权限边界 |
| 02 | 资格与恢复 | [代表集覆盖](../data/rate-counts.tsv) | 一份跨设备权重单列补充 |
| 03 | 训练 | [4,262 个模型训练质量](../data/training-quality-all-models.tsv) | 另有 60 个 rate 和 12 个 TCN，未扩网格 |
| 04 | 行为与几何 | [192 个模型](../data/paired_behavior.tsv) | 120 个 GRU/LSTM 与主网格重叠 |
| 05 | 训练对照 | [128 对照和 32 主模型](../data/primary-controls-all-models.tsv) | 额外 64 项 rate 对照暂缓 |
| 06 | 简单机制 | [432 条件、1,296 行](../data/all-benchmark-scores.tsv) | 行为对照 |
| 07 | 时间常数 | [240 次配对](../data/rate-tau.tsv) | 236 项原生，4 项补充 |
| 08 | H1 条件留出 | [主网格](../results/main.csv) · [匹配种子](../results/effects.csv) | 两个主架构改善，rate 平均未改善 |
| 09 | 跨系统指标 | [计数](../data/rate-counts.tsv) · [物理时间对照](../data/forecast.tsv) | 60 份 rate 中 1 份补充，公开来源按条件区分 |
| 10 | 映射选择 | 人工模型开发集选择 GP，保留原 575 模型版本 | 后续 4,262 模型开发分析未替换首例 |
| 11 | 生物预测 | [冻结预测分解](../data/H2-decomposition.tsv) | 六指标与早期四指标分别报告 |
| 12 | 打乱关系 | [DMFC 千次误差](../data/shuffle-losses.tsv) | EEG 保留汇总分位数和计数 |
| 13 | 冻结 | [源版本](../reproducibility/version.json) | 复用冻结输出，不重新挑选映射 |
| 14 | H2 评分 | [误差与基线](../results/biological.csv) | 两个探索样本都未胜均值 |
| 15 | H3 与 H4 | [SCT](../data/H3-tempo.tsv) · [小鼠](../data/H4-intervention-main-table.tsv) | 内部阶段与干预可估。直接跨任务和运动特异性未定 |
| 16 | 统计与图源 | [图集](../README.zh-CN.md#gallery) | 本版重绘 12 张 |
| 17 | 结果交付 | [校验与复算](../reproducibility/README.md) | 私有审阅快照 |

## 原问题与判断

**H1** 有条件支持。两种门控网络的主要收益都来自序列性，累计误差降幅还会受条件范围影响。首种子的 TCN 也有收益。rate-RNN 在少数条件的误差增加抵消了其他条件的改善。

**H2** 现有两个案例给出阴性结果。冻结预测没有超过简单基线。仍需具有独立评价角色的记录。

**H3** 连续任务内的跟拍和自主阶段有可测差异。需数据提供方补全动物、会话、同时记录单元、共同试次及刺激时钟关系，才能检验跨任务神经组织。

**H4** 两种小鼠干预都改变了行为和神经进程。要分离计时与运动输出，仍需同步动作测量或非计时对照。
