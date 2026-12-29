# 逐图输入

[首页](../README.zh-CN.md)

## 图 1

留出任务上的预测

| 面板 | 分析与筛选 | 源数据 | 绘图入口 |
| --- | --- | --- | --- |
| 1a | 示意图需另行授权 | 未分发 | — |
| 1b | 试次时长 · N, D_seconds | [F1_groups.csv](../data/panels/F1_groups.csv) | [f1()](../src/temporal_ai_birds/visualization/redraw.py#L248) |
| 1c | 四组预测量的平均绝对误差 · D, D_A, D_N, D_NA | [F1_groups.csv](../data/panels/F1_groups.csv) | [f1()](../src/temporal_ai_birds/visualization/redraw.py#L248) |
| 1d | 误差低于时长基线的任务组占比 · D_A, D_N, D_NA vs D | [F1_groups.csv](../data/panels/F1_groups.csv) | [f1()](../src/temporal_ai_birds/visualization/redraw.py#L248) |
| 1e | GRU 留出组误差 · gru · D, D_NA | [F1_groups.csv](../data/panels/F1_groups.csv) | [f1()](../src/temporal_ai_birds/visualization/redraw.py#L248) |
| 1f | LSTM 留出组误差 · lstm · D, D_NA | [F1_groups.csv](../data/panels/F1_groups.csv) | [f1()](../src/temporal_ai_birds/visualization/redraw.py#L248) |
| 1g | 各留出折的误差降幅 · outer_fold | [F1_groups.csv](../data/panels/F1_groups.csv) | [f1()](../src/temporal_ai_birds/visualization/redraw.py#L248) |
| 1h | 原始与打乱后的任务分配 · scope = all | [F1_shuffle.csv](../data/panels/F1_shuffle.csv) | [f1()](../src/temporal_ai_birds/visualization/redraw.py#L248) |

图 1h 绘图使用归档汇总。运行 `python -B run.py statistics` 可从[模型特征](../data/aggregates/model-inputs.tsv)[重算 1,000 次打乱](../src/temporal_ai_birds/analysis/task_shuffles.py)。运行目录内的 `outputs/shuffles/shuffle_errors.csv` 按打乱序号、架构和范围记录 MAE。重算后将 `outputs/shuffles/F1_shuffle.csv` 与归档汇总逐键比较，绝对容差为 1e-10。

## 图 2

六种活动特征的预测误差

| 面板 | 分析与筛选 | 源数据 | 绘图入口 |
| --- | --- | --- | --- |
| 2a | 各特征的预测增益 · metric = feature | [F2_features.csv](../data/panels/F2_features.csv) | [f2()](../src/temporal_ai_birds/visualization/redraw.py#L310) |
| 2b | 逐一去掉特征后的预测增益 · metric ≠ feature | [F2_features.csv](../data/panels/F2_features.csv) | [f2()](../src/temporal_ai_birds/visualization/redraw.py#L310) |
| 2c | GRU 的平均序列性 · gru · S · N × cue | [F1_groups.csv](../data/panels/F1_groups.csv) | [f2()](../src/temporal_ai_birds/visualization/redraw.py#L310) |
| 2d | LSTM 的平均序列性 · lstm · S · N × cue | [F1_groups.csv](../data/panels/F1_groups.csv) | [f2()](../src/temporal_ai_birds/visualization/redraw.py#L310) |
| 2e | GRU 序列性误差降幅 · gru · sequentiality · N × cue | [F1_groups.csv](../data/panels/F1_groups.csv) · [F2_features.csv](../data/panels/F2_features.csv) | [f2()](../src/temporal_ai_birds/visualization/redraw.py#L310) |
| 2f | LSTM 序列性误差降幅 · lstm · sequentiality · N × cue | [F1_groups.csv](../data/panels/F1_groups.csv) · [F2_features.csv](../data/panels/F2_features.csv) | [f2()](../src/temporal_ai_birds/visualization/redraw.py#L310) |
| 2g | 各留出折的序列性误差差值 · sequentiality · outer_fold | [F2_features.csv](../data/panels/F2_features.csv) | [f2()](../src/temporal_ai_birds/visualization/redraw.py#L310) |
| 2h | 各留出折的边界收敛误差差值 · boundary_convergence · outer_fold | [F2_features.csv](../data/panels/F2_features.csv) | [f2()](../src/temporal_ai_birds/visualization/redraw.py#L310) |

## 图 3

架构与任务效应

| 面板 | 分析与筛选 | 源数据 | 绘图入口 |
| --- | --- | --- | --- |
| 3a | 首个种子下的四种架构 · four · P0, P1_adjusted | [F3_effects.csv](../data/panels/F3_effects.csv) | [f3()](../src/temporal_ai_birds/visualization/redraw.py#L390) |
| 3b | 五个种子下的三种循环架构 · three · P0, P1_adjusted | [F3_effects.csv](../data/panels/F3_effects.csv) | [f3()](../src/temporal_ai_birds/visualization/redraw.py#L390) |
| 3c | 首个种子下的检测与计时表现 · four | [F3_behaviour.csv](../data/panels/F3_behaviour.csv) | [f3()](../src/temporal_ai_birds/visualization/redraw.py#L390) |
| 3d | 不同架构的行为重叠情况 · four, three | [F3_support.csv](../data/panels/F3_support.csv) | [f3()](../src/temporal_ai_birds/visualization/redraw.py#L390) |
| 3e | 各任务的误差降幅 · three · P0 | [F3_cells.csv](../data/panels/F3_cells.csv) | [f3()](../src/temporal_ai_birds/visualization/redraw.py#L390) |
| 3f | 不同任务和提示条件下的放电率循环网络 · three · P0 · rate_rnn | [F3_cells.csv](../data/panels/F3_cells.csv) | [f3()](../src/temporal_ai_birds/visualization/redraw.py#L390) |
| 3g | 改变时间常数后的检测率变化 · event_fraction | [F4_cells.csv](../data/panels/F4_cells.csv) · [F4_summary.csv](../data/panels/F4_summary.csv) | [f4()](../src/temporal_ai_birds/visualization/redraw.py#L477) |
| 3h | 不同任务和时间常数下的序列性变化 · change_sequentiality | [F4_cells.csv](../data/panels/F4_cells.csv) | [f4()](../src/temporal_ai_birds/visualization/redraw.py#L477) |

图 3h 和 S2d 从 F4_cells.csv 读取各任务在不同时间常数下的变化量。要从单个模型追溯到任务均值，可查看[各模型的配对变化](../data/aggregates/rate-tau.tsv)、[汇总步骤](../src/temporal_ai_birds/visualization/make_sources.py#L111)和 [120 毫秒核验](../src/check_sensitivity.py#L16)。

## 图 4

时距复现与脑磁反应

| 面板 | 分析与筛选 | 源数据 | 绘图入口 |
| --- | --- | --- | --- |
| 4a | 23 人的时距复现用时 · one, three | [F5_times.csv](../data/panels/F5_times.csv) | [f5()](../src/temporal_ai_birds/visualization/redraw.py#L526) |
| 4b | 20 人脑磁图有效试次的时距复现用时 · meg_one, meg_three | [F5_times.csv](../data/panels/F5_times.csv) | [f5()](../src/temporal_ai_birds/visualization/redraw.py#L526) |
| 4c | 全部 23 人的额外用时 · relative3_minus1_s | [F5_behaviour.csv](../data/panels/F5_behaviour.csv) | [f5()](../src/temporal_ai_birds/visualization/redraw.py#L526) |
| 4d | 脑磁图样本的额外用时 · window_endpoint_distance · paired · dt | [F5_MEG.csv](../data/panels/F5_MEG.csv) | [f5()](../src/temporal_ai_birds/visualization/redraw.py#L526) |
| 4e | 脑磁图终点距离 · window_endpoint_distance · paired, duration_HC3 | [F5_MEG.csv](../data/panels/F5_MEG.csv) | [f5()](../src/temporal_ai_birds/visualization/redraw.py#L526) |
| 4f | 脑磁图终点距离增大的人数 · positive | [F5_times.csv](../data/panels/F5_times.csv) | [f5()](../src/temporal_ai_birds/visualization/redraw.py#L526) |

## 图 5

神经活动预测与校准

| 面板 | 分析与筛选 | 源数据 | 绘图入口 |
| --- | --- | --- | --- |
| 5a | 猕猴额叶皮层的六特征总体误差 · DMFC · all6 | [F6_GP.csv](../data/panels/F6_GP.csv) | [f6()](../src/temporal_ai_birds/visualization/redraw.py#L570) |
| 5b | 时距产生任务脑电的六特征总体误差 · EEG15 · all6 | [F6_GP.csv](../data/panels/F6_GP.csv) | [f6()](../src/temporal_ai_birds/visualization/redraw.py#L570) |
| 5c | 猕猴各特征的误差差值 · DMFC · vs_mean | [F6_GP.csv](../data/panels/F6_GP.csv) | [f6()](../src/temporal_ai_birds/visualization/redraw.py#L570) |
| 5d | 脑电各特征的误差差值 · EEG15 · vs_mean | [F6_GP.csv](../data/panels/F6_GP.csv) | [f6()](../src/temporal_ai_birds/visualization/redraw.py#L570) |
| 5e | 校准前的人类脑电与脑磁图 · pooled · frozen | [F6_calibration.csv](../data/panels/F6_calibration.csv) | [f6()](../src/temporal_ai_birds/visualization/redraw.py#L570) |
| 5f | 跨参与者校准 · pooled · mode ≠ frozen | [F6_calibration.csv](../data/panels/F6_calibration.csv) | [f6()](../src/temporal_ai_birds/visualization/redraw.py#L570) |

图 5b 和 5d 使用时距产生任务的 EEG15。原研究招募了 49 名对照，公开数据集提供其中 45 人的记录。排除坏导联超过 10% 的 7 人、插值失败的 2 人及剔除伪迹后没有可用试次的 5 人，剩 31 人。任一头皮导联峰峰值超过 150 μV 的试次均被剔除。另有 8 人只有一种目标时长，8 人无法在拟合和评估两组中为 3 秒和 7 秒各分配至少两个独立试次。最终纳入 15 人的 463 个试次。详见[筛选方法](methods.md#interval-production-eeg)。图 5e 和 5f 使用另外的提示任务脑电和计时任务脑磁图数据。

## 图 S1

训练与检出对照

| 面板 | 分析与筛选 | 源数据 | 绘图入口 |
| --- | --- | --- | --- |
| S1a | GRU 训练与输入对照 · gru · family | [S1_controls.csv](../data/panels/S1_controls.csv) | [s1()](../src/temporal_ai_birds/visualization/redraw.py#L616) |
| S1b | LSTM 训练与输入对照 · lstm · family | [S1_controls.csv](../data/panels/S1_controls.csv) | [s1()](../src/temporal_ai_birds/visualization/redraw.py#L616) |
| S1c | 各任务组未检出响应的试次占比分布 · empty_fraction | [F1_groups.csv](../data/panels/F1_groups.csv) | [s1()](../src/temporal_ai_birds/visualization/redraw.py#L616) |
| S1d | 按检出情况比较误差降幅 · subset | [F1_groups.csv](../data/panels/F1_groups.csv) | [s1()](../src/temporal_ai_birds/visualization/redraw.py#L616) |
| S1e | 不同目标数下的预测增益 · N | [F1_groups.csv](../data/panels/F1_groups.csv) | [s1()](../src/temporal_ai_birds/visualization/redraw.py#L616) |
| S1f | 去掉基线误差最大任务组的影响 · D, D_NA | [F1_groups.csv](../data/panels/F1_groups.csv) | [s1()](../src/temporal_ai_birds/visualization/redraw.py#L616) |

## 图 S2

试次时序与干预

| 面板 | 分析与筛选 | 源数据 | 绘图入口 |
| --- | --- | --- | --- |
| S2a | 完整试次占比变化 · trial_coverage | [F4_cells.csv](../data/panels/F4_cells.csv) · [F4_summary.csv](../data/panels/F4_summary.csv) | [f4()](../src/temporal_ai_birds/visualization/redraw.py#L477) |
| S2b | 有符号计时误差变化 · mean_signed_s | [F4_cells.csv](../data/panels/F4_cells.csv) · [F4_summary.csv](../data/panels/F4_summary.csv) | [f4()](../src/temporal_ai_birds/visualization/redraw.py#L477) |
| S2c | 绝对计时误差变化 · mean_abs_s | [F4_cells.csv](../data/panels/F4_cells.csv) · [F4_summary.csv](../data/panels/F4_summary.csv) | [f4()](../src/temporal_ai_birds/visualization/redraw.py#L477) |
| S2d | 不同任务和时间常数下的旋转性变化 · change_rotationality | [F4_cells.csv](../data/panels/F4_cells.csv) | [f4()](../src/temporal_ai_birds/visualization/redraw.py#L477) |
| S2e | 小鼠首次舔舐潜伏期 · behavior_delay_seconds | [F4_mouse.csv](../data/panels/F4_mouse.csv) | [f4()](../src/temporal_ai_birds/visualization/redraw.py#L477) |
| S2f | 小鼠神经活动进程 · neural_progress_seconds | [F4_mouse.csv](../data/panels/F4_mouse.csv) | [f4()](../src/temporal_ai_birds/visualization/redraw.py#L477) |

各模型的输入和敏感性分析见[图 3h](#图-3)。

## 图 S3

行为与脑磁对比

| 面板 | 分析与筛选 | 源数据 | 绘图入口 |
| --- | --- | --- | --- |
| S3a | 额外用时占目标时长的比例 · relative3_minus1 | [F5_behaviour.csv](../data/panels/F5_behaviour.csv) | [s2()](../src/temporal_ai_birds/visualization/redraw.py#L675) |
| S3b | 脑磁图样本中复现用时增加的人数 · extra_time_n | [F5_times.csv](../data/panels/F5_times.csv) | [s2()](../src/temporal_ai_birds/visualization/redraw.py#L675) |
| S3c | 终点距离 · window_endpoint_distance | [F5_MEG.csv](../data/panels/F5_MEG.csv) | [s2()](../src/temporal_ai_birds/visualization/redraw.py#L675) |
| S3d | 旋转性 · rotationality | [F5_MEG.csv](../data/panels/F5_MEG.csv) | [s2()](../src/temporal_ai_birds/visualization/redraw.py#L675) |
| S3e | 参与比 · participation_ratio | [F5_MEG.csv](../data/panels/F5_MEG.csv) | [s2()](../src/temporal_ai_birds/visualization/redraw.py#L675) |
| S3f | 序列性 · sequentiality | [F5_MEG.csv](../data/panels/F5_MEG.csv) | [s2()](../src/temporal_ai_birds/visualization/redraw.py#L675) |

## 图 S4

不同动物系统的时间特征

| 面板 | 分析与筛选 | 源数据 | 绘图入口 |
| --- | --- | --- | --- |
| S4a | 猕猴敲击间隔 · mean_interval_ms · ms ≠ overall | [S3_rates.csv](../data/panels/S3_rates.csv) | [s3()](../src/temporal_ai_birds/visualization/redraw.py#L706) |
| S4b | 猕猴放电率 · Hz · ms ≠ overall | [S3_rates.csv](../data/panels/S3_rates.csv) | [s3()](../src/temporal_ai_birds/visualization/redraw.py#L706) |
| S4c | 留出神经活动与训练模板的相关 · r, reverse, shift | [S3_song.csv](../data/panels/S3_song.csv) | [s3()](../src/temporal_ai_birds/visualization/redraw.py#L706) |
| S4d | 舔舐延迟且神经活动滞后的小鼠 · animals, both_directions | [S3_cohorts.csv](../data/panels/S3_cohorts.csv) | [s3()](../src/temporal_ai_birds/visualization/redraw.py#L706) |
| S4e | 排除提前舔舐试次前的神经活动进程 · neural_progress_seconds, neural_ci_low, neural_ci_high | [F4_mouse.csv](../data/panels/F4_mouse.csv) | [s3()](../src/temporal_ai_birds/visualization/redraw.py#L706) |
| S4f | 排除提前舔舐试次后的神经活动进程 · seconds, lo, hi | [F4_mouse.csv](../data/panels/F4_mouse.csv) | [s3()](../src/temporal_ai_birds/visualization/redraw.py#L706) |

**S4c**  三组 HVC 和一组 RA 分别按通道做时间去均值，再跨时间点和通道计算留出神经活动与训练模板的相关。原始对齐、时间反转、循环平移依次对应 `r`、`reverse`、`shift`。位置误差另见 `phase_mae` 列。
