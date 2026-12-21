# 论文图件复现

[English](README.md) · [首页](../README.zh-CN.md) · [复现](../docs/reproduction.md) · [源表索引](source/index.csv)

绘制现行论文图 1b–h、图 2–5、补图 S1–S4 的 59 个定量面板及补充表 1–13，输出 PDF、SVG 与 450 dpi PNG。源表由公开仓库中已发布的数据重新生成，共 32 份聚合表和两份索引。无需模型检查点或原始神经记录。

## 快速上手

从仓库根目录使用 Python 3.12。

```bash
python -m pip install -r visualization/requirements.txt
python visualization/build.py
```

结果位于 `visualization/build-statistics/`。如需根据仓库中的统计数据重新生成源表，运行 `python visualization/build.py --repo .`。如拥有已获授权的图 1a 插图，可使用 `--panel-a` 指定本地 PNG；图 1a 未随仓库分发。

| 内容 | 入口 |
| --- | --- |
| 绘图代码 | [redraw.py](redraw.py) |
| 聚合计算 | [make_sources.py](make_sources.py) |
| 补充表 | [export_tables.py](export_tables.py) |
| 源表 | [source/](source/) · [索引](source/index.csv) |
| 验收 | [verify.py](verify.py) |

原始 v3 校验清单用于追溯数据版本。当前公开入口验证文件、统计数值和图件结构。固定 v0.1.0 的统计审阅图集仍可通过原复现入口生成。
