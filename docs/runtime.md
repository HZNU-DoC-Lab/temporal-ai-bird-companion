# Running the published workflows · 运行原始流程

[English](../README.md) · [中文](../README.zh-CN.md) · [Commands](../configs/commands.json) · [Path map](../configs/paths.csv)

Use the root commands in the README for routine work. To follow a command from the original study guide, start in the checkout with the environment described there. Choose a fresh output directory.

常规复现请使用首页的统一命令。执行原研究说明中的命令时，请先配置对应环境，从仓库根目录运行以下两行，输出目录必须尚不存在。

~~~bash
python run.py prepare --out outputs/native
cd outputs/native
~~~

Run the original commands here. The path map pairs each original filename (native) with its location in this release (path). Keep external inputs outside the checkout. Each invocation creates a separate working copy to preserve the paths assumed by the original programs. Links in the online guides point to the published files.

在此目录执行原始命令。路径表的 native 列是原始文件名，path 列是发布目录。外部输入保存在仓库之外。每次调用使用独立目录，还原原程序依赖的路径。在线指南的链接指向发布文件。
