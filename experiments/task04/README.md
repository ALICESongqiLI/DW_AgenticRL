# Task04 数值演示

在仓库根目录执行 `python experiments/task04/opd_math_demo.py`（Windows 可用 `py`）。仅需 Python 标准库，结果保存在同目录 `math_result.json`。

自拟三个 token 的学生/老师概率，展示逐 token advantage、右移对齐和 importance-sampling surrogate 的偏导；中心有限差分验证梯度。另以规范化二动作分布展示完整 KL 与单点 log 比的区别。

本演示不加载模型、不生成真实回答、不训练 LoRA，不构成 Task05 的真实 GPU 训练记录。教学损失显式采用 completion token 均值，不声称与远端 SDK 归约实现完全一致。

学习笔记：[General OPD 原理与代码解读](../../notes/Task04_General_OPD原理与代码解读.md)。
