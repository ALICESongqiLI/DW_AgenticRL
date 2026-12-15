# Task02 数学演示

[学习笔记](../../notes/Task02_GRPO原理与代码解读.md)配套的标准库脚本，在 Windows/macOS/Linux 的普通 Python 下运行，不需要 GPU、torch、模型或 API Key。

```powershell
python experiments/task02/grpo_math_demo.py
```

从仓库根目录执行。输出写入本目录的 `math_demo_result.json`。它展示固定合成二动作样本上的组内优势、零 loss 的非零导数及 IS/PPO/CISPO 梯度系数；不是新的模型训练或效果比较。
