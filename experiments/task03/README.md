# Task03：训练日志分析

本目录从此前已完成的真实 GSM8K GPU 运行生成分析，不重新训练。详见 [Task03 笔记](../../notes/Task03_GRPO训练实战与实验分析.md)。

在仓库根目录运行：

```powershell
python experiments/task03/analyze_run.py
```

仅依赖 Python 标准库，输出 summary.json、questions.csv、answers.csv、steps.csv 到 analysis/。CSV 使用 UTF-8 BOM，便于 Windows 表格工具读取。原始运行记录位于 ../gsm8k/results，分析不改动原始奖励或训练参数。
