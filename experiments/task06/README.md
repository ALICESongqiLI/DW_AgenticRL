# Task06：Search-R1 合成轨迹字段演示

在仓库根目录运行：

```bash
python experiments/task06/search_r1_trace_demo.py
```

Windows 可用 `py`，仅依赖 Python 3.9+ 标准库。结果写入 [demo_result.json](demo_result.json)。

演示调用课程原版 `score_answer`，并执行原版 `build_datum` 函数体，将 NumPy/PyTRIO 数据容器替换成轻量 list 容器，检查组内优势、多轮前缀扩展、observation 零优势和统一右移。输入文本、token IDs、工具结果和 old logprobs 都是自拟示例，不包含真实搜索、模型采样、梯度或参数更新。

[provenance.json](provenance.json) 记录固定上游版本、源文件哈希和函数 AST 一致性。课程代码源自 Datawhale agentic-rl-lab，许可证为 Apache-2.0，保留 [COURSE_LICENSE](COURSE_LICENSE)。文件新增来源说明及延迟求值类型注解，函数体不变。

脚本额外检查多余 Answer 标签被拒绝、非法第二轮前缀被拒绝，以及整组同分时虽然优势为零，实际生成 token 身份仍不能据此消失。两种 loss 均值只是明确分母的教学算术，未验证 PyTRIO dtype、归约、异步执行或优化器行为。

笔记：[Task06 学习复盘与 Search-R1 拓展](../../notes/Task06_学习复盘与Search-R1拓展.md)。
