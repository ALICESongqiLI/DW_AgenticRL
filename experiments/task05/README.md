# Task05：HTC 原生 OPD 最小实验

已完成 HTC 作业 **9742169：COMPLETED / 0:0**。4次学生 LoRA 更新、892个训练 token，重载概率误差0。256-token检查前后均0/4且全部截断；512-token诊断从2/4变为1/4，老师3/4，没有显示能力提升。见[汇总](results/summary.json)、[复算分析](results/analysis.json)和[学习笔记](../../notes/Task05_General_OPD训练实战与对比分析.md)。失败试跑见[attempts.json](attempts.json)，没有混入完整实验结果。

学生 Qwen2.5-1.5B-Instruct + 冻结老师 Qwen2.5-7B-Instruct，单 CUDA GPU。复用官方 GSM8K 缓存，只用 train question 构造采样提示；固定 test 索引 4–7 用于前后检查。训练答案不进入 loss。

与课程不同：HTC/PyTorch 替代 PyTRIO，GSM8K 替代 DeepMath，模型和预算均不同。采用课程逐 token 的 `teacher_logprob-old_student_logprob` 优势与 importance-sampling surrogate；归约明确为本条 completion token 均值，不声称与远端 SDK 完全相同。

在已分配的 GPU 环境运行：

```bash
python train_opd_htc.py --student /path/to/student/snapshot \
  --teacher /path/to/teacher/snapshot --data /path/to/gsm8k/data \
  --output my_run --steps 4 --max-tokens 256
```

`--data` 包含官方 `train.jsonl` 与 `test.jsonl`，可用本仓库 `experiments/gsm8k/download_data.py` 下载。复用已运行过的 Torch、Transformers、PEFT、Accelerate 环境；真实版本以运行结果的 environment.json 为准。若已有依赖目录需要补充，可显式传 `--deps`。不需要 PyTRIO 账号，不会下载新模型。

检查包括 tokenizer 词表/特殊 token/chat template、rollout 与重新前向概率、零 beta 梯度控制、非零训练梯度、LoRA 变化、老师没有梯度、保存重载概率一致性。额外记录固定测试提示第一回答 token 的精确全词表条件 KL；它不是完整序列 KL，也不是数学准确率。

无 GPU 复算保存记录：

```bash
python experiments/task05/analyze_run.py experiments/task05/results
```

对比范围：同一学生训练前后、冻结老师在相同四题的输出、第一步同轨迹 beta=0 梯度检查。没有等预算 GRPO/OPD 效果对照；四道题和单次种子不能建立泛化或方法优劣结论。模型权重和 adapter 不发布。

作业脚本先顺序读取 safetensors 预热文件缓存，针对共享存储的 mmap 等待；不新增模型或改权重。程序每步保存 adapter 权重（不含 optimizer/RNG 的完整续训状态），最终另做重载检查。另保留256-token检查和512-token探索性截断诊断，后者是在未完成试跑发现截断后加入，不能当作独立基准评测。

最终运行的基础模型权重使用 FP16，保存的 LoRA 参数为F32；log-softmax和loss转FP32计算。该精度选择用于解决BF16试跑的概率一致性检查问题，不是根据评测分数选择的训练超参数。
