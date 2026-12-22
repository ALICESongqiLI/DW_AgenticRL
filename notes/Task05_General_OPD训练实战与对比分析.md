# Task05：General OPD 训练实战与对比分析

## 任务与实验范围

平台要求为「有训练记录，发布至任一社交媒体即可」，页面时间为 2026/12/23 20:00–2026/12/25 20:00。本次提前准备实验材料，平台提交与审核状态以活动页面为准。课程：[General OPD](https://datawhalechina.github.io/agentic-rl-lab/experiments/general-opd/)。

本实验将 Task04 的同轨迹逐 token 监督落实到 HTC 单 GPU：学生采样完整自然语言回答，冻结老师对相同 token 序列打 logprob，以老师与旧学生的概率差构造优势，再更新学生 LoRA。训练阶段不使用数学题标准答案。

## 预先确定的配置和对照

- 学生：Qwen2.5-1.5B-Instruct，使用原始 Instruct 权重，不加载此前 GRPO adapter；老师：Qwen2.5-7B-Instruct，冻结参数。
- 数据：已缓存的官方 GSM8K，train 索引 0–3；测试预先固定为 test 索引 4–7，与此前 GRPO 的四道测试题不同。
- 4 steps，每题 1 条采样，最多 256 completion tokens，seed=42；temperature=1、top_p=1、top_k=0，完整词表采样。
- LoRA q_proj/v_proj，rank=32、alpha=64、dropout=0；AdamW lr=4e-5，betas=(0.9,0.95)，weight decay=0，梯度裁剪阈值1。
- 最终运行使用 FP16 模型权重，log-softmax 和损失计算转 FP32；模型 eval 模式关闭 dropout，学生仍允许 autograd。

课程默认使用不同的 student/teacher、DeepMath 和 PyTRIO；本次是原生 PyTorch 的小规模适配，不是默认设置精确复现。本次提示不包含此前 GRPO 的 few-shot 示例，测试索引和生成预算也不同。没有等预算、同数据、同提示的 GRPO/OPD 效果对照，不能据此宣称某种方法更好。

对照包括：同一学生训练前后固定四题的 greedy 输出、冻结老师在相同四题的输出、固定提示第一回答 token 的精确条件 KL，以及第一步同一采样轨迹的 beta=0 梯度检查。测试答案只用于前后判分，不进入优势或训练 loss。

未完成第二轮的输出中，256-token 上限导致学生和老师各有3/4条回答截断。因此在第三轮开始前，另行加入并明确标注512-token前后测与老师评测，作为生成预算的探索性诊断。它不是独立确认性测试，也没有用于选择训练超参数；原256-token检查保留，不能只挑更好看的数字报告。

## 关键实现

[训练脚本](../experiments/task05/train_opd_htc.py) 的数据流：

1. 验证学生和老师 tokenizer 词表、特殊 token、chat template 一致。
2. 当前学生完整词表采样，保存实际采样 token 与 old logprobs。
3. 老师 teacher-forcing 同一条 `prompt + student completion`，只取回答区间的 logprobs。
4. `advantage = teacher_logprob - old_student_logprob`，detach 后作为固定权重。
5. 当前学生重新前向，计算 `ratio = exp(current_logprob-old_logprob)`。
6. `loss = -mean(ratio*advantage)`，对本条 completion 的所有 token 取均值；反向、裁剪梯度、更新学生 LoRA。
7. 下一题直接从已更新的学生采样，之后进行固定后测、保存与重载检查。

老师的 logprob 是在学生已经生成的前缀下，对下一个 token 的条件偏好，不是逐步数学正确性标签。密集信号不保证能准确定位推理错误；老师也可能顺着错误前缀继续给局部合理的 token 较高概率。

局部 token 优势对应本课 demo 的实现；不宣称它等于完整序列 reverse KL 的无偏全梯度。归约分母由本脚本明确指定，不声称与 PyTRIO 内部实现完全一致。

右移是 `logits[:,len(prompt)-1:,:]` 预测 completion，最后一个 prompt token 对应回答的第一个目标。输入去掉最终 token，目标仅 gather 回答 token，因此没有 prompt 内部预测的直接 loss；prompt 仍作为上下文参与计算。EOS 计入回答，达到上限的样本单独标为 max_tokens。

完整 tokenizer.json 的 SHA-256 相同（见[兼容检查](../experiments/task05/tokenizer_check.json)），分词规则文件一致。两模型 tokenizer 均为151665个条目，但输出头填充尺寸分别为151936和152064。tokenizer相同不意味着输出头尺寸相同；选中 token 的概率各自按本模型完整输出头归一化。额外的 KL 探针将较小学生分布按零概率补到老师支持集，不强行截断老师后重新归一化。

## 如何理解几种比较

beta=0 检查在同一真实轨迹上运行零优势损失的 backward，随后清空梯度，再执行正式 OPD backward。它只检验梯度信号来源，没有另跑一个四步零 beta 对照模型，也没有把测试正确率变化归因于这一消融。

每步记录更新前和更新后同一轨迹的 surrogate loss：这是固定轨迹的局部优化诊断，不等于模型重新生成回答后的正确率。跨 step 的题目和回答不同，不能把这些 loss 或采样 log 比直接画成严格可比的学习曲线。

还需区分前向计算模式：BF16 试跑只保存了独立无梯度前向的 before 概率，无法据此精确复算实际 backward loss；不同计算路径下出现数值差异。最终 FP16 脚本同时保存实际有梯度前向的 `current_logprobs_before` 和独立的 `no_grad_logprobs_before`。分析脚本用前者严格复算实际训练 loss，用后者和更新后无梯度概率比较同口径 surrogate，并另报两种前向口径的差值。实际梯度、参数变化和重载验证单独检查；具体内核差异尚未进一步剖析。

固定测试提示第一回答 token 的全词表 KL 使用完全相同的四个上下文，因此前后可直接比较这些上下文中的条件分布差异；它只覆盖第一个回答位置，不是整条回答或完整测试分布的 KL，也不等于数学成绩。

## 复算与证据

运行方法见 [实验说明](../experiments/task05/README.md)。无需 GPU 的 [分析脚本](../experiments/task05/analyze_run.py) 会从保存的逐 token 数据重新计算优势、更新前后 surrogate，并核对 token 数、步数和汇总。

模型和 adapter 权重留在 HTC，不随公开学习仓库发布。最终完整作业为 **9742169，COMPLETED / 0:0**，运行于 2026-12-22；见[Slurm 终态](../experiments/task05/results/slurm_9742169.txt)。以下只把这次完整 FP16 运行作为主要实验结果。

## 实际环境与完整性检查

实际设备为 NVIDIA H100 PCIe 80GB，Python 3.12.3、CUDA 13.0；Torch 2.14.1、Transformers 5.19.0、PEFT 0.21.2、Accelerate 1.15.0。Slurm GRES 曾显示 a100 标签，实际 GPU 以 nvidia-smi 和 Torch 检测为准。学生有 4,358,144 个可训练参数，保存的 LoRA 参数为F32，老师全程冻结；见[环境补充核验](../experiments/task05/results/environment_supplement.json)。

配置见[config.json](../experiments/task05/results/config.json)，环境见[environment.json](../experiments/task05/results/environment.json)。实际训练脚本 SHA-256 与本仓库文件一致：`bc14f5a9e18c89b43375f27f96ef45ccb32c7ff5b5ce1eeb1c9ac048ef6bfbd9`。

| 检查 | 实际结果 |
| --- | --- |
| 优化器更新 | 4 次，共生成 892 个训练 completion tokens |
| 回答停止 | 2 条 EOS，2 条在 256-token 上限截断；不把四条都称为完整回答 |
| 零 beta 梯度控制 | 同一真实轨迹的梯度范数为 0；未执行控制分支的 optimizer.step |
| 正式梯度 | 四步均非零，第3步裁剪前范数约1.108，触发阈值1的裁剪 |
| LoRA 参数变化 | 相对初始化 L2 差为 0.149468 |
| 老师梯度 | 每步断言均为 None，老师不进入优化器 |
| 适配器保存重载 | 固定一个提示的下一 token 概率最大绝对误差为0；不代表全体输出的逐字证明 |
| GPU 峰值 allocated 显存 | 18.487 GiB，不等于含全部驱动开销的设备总占用 |

使用纯 Python 分析脚本复算所有优势和 loss 已通过。实际 autograd loss 的最大复算误差约 `1.38e-9`；更新后固定轨迹 surrogate 的最大复算误差约 `1.11e-8`。采样 old logprob 与实际 autograd 前向的最大差约0.0261，仍属于有限精度近似，而非严格逐位一致。完整结果见[analysis.json](../experiments/task05/results/analysis.json)。

```bash
python experiments/task05/analyze_run.py experiments/task05/results
```

## 四个 step 的局部优化结果

下表前后 surrogate 都用独立无梯度前向复算，保证口径相同；实际 backward loss 另存于 JSON，不能将不同数值路径的标量强行视作同一个值。

| step | tokens | 固定轨迹 surrogate：更新前 → 更新后 | 裁剪前梯度范数 | 停止原因 |
| --- | --- | --- | --- | --- |
| 0 | 185 | 0.032381 → 0.022040 | 0.436913 | EOS |
| 1 | 195 | 0.024450 → 0.015571 | 0.687105 | EOS |
| 2 | 256 | 0.121686 → 0.107930 | 1.108086 | 截断 |
| 3 | 256 | 0.045924 → 0.041293 | 0.612277 | 截断 |

四步在各自固定轨迹上的局部 surrogate 都下降，支持更新确实改变了这个局部训练目标。题目、前缀和采样轨迹跨 step 不同，不能把这一表当作独立测试效果曲线。

## 结合一条真实回答计算 token 信号

第一题是 Natalia 四月卖48个发夹、五月卖一半，总计多少。学生生成 `48 + 24 = 72`，最终回答 `boxed{72}`。本次第一条轨迹共185个回答 tokens；这一数学正确性人工检查不参与训练 reward。

从[真实 token 示例](../experiments/task05/results/token_examples.json)抽取：

| token 片段 | 旧学生概率 | 老师概率 | A=log老师−log旧学生 | 第一步更新后学生概率 |
| --- | --- | --- | --- | --- |
| 两个空格（原始片段 ĠĠ） | 0.067546 | 0.180081 | +0.980597 | 0.140333 |
| 带前导空格的 Since | 0.300113 | 0.044395 | −1.911043 | 0.194809 |
| boxed 答案中的数字2 | 约1 | 约1 | 约4.77e-7 | 约1 |

这些是不同前缀下各自选中 token 的条件概率，不能跨行相加成一个分布；接近1的显示值受浮点计算精度影响。

例如空格 token 的优势为 `log(0.180081/0.067546) ≈ +0.980597`。实际 loss 中该位置对 current logprob 的偏导约为 `−0.005301`；Since 的偏导约为 `+0.010272`。这两个位置在本次更新后分别表现为概率上升和下降，但共享参数下并不保证每个 token 都按局部压力方向变化。

答案数字本来就很确定，优势接近零，明显信号却落在空格和措辞上。**逐 token 的密集监督不等于逐步数学正确性监督。** 这和此前 GRPO 中整条回答共用一个 outcome advantage 有本质差别。

## 固定测试：预算、内容与训练效果分开解释

| 最大新 tokens | 学生训练前 | 学生训练后 | 冻结老师 | 截断数：前 / 后 / 老师 |
| --- | --- | --- | --- | --- |
| 256，原检查 | 0/4 | 0/4 | 0/4 | 4 / 4 / 4 |
| 512，探索性诊断 | 2/4 | 1/4 | 3/4 | 1 / 1 / 0 |

`correct` 是评测字段，不是训练时使用的数学 reward。256-token 检查的12条回答全被截断且未得到 boxed 最终答案，不能将它们都当成已经确认的数学推理错误。

512-token 诊断的逐题结果如下，原始评分不作修改；完整人工说明见[manual_review.json](../experiments/task05/results/manual_review.json)。

| test 索引 | 标准数值 | 学生前 → 后 | 老师 | 内容检查 |
| --- | --- | --- | --- | --- |
| 4，鸡饲料 | 20 | 20 → 80 | 20 | 后测把每日总量60杯重复算成120杯，是实际推理错误，不只是格式问题 |
| 5，玻璃杯价格 | 64 | 截断 → 截断 | 64 | 学生把隔只折扣误当成价格逐次乘0.6的等比数列；错误前提与截断同时存在 |
| 6，羊的数量 | 260 | 260 → 260 | 260 | 三者完成且最终数值正确 |
| 7，下载重启 | 160 | 120 → 120 | 120 | 重启后要从头下载；正确为40+20+100=160，老师也误用剩余大小计算 |

这四道 test 题没有参与训练，不能据此说学生“复制了老师在下载题上的错误”。老师评测只是检查监督来源的局限，不是把老师当作真值。

固定测试提示第一回答位置的精确全词表 KL 均值从 **1.158792 增至1.184467**，四个前缀均未下降。该指标只覆盖第一回答位置，可能主要反映起手措辞分布，不等于完整序列 KL 或数学成绩。

本轮观察是：局部训练 surrogate 下降，但这组固定提示的 KL 没有改善，512-token 小检查还少答对了一题。**没有得到能力提升的证据。** 四步、单种子和四题不足以建立普遍退化或方法优劣结论；本次的验证目标是训练链路，而不是优化出可报告的 GSM8K 基准成绩。

## 排错、时间和复现边界

| 作业 | 终态 / 用时 | 发生了什么 |
| --- | --- | --- |
| 9741528 | FAILED 1:0 / 11分13秒 | tokenizer 返回 Encoding，前测前退出，0次更新；改为显式整数 token 列表并提前检查 |
| 9741637 | FAILED 1:0 / 16分40秒 | 完成1次更新后日志 seconds 重名退出；修复字段并加每步 adapter 保存，未作为完整结果 |
| 9741944 | FAILED 1:0 / 14分40秒 | BF16 概率一致性差0.1627超过0.15阈值，训练前退出；改用此前验证过的 FP16 |
| 9742169 | COMPLETED 0:0 / 16分27秒 | 完成4次更新、前后测、保存重载与严格数值复算 |

见[全部尝试记录](../experiments/task05/attempts.json)。四次作业分配的墙钟合计59分钟，排队另计；失败试跑也消耗了资源。没有把前面未完成的运行算作成功实验。

最终作业总墙钟987秒；脚本在依赖导入后开始的计时为330.78秒；四个 step 指标中的时间合计33.64秒。它们覆盖范围不同，不能混写成“训练只耗时33秒”。模型预热、依赖初始化、评测和保存重载都是实际开销。顺序读取让随后模型加载阶段变短，但预热本身耗时，不能将约十几秒的模型就绪日志当成整个冷启动时间。

每步保存的是 adapter 权重，不包含 optimizer/RNG 的完整续训状态。公开脚本、配置、逐 token 记录、评测和分析均可复查；尚未验证在另一台机器重新训练。测试 split 没有用于本次梯度更新，也不能保证这些公开题从未出现在基座预训练材料中。

本阶段已完成真实 HTC OPD 最小训练与结果分析，学习笔记、训练代码与结果作为 Task05 公开学习材料整理于本仓库，提交与审核状态以活动页面为准。后续若研究效果，应重新预设更充分的生成预算、独立评测规模、多种子和同条件基线。
