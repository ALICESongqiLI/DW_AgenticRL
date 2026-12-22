# Task04：General OPD 原理与代码解读

## 1. 本阶段任务与完成范围

活动页面的 Task04 为「General OPD 原理与代码解读」，页面显示开始 2026/12/21 20:00、截止 2026/12/23 20:00，评审要求是有学习笔记并发布至任一社交媒体。Task05 才要求训练记录。本阶段完成教程阅读、同步/异步代码静态解读，以及无需 GPU 的自拟数值演示；尚未运行真实 OPD 模型训练。本文与配套数学演示作为 Task04 学习材料，平台审核状态以活动页面为准。

课程：[General OPD 教程](https://datawhalechina.github.io/agentic-rl-lab/experiments/general-opd/)。代码定位固定在已保存的上游提交 `6065110c457832bf37b2a205c89cabba9bffb7b7`，避免 main 更新后行号失效。代码默认模型名称是该版本配置记录，不代表本地已部署或已验证可用。

## 2. 从 GRPO 过渡到 OPD

给定题目，学生模型生成解题文本；冻结的老师读取学生的同一串 token，并计算在每一步前缀下，这个 token 的条件概率。更新的输出是学生的 LoRA 参数。老师在这条训练链路里不另写一份标准答案。

| 对比项 | 此前 HTC GRPO | 本课 General OPD |
| --- | --- | --- |
| 轨迹来源 | 学生采样 | 学生采样 |
| 监督来源 | boxed 最终数字与标准答案匹配 | 老师对相同 token 的 logprob |
| advantage | 回答 reward 减同题组均值 | 每个 token 的老师/学生 logprob 差 |
| 信号粒度 | 一条回答共用一个标量 | 同一回答各 token 可不同 |
| group size=1 | 组内中心化优势为零 | 仍可能有非零 token 优势 |
| 标准答案 | 本次规则判分需要 | 此脚本只取 question，不读答案 |

离线蒸馏可以先收集老师答案再训练学生；OPD 则让老师评价学生实际访问的前缀，意在缓解训练数据前缀与学生推理前缀的分布偏移。这是方法动机，效果仍需独立评测。SFT 也可以训练人工数据，不应将所有 SFT 等同于老师生成数据。

这里的 on-policy 指采样轨迹来自当前学生。默认每步刷新 sampler；长时间不刷新会使数据来自旧策略。采样温度或截断词表也会改变行为分布，因此严格的概率比解释还需要核对采样设置与 SDK logprob 语义。

## 3. 三种概率角色不能混淆

- `old_logprob`：学生生成轨迹时存下的概率，更新时固定。
- `teacher_logprob`：冻结老师在同一前缀下给同一 token 的概率，固定监督。
- `current_logprob`：训练前向计算的当前学生概率，梯度通过它传播。

课程代码定义：

```python
reverse_kl_sample = student_logprob - teacher_logprob
advantage = -beta * reverse_kl_sample
ratio = exp(current_logprob - old_logprob)
```

`beta=kl_penalty_coef`。老师概率比旧学生高，优势为正；老师概率更低，优势为负。正优势局部鼓励提高该 token 概率，负优势局部鼓励降低。模型参数在位置和词表之间共享，不能保证更新后每个 token 概率都严格按这个方向变化。

完整分布上的 reverse KL 为 `E_student[log student - log teacher]`，非负。一个采样 token 的 log 概率差可以为负；有限样本的均值也可能为负。脚本记录的是采样 token 差值的均值，不是精确计算整个词表或完整序列分布的 KL。

序列 KL 会把各位置 log 比相加后对轨迹取期望。课程 demo 使用逐 token 的局部 advantage；此笔记按这份实现解读，不把它直接称为完整序列 KL 的无偏全梯度算法，也不等同于 GKD/MiniLLM 的所有实现细节。

## 4. 按同步代码执行顺序阅读

主文件：[01-demo-sync.py（固定版本）](https://github.com/datawhalechina/agentic-rl-lab/blob/6065110c457832bf37b2a205c89cabba9bffb7b7/experiments/general-opd/01-demo-sync.py)。

| 顺序与位置 | 输入 → 操作 → 输出 |
| --- | --- |
| `load_deepmath`，main 261–263 | 读取 DeepMath parquet，固定 seed 打乱，取 question；不做数学判分 |
| main 268–280 | 创建学生 LoRA training client 和冻结老师 sampling client；取得学生 tokenizer |
| main 304–308 | 从当前学生权重创建 sampler；默认每步刷新 |
| `build_prompt` 169–179 | question → chat template → prompt IDs |
| main 326–340 | 学生采样 → completion IDs 和 old logprobs |
| `completion_teacher_logprobs` 182–200 | prompt+学生 completion → 老师逐 token logprobs → 截取 completion |
| main 343–348 | 学生与老师差值 → 逐 token advantage → Datum |
| `build_opd_datum` 203–236 | 构造右移 input、target 和零占位优势 |
| main 355–359 | `forward_backward` 算梯度，`optim_step` 更新学生参数 |
| main 364–390 | 记录指标并保存 sampler 权重 |

老师评分返回值在本课接口里与原输入 token 索引对应，所以切片是 `[len(prompt_ids):]`。若自己用本地 Transformers 的 logits，需按 next-token 预测右移再 gather，不能不看接口语义照搬切片。

老师和学生直接共用 token IDs，因此需要兼容的词表、ID 含义与特殊 token 约定。代码只检查长度/None，不能替代 tokenizer 兼容性验证。老师模型更大也不自动证明 tokenizer 兼容或任务更强。

## 5. 右移和 token mask 的具体例子

自拟 prompt IDs=`[101,102,103]`，completion IDs=`[201,202,203]`。这些只是示意 ID，没有对应真实文本。

```text
input:       101  102  103  201  202
target:        0    0  201  202  203
advantage:     0    0   A1   A2   A3
```

最后一个 prompt token 的位置预测第一个 completion token，所以前置占位数是 `len(prompt)-1`。最后一个 completion token 只出现在 target，不需要再作为输入预测下一个 token。

此处通过 prompt 部分 advantage=0 消除这些预测位置的直接策略损失，target 的 0 是合法索引占位，不是把 token ID 0 定义成通用 ignore index。prompt 仍作为上下文参与 completion 的计算，反向传播也会经过其上下文计算路径；「prompt 不训练」不能理解为把 prompt 从模型输入删掉。

## 6. 无 GPU 数值演示：优势、loss 和梯度

运行仓库根目录下的：

```bash
python experiments/task04/opd_math_demo.py
```

Windows 也可用 `py experiments/task04/opd_math_demo.py`。只使用 Python 标准库，不访问网络、不加载模型、不调用训练服务。输出保存到 [math_result.json](../experiments/task04/math_result.json)。输入概率均为自拟值，不能当作此前 GSM8K 真实回答的老师评分。

| 采样 token | 旧学生概率 | 老师概率 | A=log(老师/旧学生)，beta=1 |
| --- | --- | --- | --- |
| 201 | 0.2 | 0.4 | +0.693147 |
| 202 | 0.6 | 0.3 | -0.693147 |
| 203 | 0.5 | 0.5 | 0 |

这是三个不同前缀下被选中 token 的概率，不要求跨位置相加等于 1。

为了演示梯度，明确选用 completion token 均值的教学 surrogate：

`L = -mean(exp(current_logprob-old_logprob) * stop_gradient(A))`。

当 current=old，ratio 全为 1；本例优势和为零，所以 loss=0，但对三个 current logprob 的偏导为 `[-0.231049,+0.231049,0]`，并非全零。梯度下降在局部鼓励第一个概率上升、第二个下降。脚本用中心有限差分核对这一偏导。实际模型还要通过 log-softmax 与网络反向传播，Adam 才修改 LoRA 参数；这份演示没有执行模型参数更新。

这里的 token 均值是演示约定。课程主脚本调用远端 `importance_sampling`，没有展示服务内部归约实现，不能根据这一演示断言 SDK 的归约分母。old logprobs 与 numpy 构造的优势是固定数据；重新让梯度穿过优势就会改变目标的梯度。

脚本另用规范化的二动作分布学生 `[0.8,0.2]`、老师 `[0.5,0.5]` 验证完整 reverse KL 约为 `0.192745`，其中第二个动作单独的 log 比却是 `-0.916291`。这说明负的单点差值与非负的 KL 可以同时成立。

## 7. 同步、异步与指标边界

[02-demo-async.py](https://github.com/datawhalechina/agentic-rl-lab/blob/6065110c457832bf37b2a205c89cabba9bffb7b7/experiments/general-opd/02-demo-async.py) 通过 `asyncio.gather` 并发 batch 内题目的 rollout 和多条 completion 的老师评分；仍在收集本 step 结果后执行学生更新。这里的异步主要是请求并发，不等于跨 step 多个旧学生持续采样的异步训练系统，也没有把算法换成另一种 OPD。

`reverse_kl_mean` 是采样 token 差值的汇总，长回答包含更多 token；吞吐包含刷新、采样、老师评分和更新时间；两者都不直接等于任务正确率。需同时观察生成长度、NaN、梯度、独立评测与保存重载。老师也可能犯错，KL 变小不自动说明学生数学能力提高。

后续 HTC 实战需要另行选择兼容的 student/teacher、冻结老师、正确右移并 gather 两侧概率、只优化学生 LoRA，再保存重载和做独立评测。当前还没有验证这些 OPD 环节，不能复用 GRPO 的训练结果冒充 OPD 训练记录。

## 8. 本阶段学习产出

完成了 GRPO 与 OPD 监督信号的对照，定位学生采样、老师同轨迹评分、优势计算、右移 Datum、importance ratio 和优化入口，阅读了同步/异步差异。数值演示验证零 loss 仍有非零梯度，以及单点负 log 比与完整 KL 非负并不矛盾。真实 OPD 效果、模型兼容性和 HTC 资源配置留待 Task05 实测。

参考：[活动要求](https://teamlearning.datawhale.cn/activities/14)、[课程教程](https://datawhalechina.github.io/agentic-rl-lab/experiments/general-opd/)。本文为代码学习解读，公式演示与真实模型实验分别记录。
