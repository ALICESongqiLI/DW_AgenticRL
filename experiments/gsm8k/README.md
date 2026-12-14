# GSM8K 完整回答 GRPO 实验

运行方法与环境说明见 [项目首页](../../README.md)。训练代码与 Slurm 示例位于本目录，真实运行记录位于 [results](results/)。

公开脚本通过 `MODEL_PATH` 读取本地模型 snapshot；Slurm 脚本还需要 `PYTHON_BIN`。原始运行使用的环境版本与参数见 results/environment.json 和 results/config.json。公开代码仅调整环境入口，未在新的环境重跑。
