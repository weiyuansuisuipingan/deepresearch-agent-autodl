# 后续维护所需上下文

用户目标：零基础学习 Agent，在自己的 AutoDL 实例运行；交付代码与公开 GitHub 仓库，本次不训练、不租卡。训练范围已确认是证据问答的 SFT＋GRPO，而不是端到端工具调用策略。

工程决策集中在 README 和 PROVENANCE；测试与剩余 GPU 验收在 VALIDATION。复现和排错优先读取这三份文件，再查看 `cloud_research` 中相关模块，无需重新读取上游全部代码。

关键约束：基础模型 Qwen2.5-1.5B-Instruct；训练直接依赖固定版本；不依赖 veRL/vLLM；数据源不静默切换；答案不进入生成提示；同一固定 test 比较三个阶段；适配器需要基础模型；默认 SwanLab cloud；仅在显式运行 train 或 run_pipeline 时启动训练。

禁止把测试随机模型、人工样例、MOCK 报告、上游原报告或示例数值当作本项目真实实验成绩。
