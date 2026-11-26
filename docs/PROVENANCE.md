# 来源、许可与实现边界

上游：https://github.com/qiqihezh/deepresearch-agent

固定提交：`3c59892d459c95a747166cd3c9573093c0794109`。

保留 `src/`、`evaluation/`、原脚本、配置和测试。原 README 另存为 `UPSTREAM_README.md`，原依赖说明另存为 `UPSTREAM_requirements.txt`。上游输出报告从当前文件树移除，避免被误认为本项目实验结果。

上游该提交没有独立 LICENSE 文件；其 README 明确声明 MIT（© 2025 DeepResearch Agent Contributors），pyproject.toml 同样标注 MIT。本仓库依照这些声明补入 MIT 全文并保留该署名；这不是声称上游原本存在 LICENSE 文件。新增代码同样按 MIT 发布。

上游 README 提及的 GRPO/veRL 不能直接当成可运行训练实现；本项目的 `cloud_research/` 是新增的独立 SFT/GRPO 实现，使用 TRL，不依赖缺失的本地 veRL。未复制 TRL 实现代码；参考其官方接口与文档：

- https://github.com/huggingface/trl/tree/v0.29.1
- https://huggingface.co/docs/trl/v0.29.1/en/sft_trainer
- https://huggingface.co/docs/trl/v0.29.1/en/grpo_trainer
- https://github.com/huggingface/peft
- https://docs.swanlab.cn/en/guide_cloud/integration/integration-huggingface-trl.html

修改范围：新增数据、训练、奖励、推理和 AutoDL 工作流；修复上游 tracing 在环境变量未设置时对 None 调用 lower() 的异常；包名、入口和 README 对应本项目更新。原模块中的启发式置信度、模型自评、随机 embedding 回退不等于真实质量；新增 full-agent 入口拒绝 embedding 加载失败后的随机回退。

2026-11-27：根据真实无卡容器的 2GB 内存限制，将原始 JSON 的整份载入改成两遍流式索引与选样，保持原抽样 ID 和顺序。新增 `ijson` 依赖及处理进度日志。

Qwen2.5-1.5B-Instruct 的模型卡声明 Apache-2.0。训练时另外下载的模型权重不包含在代码许可证授权内。

HotpotQA 原数据及镜像声明 CC BY-SA 4.0。模型训练与数据使用需保留数据来源、作者和许可；如果发布转换后的数据，按其许可提供署名和相同许可。仓库不打包真实数据。人工 examples 使用虚构人名地点，仅供接口测试。

数据引用：Yang et al., *HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering*, EMNLP 2018, https://arxiv.org/abs/1809.09600 。

ModelScope 原文件目录已经只读核验：`raw/hotpot_train_v1.1.json`、`raw/hotpot_dev_distractor_v1.json`；网页子集显示不代表训练集不存在。下载走实际文件端点而不是返回 Git LFS 指针的 `/repo/files` 端点，固定镜像 revision 和 SHA256。没有假定 MsDataset 的 viewer subset 支持 train。

复现能力边界：训练的是给定证据下的英文多跳答案与句子引用，不是搜索轨迹、规划器或整套多智能体的端到端强化学习。完整研究模式重用上游编排、压缩、记忆和红蓝模块，证据 Worker 换成可训练问答模型。中文研究演示是基础模型能力，不能证明 HotpotQA 训练增强了中文研究能力。
