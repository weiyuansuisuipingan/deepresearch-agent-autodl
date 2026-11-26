# 验收记录

首次验证日期：2026-11-25，环境为 Windows、Python 3.12.7、PyTorch 2.9.1+cpu。2026-11-27 的 AutoDL Linux / Python 3.12.3 / RTX 4090 实测增补见后文；两类检查均未启动真实训练。

## 已完成

首次完整测试：`25 passed`；Ruff 无错误，`pip check` 无依赖冲突。

2026-11-27 更新：针对 AutoDL 无卡容器仅分配 2GB 内存、原始 JSON 载入阶段进程被终止的情况，改为两遍流式处理。新增 JSON/JSONL、BOM、重复题、验证集重叠及三组随机种子的抽样一致性测试，确认只对选中的样本展开证据。更新后本地完整测试为 `30 passed`，仍未执行真实训练。

同日实际数据还发现支持事实句子索引越界。新增显式审计和固定候选顺序补样，拒绝原因写入数据 manifest，不修造标签；增加了坏标注拒绝、补足数量及重复运行一致性的回归测试。准备命令还隔离了无需使用的模型后端，实测仅加载分词器的峰值 RSS 约 128MiB。

- 固定上游 commit，检查实际目录、原模型接口、原 DAG／Planner／Summarizer／Red-Blue／Memory 模块。
- 只读核实 ModelScope 镜像 raw 文件列表、固定 revision、SHA256；用 HTTP Range 验证下载端点返回原始 JSON，另一个元数据端点返回的是 Git LFS 指针。
- 安装 requirements 和开发依赖，`pip check` 无冲突；Torch 在本地使用 CPU wheel。
- CPU 合约测试：来源格式统一、缺失标签拒绝、gold 句索引校验、固定种子与不重叠划分、提示词不读取参考标签、gold-blind token 预算、完整句选择、回答损失掩码、JSON／奖励与虚构引用、数据 hash 校验、适配器路径和模型身份检查。
- 使用原 Planner、DAG 和 Orchestrator，与模拟证据模型跑通两个有依赖的任务及原 Summarizer；不调用外部 LLM。
- 完整模式测试使用原记忆、压缩与 Red-Blue 模块，只有模型响应和 embedder 被替换为测试对象；成功保存 SQLite 和审查历史。这不是语义压缩效果或审查准确性的验证。
- 使用固定库版本构造 SFTConfig、GRPOConfig、实际 SFTTrainer 与 GRPOTrainer。用微小随机 CPU 模型验证已有 PEFT 适配器的保存和继续加载，检查数据列与 collator。**没有调用 train()，也没有 optimizer 更新。**
- 首次 Windows 检查只下载真实 Qwen 的 tokenizer/config，使用其 chat template 运行人工样例 prepare。逐条检查 130 个提示 tokens 被 -100 屏蔽，只保留 21 个目标 tokens（JSON 与结束标记）参与损失。
- Ruff 静态检查、Python 编译、CLI help／mock、Bash 语法与 PowerShell 发布脚本语法检查。

复查命令：

```bash
python -m pytest tests_cloud -q
python -m ruff check cloud_research tests_cloud
python -m pip check
python -m compileall -q cloud_research tests_cloud
git diff --check
bash -n scripts/cloud/setup_autodl.sh
bash -n scripts/cloud/run_pipeline.sh
```

轻量 CI 只安装 CPU 合约测试需要的依赖，跳过需要 Torch/TRL 的实际库测试。PEFT 对本地微小随机测试模型保存时可能提示没有基础模型 config 路径；这是测试构造方式的提示，不是从真实 Qwen 下载失败。

## 2026-11-27 AutoDL 准备验收

- 新实例为 RTX 4090 24GB、容器内存上限 120GiB，Python 3.12.3、PyTorch 2.9.1+cu128；CUDA 与 BF16 可用，依赖检查无冲突。完整测试为 **31 passed, 1 warning in 8.11s**。
- 下载并核验真实 Qwen 权重，单个 safetensors 文件 3,087,467,144 字节、338 个张量；原始 HotpotQA 两份文件的 SHA256 与固定版本一致。
- 完成真实数据准备：SFT 4,428 条、GRPO 891 条、dev 500 条、test 500 条。拒绝并审计 2 条无法映射支持事实的训练候选，再按固定顺序补足有效候选。SFT/GRPO 的后续预算过滤分别剔除 572/109 条。
- 数据准备耗时 603.79 秒，准备子进程峰值 RSS 617.87MiB。这不是 GPU 训练时间或训练显存。
- 四个划分的文件 hash、ID/规范化问题不重叠、提示词重建、1536 token 提示预算、可见引用 ID、训练 gold 覆盖和 SFT 损失掩码均通过检查。dev/test 平均支持事实覆盖率分别为 0.95047/0.95343，是数据覆盖率，不是模型准确率。
- 完成一次真实 4-bit GPU 推理：人工示例输出 Northbridge 及 E1/E2 引用，但包含 Markdown 代码围栏，因此严格 JSON 解析未通过。该检查证明量化加载和生成链路可运行，不能当作基准成绩。耗时 8.53 秒，PyTorch 记录的峰值已分配张量显存 1.438GiB，不代表整卡占用或训练峰值。
- 模拟 Agent 跑通原 DAG 的两个依赖任务及合成步骤。没有启动 SFT/GRPO、没有更新模型参数，也没有创建真实 SwanLab 训练实验。

## 仍待真实训练验收

- [x] 在 AutoDL Python 3.12.3 环境确认 CUDA/BF16、依赖和测试；Python 3.11 完整训练路径尚未实测。
- [x] 下载真实基础模型，准备真实 HotpotQA 数据，核对 manifest 的数量、覆盖率和来源指纹。
- [ ] 在默认 24GB 或短上下文配置下实际启动 SFT，确认 finite loss、非零 trainable params、显存未溢出。
- [ ] SwanLab 云端显示真实 SFT loss、学习率、显存；不要把 offline 或 mock 当作云端成果。
- [ ] SFT 生成 final 和完整 checkpoint；中断后从 checkpoint 恢复，检查 global_step／学习率继续。
- [ ] GRPO 从 SFT 适配器继续，观察答案奖励、引用奖励、格式分、组内奖励差异和生成长度。
- [ ] GRPO 保存与恢复；SwanLab 显示真实奖励曲线。
- [ ] 同一 test／同一解码参数分别评测 base、SFT、GRPO，核对逐题输出与云端指标一致。
- [ ] 本地材料、真实联网、完整记忆／压缩／红蓝模式生成报告，人工抽查 trace、引用与原文。
- [ ] 如需导出，检查合并权重加载后与适配器推理结果一致（容许浮点精度差异）。

已完成单条人工示例 GPU 推理，未运行真实训练、GPU 恢复训练或 SwanLab 云端训练实验，没有填写实验分数。真实训练耗时、吞吐量、峰值训练显存和效果改进幅度均待实测。
