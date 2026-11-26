# DeepResearch Agent：AutoDL 单卡训练入门

面向 Agent 开发初学者的 DeepResearch 云端复现项目，集成 Qwen 证据问答模型的 QLoRA SFT、GRPO 强化学习、SwanLab 实验追踪与 AutoDL 单卡运行指南。

**本仓库交付训练代码，不附带训练好的模型或实验成绩。** 下载 GitHub 仓库得到的是程序；基础权重需要另行下载，微调适配器需要你启动训练后生成。已在 AutoDL RTX 4090 上完成数据准备和单条 4-bit 推理检查，尚未实测真实训练的显存、耗时或效果，不保证 GRPO 一定提升指标。检查范围见 [验收记录](docs/VALIDATION.md)。

本项目基于 [qiqihezh/deepresearch-agent](https://github.com/qiqihezh/deepresearch-agent)，固定上游提交 `3c59892d459c95a747166cd3c9573093c0794109`。上游原文与许可情况见 [来源说明](docs/PROVENANCE.md)，本项目检查记录见 [验收记录](docs/VALIDATION.md)。

## 1. 你将学到什么

- **Agent**：把研究问题拆成子任务，检索材料、保存中间结果、生成报告并进行审查的程序。这里重用上游 DAG 编排器，而非从头替换成普通聊天脚本。
- **SFT**：给模型看“问题＋材料 → 答案＋引用”的示例。QLoRA 用 4-bit 加载并冻结基础模型，只训练少量 LoRA 参数。
- **适配器**：训练输出的增量参数；`outputs/sft/final` 或 `outputs/grpo/final` 不能脱离基础 Qwen 权重独立使用。
- **GRPO**：针对一个问题采样多个回答，比较奖励后更新适配器。本项目训练给定证据下的答案与引用，**没有训练规划器、搜索动作或多轮工具轨迹**。
- **SwanLab**：在浏览器看损失、学习率、奖励、显存和评测指标。训练运行后才会产生真实曲线。

完整研究流程为：原 Planner 生成 DAG → 新 Evidence Worker 检索材料并调用本地问答模型 → 原 Summarizer 合成报告。加 `--full-agent` 后启用原语义压缩、SQLite 共享记忆、Red/Blue 审查；这些角色使用同一基础 Qwen、临时禁用问答适配器，避免把 JSON 问答输出格式用于规划和写报告。GPU 生成共用锁，不同时运行多份模型。

默认模型是 [Qwen/Qwen2.5-1.5B-Instruct](https://www.modelscope.cn/models/Qwen/Qwen2.5-1.5B-Instruct)。较小的模型便于先学会完整流程，复杂研究、规划及审查的质量仍受其能力限制。

## 2. AutoDL 租卡和安装

建议第一次选择单张 **24GB NVIDIA GPU**，例如同显存规格的 3090／4090；固定版本的 QLoRA 路径要求支持 BF16（Ampere 或更新架构）。这是配置设计目标，不是已经测得的显存保证。建议主机内存至少 32GB、可用磁盘至少 35GB。不要一上来选多卡。租金、可用库存和 CUDA 驱动以你租用时的控制台为准。

选择带 Python 3.11 的 Linux/PyTorch 镜像，进入实例终端。系统已有 Python 环境与下面的隔离环境无关；不依赖镜像预装的 Transformers。

```bash
nvidia-smi
cd /root/autodl-tmp
# 首次发布的目标地址；如果最终仓库链接不同，以实际发布地址为准。
git clone https://github.com/weiyuansuisuipingan/deepresearch-agent-autodl.git
cd deepresearch-agent-autodl

python3.11 -m venv .venv
source .venv/bin/activate
bash scripts/cloud/setup_autodl.sh
```

安装脚本固定 PyTorch 2.9.1 CUDA 12.8，以及 `requirements.txt` 中的 TRL 0.29.1、Transformers 4.57.6、PEFT、Accelerate、Datasets、bitsandbytes、SwanLab 和 ModelScope 等直接依赖。驱动需支持所选 CUDA wheel；`nvidia-smi` 的 CUDA 显示表示驱动能力，不是要求安装相同版本的本地 toolkit。若驱动仅支持 CUDA 12.6，可在确认兼容后改为：

```bash
TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 bash scripts/cloud/setup_autodl.sh
```

执行以下命令检查，不会训练：

```bash
python -m pip check
python -m cloud_research check
python -m pytest tests_cloud -q
python -m cloud_research research --mock --query "Where is Mira's university?" --output outputs/mock
```

`--mock` 只验证原 DAG 与新 Worker 的程序连接，输出明确标注 MOCK；不能拿来计算模型成绩。examples 人物地点均为虚构。

`examples/hotpot_tiny_*.jsonl` 是人工构造的小型 HotpotQA 格式样例，供检查转换流程，不能用于报告模型效果。下载分词器后可检查：

```bash
python -m cloud_research prepare --source local \
  --train-file examples/hotpot_tiny_train.jsonl --validation-file examples/hotpot_tiny_validation.jsonl \
  --model "$CLOUD_ROOT/models/qwen" --sizes 2 1 1 2 --output "$CLOUD_ROOT/data/tiny-check"
```

AutoDL 标准容器通常将 `/root/autodl-tmp` 作为数据盘；Pro 容器该路径可能是系统盘上的保留目录。以下统一使用这个工作路径，容量及保留规则参考 [AutoDL 存储文档](https://www.autodl.com/docs/instance_data/) 和 [Pro 文档](https://www.autodl.com/docs/instance_pro_data/)。

## 3. 下载基础模型

所有命令都在仓库根目录执行，且每个新终端都要先激活 `.venv`。准备工作目录：

```bash
export CLOUD_ROOT=/root/autodl-tmp/deepresearch-work
mkdir -p "$CLOUD_ROOT/models" "$CLOUD_ROOT/data" "$CLOUD_ROOT/outputs"
export HF_HOME="$CLOUD_ROOT/cache/huggingface"
export MODELSCOPE_CACHE="$CLOUD_ROOT/cache/modelscope"
export SWANLAB_LOG_DIR="$CLOUD_ROOT/outputs/swanlog"

python -m cloud_research download \
  --provider modelscope \
  --model-id Qwen/Qwen2.5-1.5B-Instruct \
  --output "$CLOUD_ROOT/models/qwen"
```

也可以显式使用 `--provider huggingface`，不会在两个服务之间自动切换。`--revision` 可指定模型仓库版本；下载来源记入 `download_source.json`。适配器元数据还保存基础模型 config 和 tokenizer 的 SHA256，以检查误接不同模型；该检查并不等同于对所有权重的密码学校验。

## 4. 准备 HotpotQA 数据

默认从 [ModelScope/OpenDataLab/HotpotQA](https://www.modelscope.cn/datasets/OpenDataLab/HotpotQA/summary) 下载原始 train 和 dev-distractor JSON，固定 revision 并校验两份文件的 SHA256。默认约下载 613MB 原始数据，不需要手动在网页点下载。

```bash
python -m cloud_research prepare \
  --source modelscope \
  --model "$CLOUD_ROOT/models/qwen" \
  --raw-cache "$CLOUD_ROOT/data/raw" \
  --output "$CLOUD_ROOT/data/prepared"
```

可选来源（只能选择其中一种；不要对同一输出目录重复执行）：

```bash
# 方案 B：Hugging Face；可加 --revision 固定数据提交
python -m cloud_research prepare --source huggingface \
  --model "$CLOUD_ROOT/models/qwen" --output "$CLOUD_ROOT/data/prepared-hf"

# 方案 C：你已下载官方 JSON。validation-file 必须是有答案的 dev-distractor，不能用无标签 test。
python -m cloud_research prepare --source local \
  --train-file /absolute/path/hotpot_train_v1.1.json \
  --validation-file /absolute/path/hotpot_dev_distractor_v1.json \
  --model "$CLOUD_ROOT/models/qwen" --output "$CLOUD_ROOT/data/prepared-local"
```

固定种子 42，从官方 train 选择互不重叠的 SFT 5,000、GRPO 1,000、开发验证 500 条；官方 validation 选择最终评测 500 条。按 ID 和规范化问题去重，官方 validation 的重叠题从训练池移除。小规模调试可指定 `--sizes 100 40 20 20`，应使用新的输出目录。

原始 JSON 使用 `ijson` 流式读取：第一遍仅索引 ID 和问题，按固定种子抽样后，第二遍只展开入选样本的证据。抽样顺序与原来整份载入的算法保持一致。终端会显示索引及每 250 条样本的处理进度。AutoDL 无卡模式可能只分配 2GB 内存，主机规格里显示的内存不一定是当前容器限额；流式处理用于降低这一步的内存占用，不改变训练硬件要求。

公开原始数据中可能存在支持事实句子索引越界等无效标注。准备过程会逐条打印拒绝原因，写入 `manifest.json` 的 `annotation_audit.rejected_candidates`，并按同一固定随机候选顺序补足合法样本；不修改原始答案或猜测缺失证据。候选窗口包含少量备用题，因此审计记录也可能包含未进入最终划分的备用候选。对标注合法的数据，抽样 ID 与顺序保持不变。

`prepare` 命令只使用分词器，会在该进程中禁用 Transformers 的模型后端，避免为 CPU 预处理加载 CUDA/PyTorch 库。如果出现“only tokenizers, configuration and file/data utilities can be used”的提示，这是本步骤的预期设置；不会改变之后单独启动的训练进程。

把段落拆成带 ID 的句子；只按问题与候选证据做词法相关度排序，再按分词器实际 token 数保留完整句子。这个过程不读取答案或 gold 支持事实。默认提示词预算 1536 tokens；预算后缺失 gold 证据的 SFT／GRPO 样本会剔除，实际训练条数因此可能小于抽取条数。开发集、最终评测集不因 gold 覆盖不足而剔除，报告可见证据覆盖率。`manifest.json` 记录抽取数、保留数、丢弃数、ID、来源指纹与输出 SHA256。

数据主要为英文。SFT 的标准输出形如：

```json
{"answer":"Northbridge","citations":["E1","E2"]}
```

答案和 gold 引用只存在于监督目标及奖励字段，生成提示词不含这些字段。自然材料中出现答案属于正常证据。没有生成或伪造思维链。

## 5. 登录 SwanLab

注册／登录 [SwanLab](https://swanlab.cn)，在个人设置中取得 API Key。使用交互式输入，避免把密钥直接写入 shell 历史或 README：

```bash
read -rsp "SwanLab API Key: " SWANLAB_API_KEY; echo
export SWANLAB_API_KEY
export SWANLAB_PROJECT=deepresearch-agent-autodl
```

默认必须云端记录。未提供可用凭证时会明确报错，不自动变成离线实验。训练启动后终端会显示真实实验链接；打开项目即可比较 SFT、GRPO 和三个评测实验。可显式添加 `--swanlab-mode offline` 调试，但离线记录不会自动出现在云端，也不算已完成云端验收。

## 6. 开始 SFT，然后 GRPO

**从这里开始会占用 GPU 并训练；交付者没有运行这些命令。**

```bash
python -m cloud_research train sft \
  --model "$CLOUD_ROOT/models/qwen" \
  --data "$CLOUD_ROOT/data/prepared" \
  --config configs/cloud/default.json \
  --output "$CLOUD_ROOT/outputs/sft"

python -m cloud_research train grpo \
  --model "$CLOUD_ROOT/models/qwen" \
  --data "$CLOUD_ROOT/data/prepared" \
  --config configs/cloud/default.json \
  --sft-adapter "$CLOUD_ROOT/outputs/sft/final" \
  --output "$CLOUD_ROOT/outputs/grpo"
```

默认 SFT 300 个 optimizer steps，学习率 2e-4；GRPO 100 steps，学习率 5e-6。微批量均为 1；梯度累积分别为 8、4。GRPO 每题生成 2 个候选，生成组大小与有效批量匹配。每 25 steps 保存完整检查点，只保留最近 2 个；`final/` 是适配器而非完整基础模型。默认 `beta=0`，不加载额外 reference 模型，没有 KL 正则；使用 TRL 的 `loss_type=grpo`，不依赖 vLLM。

奖励：`0.6 × 答案 token F1 + 0.3 × 支持事实引用集合 F1 + 0.1 × JSON 格式正确性`。JSON 解析失败或字段类型不符，所有分项均为零；虚构引用保留在 precision 分母里，不获得引用分。格式合法但答案错误仍可能有格式分，因此要同时看答案 F1 和引用 F1，不能只看总奖励。所有候选奖励相同时没有有效组内学习信号，需检查数据、长度和奖励分布。

SwanLab 中可查看 `train/loss`、学习率、`rewards/answer_reward/mean`、`rewards/citation_reward/mean`、`rewards/format_reward/mean` 等 TRL 回调指标，以及 `system/peak_allocated_gib`。实际指标名称以上述固定版本回调输出为准；GRPO loss 接近零不代表能力完美。SFT 开发集记录 eval loss；GRPO 质量用下一节独立评测。

需要后台完成完整训练与三阶段评测时，先确保下载、数据准备和密钥已完成，再运行：

```bash
mkdir -p "$CLOUD_ROOT/outputs"
nohup bash scripts/cloud/run_pipeline.sh > "$CLOUD_ROOT/outputs/pipeline.log" 2>&1 &
echo $! > "$CLOUD_ROOT/outputs/pipeline.pid"
tail -f "$CLOUD_ROOT/outputs/pipeline.log"
```

不要同时启动多份脚本。已有非空输出目录默认拒绝覆盖。Ctrl+C 退出 tail 不会停止 nohup 作业。

## 7. 比较基础模型、SFT 和 GRPO

三个评测使用同一准备目录、同一 test 样本、同一确定性解码设置。下面命令不会训练，但会运行 GPU 推理：

```bash
python -m cloud_research evaluate --name base \
  --model "$CLOUD_ROOT/models/qwen" --data "$CLOUD_ROOT/data/prepared" \
  --output "$CLOUD_ROOT/outputs/eval-base"

python -m cloud_research evaluate --name sft \
  --model "$CLOUD_ROOT/models/qwen" --data "$CLOUD_ROOT/data/prepared" \
  --adapter "$CLOUD_ROOT/outputs/sft/final" --output "$CLOUD_ROOT/outputs/eval-sft"

python -m cloud_research evaluate --name grpo \
  --model "$CLOUD_ROOT/models/qwen" --data "$CLOUD_ROOT/data/prepared" \
  --adapter "$CLOUD_ROOT/outputs/grpo/final" --output "$CLOUD_ROOT/outputs/eval-grpo"
```

`metrics.json` 保存答案 EM/F1、引用 F1、格式正确率、奖励、无效引用平均数、gold 证据覆盖率、数据清单 hash 和样本数；逐题输出在 `predictions.jsonl`。也同步到 SwanLab。`--limit 20` 适合检查推理流程；比较时三个实验必须使用相同 limit，正式成绩使用完整固定 test。请不要根据 test 调参，调参用 dev。

这些指标是 HotpotQA distractor 给定证据的局部指标，并非开放网络完整研究能力的官方复现成绩。没有在本地执行 GPU 评测，没有预先编造成绩表。

## 8. 把训练模型接回研究 Agent

最小本地材料示例，无需搜索 API Key：

```bash
python -m cloud_research research \
  --query "Which city contains the university where Mira studied?" \
  --model "$CLOUD_ROOT/models/qwen" \
  --adapter "$CLOUD_ROOT/outputs/grpo/final" \
  --corpus examples/corpus.jsonl --output "$CLOUD_ROOT/outputs/research-local"
```

自己的本地 JSONL 材料每行包含 `title`、`text`，可选 `url`；只把你希望用于研究的材料放入该文件。Worker 的 `EvidenceAnswerer.answer(question, evidence)` 接口返回 `answer`、`citations` 和实际可见 evidence；无效 JSON、虚构引用或非空答案却无引用会使该任务失败，留在 `evidence_trace.json` 中，不伪装为成功结果。

报告中的 `[task_id:E1]` 标识对应 trace 中的句子和来源，避免不同子任务 E1 混淆。最终报告由原 Summarizer 生成，可能改变／丢失引用或引入新表述，红蓝审查也不保证事实正确；审查时以 trace 和原文为依据。confidence 是上游启发式值，不是准确率。

完整流程需要额外 embedding 模型；先下载，再运行：

```bash
python -m cloud_research download --provider huggingface \
  --model-id sentence-transformers/all-MiniLM-L6-v2 \
  --output "$CLOUD_ROOT/models/minilm"

python -m cloud_research research --full-agent \
  --embedding-model "$CLOUD_ROOT/models/minilm" \
  --query "Which city contains the university where Mira studied?" \
  --model "$CLOUD_ROOT/models/qwen" --adapter "$CLOUD_ROOT/outputs/grpo/final" \
  --corpus examples/corpus.jsonl --output "$CLOUD_ROOT/outputs/research-full"
```

如需真实联网，取得博查 API Key 后显式选择 `--search bocha`。搜索服务可能收费，程序不会自动开通服务。下面仅给运行代码：

```bash
read -rsp "Bocha API Key: " BOCHA_API_KEY; echo
export BOCHA_API_KEY
python -m cloud_research research --search bocha \
  --query "What evidence supports recent advances in battery recycling?" \
  --model "$CLOUD_ROOT/models/qwen" --adapter "$CLOUD_ROOT/outputs/grpo/final" \
  --output "$CLOUD_ROOT/outputs/research-web"
```

联网 Worker 使用搜索返回的摘要作为证据，没有默默执行任意网页脚本或本地代码。网页全文工具仍保留在上游源码中，新增入口不默认暴露代码沙箱。研究输出为 `report.md`、`evidence_trace.json`、`adversarial_history.json`、`run.json`；完整模式另保存 SQLite 记忆，每次运行使用独立 session。未启用或未触发审查时 history 为空。

## 9. 恢复训练、低显存和导出

恢复必须使用完整 `checkpoint-N`，不能把 `final/` 当作带优化器的检查点：

```bash
python -m cloud_research train sft \
  --model "$CLOUD_ROOT/models/qwen" --data "$CLOUD_ROOT/data/prepared" \
  --output "$CLOUD_ROOT/outputs/sft" \
  --resume "$CLOUD_ROOT/outputs/sft/checkpoint-25"

python -m cloud_research train grpo \
  --model "$CLOUD_ROOT/models/qwen" --data "$CLOUD_ROOT/data/prepared" \
  --sft-adapter "$CLOUD_ROOT/outputs/sft/final" \
  --output "$CLOUD_ROOT/outputs/grpo" \
  --resume "$CLOUD_ROOT/outputs/grpo/checkpoint-25"
```

恢复时保留同一配置文件与数据目录，检查点恢复 optimizer、scheduler 和 RNG；如果中途修改了 max_steps 等配置，本入口会拒绝恢复，避免混淆实验。恢复会创建一个新 SwanLab 实验，不假装延续旧云端曲线。

显存不足先确认没有其他 GPU 进程。使用低显存配置时必须重新准备匹配的短提示数据，并以新的目录运行 SFT 和 GRPO：

```bash
python -m cloud_research prepare --source modelscope \
  --model "$CLOUD_ROOT/models/qwen" --raw-cache "$CLOUD_ROOT/data/raw" \
  --max-prompt-tokens 768 --output "$CLOUD_ROOT/data/prepared-low"
python -m cloud_research train sft --config configs/cloud/low_memory.json \
  --model "$CLOUD_ROOT/models/qwen" --data "$CLOUD_ROOT/data/prepared-low" \
  --output "$CLOUD_ROOT/outputs/sft-low"
python -m cloud_research train grpo --config configs/cloud/low_memory.json \
  --model "$CLOUD_ROOT/models/qwen" --data "$CLOUD_ROOT/data/prepared-low" \
  --sft-adapter "$CLOUD_ROOT/outputs/sft-low/final" --output "$CLOUD_ROOT/outputs/grpo-low"
```

短预算会丢弃更多训练样本，不承诺相同效果。低显存研究推理也可加 `--max-prompt-tokens 768`。评测要统一 `--max-new-tokens 128`。默认配置 SFT 只计算回答和结束标记的损失，过长完整目标会剔除并显示数量，不截断成残缺 JSON。

适配器推理无需合并；如果要导出独立全量权重，可在有足够 CPU 内存的机器运行（通常至少预留 16GB 可用内存）：

```bash
python -m cloud_research export --model "$CLOUD_ROOT/models/qwen" \
  --adapter "$CLOUD_ROOT/outputs/grpo/final" --output "$CLOUD_ROOT/models/grpo-merged"
```

导出在未量化基础模型上合并适配器，不把适配器合并进 4-bit 权重。权重和数据不应提交 GitHub；请另行备份云端实验与检查点。

## 10. 常见问题

| 现象 | 处理 |
| --- | --- |
| `cuda_available=false` | 确认实例启用了 GPU、驱动正常，并安装了 CUDA 版 PyTorch。CPU 测试可通过不代表可以训练。 |
| bitsandbytes / CUDA 动态库错误 | 使用干净环境，检查 driver 与 PyTorch CUDA wheel；不要混装多个 torch。 |
| 下载网络错误 | 重试同一来源，或显式换 `--source`／`--provider` 并使用新的数据输出目录。不会自动切镜像。 |
| ModelScope SHA256 不匹配 | 不绕过校验；确认网络及原文件版本，必要时用官方数据的 local 入口。 |
| prepared 提示训练条数不足或为零 | 检查 manifest 的 gold 覆盖率，增加提示预算，确认使用 distractor 有标签数据。 |
| SwanLab 无曲线 | 检查密钥、网络和日志中的实验链接；offline 模式不在云端展示。 |
| GRPO reward 标准差长期为零 | 候选没有区别或均解析失败；检查输出、SFT、生成长度及格式，不能靠增大训练步数保证解决。 |
| 本地材料研究任务失败 | 查看 evidence_trace；1.5B 模型可能不能稳定规划或生成 JSON，不能把失败报告当作实验成果。 |
| CLI 提示输入／配置不匹配 | 使用原基础模型、原 prepared 目录和原 config；不要把别的适配器改名后接入。 |

## 11. 代码目录与发布

```text
cloud_research/          新增数据、奖励、训练、推理与原 Agent 桥接
configs/cloud/          默认单卡与短上下文配置
scripts/cloud/          AutoDL 安装、训练流水线、GitHub 发布脚本
tests_cloud/            新增 CPU 合约与实际库接口测试
examples/               仅人工虚构测试材料
src/                    上游 Agent 核心模块
evaluation/             上游评测（独立于新增的训练评测入口）
docs/                   来源说明、验收记录、原 README
```

本项目不复用上游 README 中“165 次实验”的说法作为自身成绩。直接依赖版本已固定，传递依赖由 pip 解析；成功安装后可用 `pip freeze > "$CLOUD_ROOT/outputs/environment.txt"` 保存本次完整环境。

GitHub CLI 重新登录后，可以在 Windows PowerShell 的仓库根目录发布：

```powershell
gh auth login --hostname github.com --git-protocol https --web
powershell -NoProfile -File scripts/cloud/publish_github.ps1
```

脚本只创建新公开仓库，不覆盖同名仓库；需要本地代码已经提交。使用自己实际账号下的发布链接。`.env`、密钥、模型、数据、运行输出和 SwanLab 日志均不加入 Git。

代码 MIT；Qwen 模型 Apache-2.0；HotpotQA 数据 CC BY-SA 4.0，分别遵循各自许可，详见 [PROVENANCE](docs/PROVENANCE.md)。
