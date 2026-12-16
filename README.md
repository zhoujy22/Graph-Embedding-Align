# Graph Embedding Align

使用电路图训练表征，再将图表征对齐到小型语言模型，完成功能描述、实现说明和等价变体的 PPA 排序。

**新实验入口：** [等价组联合训练与数据接入操作手册](docs/equivalent_group_runbook.md)。每个寄存器/输出 fan-in cone 生成一个 token，配合 cone 连接和网表属性文本输入 LLM；冻结 GNN 的局部编码可按内容复用。同一原始设计的全部有效变体组成一组，分别按面积、功耗、整设计 setup slack 排序；联合优化功能文本、实现文本、功能一致性和 listwise 排序损失。HierRTL 用于 GNN 预训练，生成数据用于后续对齐/全量微调。 当前 Incremental-RTLOpt 已固定为 240 个训练组、60 个验证组；导入保留原划分，开发评测使用 `--split validation`（暂无 test 集）。

以下保留第一版 baseline 的运行方式和架构图，便于复现实验；其中单任务 SFT 与数值 PPA 预测不代表新的组级训练入口。

**Baseline 运行顺序：准备数据 → 自监督预训练 GNN → 为每个任务训练 MLP → LLM 全量微调 → 测试集推理。** 三个任务共享 GNN 初始化，分别训练自己的 MLP 与完整 LLM，目前不做联合多任务训练。

![框架 Overview](docs/figures/overview.svg)

[可编辑 SVG](docs/figures/overview.svg) · [PNG 预览](docs/figures/overview.png)

## 模型和实验逻辑

```text
电路图（节点 51 维）
  → 4 层 Transformer 邻居消息聚合 GNN（768 维，12 个头）
  → 节点表征 N×768 → 均值读出 → 图向量 768 维
  → MLP（768 → 1536 → 8×D）→ 8 个图前缀 token
  → 图前缀 + 任务提示词 → Qwen2.5-0.5B-Instruct → 答案
```

D 为语言模型的 token embedding 维度。Transformer 是 GNN 层内部的邻居消息聚合机制：节点提供 Query，邻居提供 Key/Value，注意力仅沿图连接计算。用关系 embedding 区分自身、输入邻居、输出邻居。每层包含残差连接、LayerNorm 和 `768 → 3072 → 768` 前馈网络，不构建全图 N×N 注意力矩阵。

| 阶段 | 训练目标 | 更新参数 | 冻结参数 |
|---|---|---|---|
| A：`pretrain` | 遮蔽节点类型恢复 + 有向边重建 | GNN、自监督任务头 | 无 |
| B：`align` | 根据图生成任务答案 | MLP | GNN、LLM |
| C：`finetune` | 根据图生成任务答案 | MLP、LLM 全部参数 | GNN |

阶段 A 不使用 PPA 或文本标签。默认遮蔽 15% 节点的全部特征、移除 15% 唯一有向边，损失为节点交叉熵与边二分类损失之和。移除边不参与消息传递，负边来自原图不存在的连接。验证使用固定扰动种子。

阶段 B/C 只对答案 token 计算交叉熵。GNN 保持冻结并关闭 dropout；阶段 B 冻结完整 Qwen，仅更新 MLP；阶段 C 更新 MLP 和 Qwen 全部参数，包括 embedding、注意力、FFN 与输出层，不再使用 PEFT/LoRA。

### LLM 输入模板与电路 token 位置

训练和推理共用 `src/circuit_repr/prompting.py`，通过 tokenizer 原生 `apply_chat_template` 构造 system/user/assistant 角色。电路向量插入 user 消息内部，而不是放在整个序列开头：

```text
system: You are a digital circuit analysis assistant.
        The user provides a circuit graph encoded as continuous embeddings
        between <circuit> and </circuit>. Use this representation to answer
        the requested task. Do not invent unsupported details.
user:   Circuit representation:
        <circuit>
        [8 个连续电路 embedding]
        </circuit>
        Task:
        [Task 1/2/3 的任务指令]
assistant: [训练答案；推理时由模型生成]
```

上面是结构示意，实际角色边界使用 Qwen 原生模板。`<circuit>`/`</circuit>` 是普通文本标记，无需扩充 tokenizer 词表；中间是实际 soft embeddings，不输入占位符字符串。八个向量仍由单一池化图向量投影得到，未改为 query pooling。

训练仅监督 assistant 答案与模板结束符；system、user、assistant 开头标记及电路 embeddings 均屏蔽 loss。推理使用完全相同的前缀，在 assistant 起始处生成。`--max-length` 默认 1024，包含文本和 8 个电路 token；超长训练样本明确报错，不静默截断答案。需要时提高该参数并确认基座上下文容量。

GNN 自监督 checkpoint 可继续使用。此前采用裸图前缀的 align/finetune checkpoint 与新提示格式不兼容，应从 GNN checkpoint 重新执行阶段 B/C；新 checkpoint 记录 `prompt_format=circuit_user_chat_v1`，加载时校验。

## 1. 安装

在项目根目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

下面命令面向 GPU 服务器，使用 `--device cuda`。本地运行改为 `--device cpu`；MPS 尚未验证。服务器需要与驱动兼容的 CUDA 版 PyTorch。不要复制本机 `.venv/`，`requirements-lock.txt` 仅记录本地验证环境。

### 首次运行：下载 Qwen

阶段 A 只训练 GNN，不需要 Qwen。首次运行阶段 B 时，若本机没有缓存，`from_pretrained` 会下载 Qwen 权重、配置和 tokenizer；后续运行复用缓存。建议在启动双卡之前单独下载，避免训练开始时等待网络：

```bash
hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir data/models/Qwen2.5-0.5B-Instruct
```

然后将第 4 节的 `MODEL` 设置为 `data/models/Qwen2.5-0.5B-Instruct`，阶段 B/C 均使用同一值。服务器无外网时，在可联网机器下载后复制整个目录。完整本地目录可配合 `HF_HUB_OFFLINE=1` 使用。若继续使用模型 ID，默认使用 Hugging Face 缓存，可在运行前设置 `HF_HOME` 到服务器磁盘。模型目录已加入 Git 忽略规则。参见 [Transformers 模型加载文档](https://huggingface.co/docs/transformers/v4.57.1/main_classes/model)。

## 2. 准备数据

### HierRTL：图和 PPA

先取得 [HierRTL 数据集](https://huggingface.co/datasets/JieJayZheng/HierRTL)访问权限，通过 `hf auth login` 或环境变量 `HF_TOKEN` 配置认证。

```bash
python scripts/download_hierrtl.py \
  --revision 6afe80dc232e0c1e480a8cd088d689921302639a
mkdir -p data/extracted
tar -xzf data/raw/ppa_slack.tar.gz -C data/extracted
tar -xzf data/raw/region_ranking.tar.gz -C data/extracted
python scripts/prepare_hierrtl.py
```

下载脚本校验 SHA256，解压需要单独执行。生成 `data/processed/hierrtl.jsonl`，共 22,848 个图，沿用官方 train/validation/test：18,270 / 2,272 / 2,306。

节点特征为 50 维类型 one-hot + 寄存器标记，连接来自 NPZ 的 `edge_index`。当前未使用位宽、常量、边角色或 cone 层次信息，也未接入 region ranking 和寄存器 slack 节点任务。

### DeepRTL：功能描述和 specification

```bash
hf download liuyi2000/deeprtl_finetuning_dataset \
  train_data_functional_description.json train_data_specification.json \
  --repo-type dataset --revision b6f6ee6d647293db3b60007fc8cadc39a2382fb1 \
  --local-dir data/raw/deeprtl
python -c "from pathlib import Path; Path('data/raw/deeprtl/REVISION').write_text('b6f6ee6d647293db3b60007fc8cadc39a2382fb1\n')"
python scripts/match_deeprtl.py
```

脚本根据 RTL 原文或仅有空白差异的 token 序列匹配文本，排除跨 split 的归一化重复设计和冲突标签。每条记录保留原始划分、图路径、PPA 以及文本来源证据；统计写入 `data/processed/deeprtl_matched/report.json`。

| 用途 | 数据清单 | train | validation | test |
|---|---|---:|---:|---:|
| GNN 预训练、Task 3 | `data/processed/hierrtl.jsonl` | 18270 | 2272 | 2306 |
| Task 1/2，使用共同样本 | `data/processed/deeprtl_matched/both.jsonl` | 2566 | 188 | 171 |
| 仅 Task 1，可选 | `data/processed/deeprtl_matched/task1.jsonl` | 2568 | 189 | 171 |

共同样本共 2,925 个。Task 2 单独清单与共同样本数量相同。上游发布库名为 DeepRTL，尚未确认其覆盖完整 DeepRTL2 数据。文本未逐条人工审核；spec 包含功能及实现说明，并不严格等同于 GenEDA 的标注规范。匹配过滤无法排除所有语义近似的设计，完整 HierRTL 的 Task 3 划分也尚未做同样的归一化去重。

**已有数据或迁移到服务器：**复制 `data/extracted/` 和 `data/raw/deeprtl/` 后，重新执行 `prepare_hierrtl.py` 与 `match_deeprtl.py`。清单含本机绝对路径，不能直接跨机器复用。数据、权重和虚拟环境均不上传 Git。

## 3. 阶段 A：自监督预训练 GNN

```bash
mkdir -p outputs/ssl_pretrain
python -m circuit_repr.train \
  --stage pretrain \
  --data data/processed/hierrtl.jsonl \
  --hidden 768 --gnn-layers 4 --heads 12 --dropout 0.1 \
  --mask-ratio 0.15 --edge-ratio 0.15 --edge-weight 1.0 \
  --device cuda --seed 42 --epochs 3 --lr 1e-4 \
  --output outputs/ssl_pretrain \
  > outputs/ssl_pretrain/train.log 2>&1
```

输出 `outputs/ssl_pretrain/model.pt`，后续所有任务都从这里初始化 GNN。日志中的 `train_loss` / `validation_loss` 为自监督加权总损失。旧架构 checkpoint 不兼容，需要重新预训练。

## 4. 选择任务，运行阶段 B/C

选择一个任务；下面示例默认 Task 1。只需修改第一行，即可独立运行 Task 2 或 Task 3：

```bash
TASK=task1
case "$TASK" in
  task1|task2) DATA=data/processed/deeprtl_matched/both.jsonl ;;
  task3) DATA=data/processed/hierrtl.jsonl ;;
  *) echo "Unknown task"; exit 1 ;;
esac
MODEL=Qwen/Qwen2.5-0.5B-Instruct
mkdir -p "outputs/${TASK}_align" "outputs/${TASK}_finetune"
```

| 任务 | LLM 输出 | 标签来源 |
|---|---|---|
| `task1` | 功能描述 | DeepRTL functional description |
| `task2` | 实现说明 | DeepRTL specification |
| `task3` | 四项 PPA 数值 JSON | HierRTL `raw_targets` |

在同一个终端中，先训练 MLP 对齐：

```bash
python -m circuit_repr.train \
  --stage align --task "$TASK" --data "$DATA" \
  --checkpoint outputs/ssl_pretrain/model.pt \
  --model "$MODEL" --hidden 768 --gnn-layers 4 --heads 12 --dropout 0.1 \
  --device cuda --seed 42 --epochs 3 --lr 1e-4 \
  --output "outputs/${TASK}_align" \
  > "outputs/${TASK}_align/train.log" 2>&1
```

确认对齐完成、生成 checkpoint 后，再进行双 A100 全量微调：

```bash
torchrun --standalone --nproc_per_node=2 -m circuit_repr.train \
  --stage finetune --task "$TASK" --data "$DATA" \
  --checkpoint "outputs/${TASK}_align/model.pt" \
  --model "$MODEL" --hidden 768 --gnn-layers 4 --heads 12 --dropout 0.1 \
  --device cuda --precision bf16 --grad-accum-steps 8 --gradient-checkpointing \
  --seed 42 --epochs 3 --lr 2e-5 \
  --output "outputs/${TASK}_finetune" \
  > "outputs/${TASK}_finetune/train.log" 2>&1
```

阶段 B/C 使用同一模型和 encoder 配置。`MODEL` 可设置为服务器本地 Qwen 权重目录。每个任务必须使用自己的 align checkpoint。阶段 C 输出 `model.pt`（GNN + MLP）、`llm/`（完整微调权重与配置）、`tokenizer/`。迁移或推理时保留整个输出目录；无需另行提供 adapter。当前格式的 align checkpoint 可直接用于全量微调，旧 LoRA checkpoint 不支持此流程。

双卡命令假设**同一台服务器有两张 A100**，每卡一个 DDP 进程；每卡 1 张图 × 累积 8 步 × 2 卡 = 通常每次更新 16 张图，最后不足的累积组按实际数量归一化。各卡保留完整模型和优化器，DDP 不合并两卡显存。训练 sampler 会在样本数不能整除卡数时补齐少量重复样本，验证集不补齐、全局汇总 loss。阶段 B 也可将 `python` 替换为 `torchrun --standalone --nproc_per_node=2` 并添加相同精度/累积参数；阶段 A 默认保持单卡 FP32。

如果是两台服务器各一张 A100，在两台机器使用相同代码和本地数据布局，分别将启动前缀设为 `torchrun --nnodes=2 --nproc_per_node=1 --node_rank=0 --master_addr=<主节点IP> --master_port=29500` 和 `--node_rank=1`，再接 `-m circuit_repr.train` 及相同参数；不要加 `--standalone`。主节点保存输出。

学习率 `2e-5` 是全量微调的起始设置，需根据验证集调优。最大图的显存峰值仍需在服务器实测，不能把双卡总显存视为单图可用显存。

Task 3 通过 LLM 生成原始单位的 `area_um2`、`power_mw`、`wns_ns`、`tns_ns`，没有额外 PPA 回归头，也不将标签数值放入输入。预测对应 HierRTL 的实现条件，不适用于任意工艺或约束。

## 5. 测试集推理与评测

沿用上一步的 `TASK`、`DATA` 变量：

```bash
python -m circuit_repr.infer \
  --checkpoint "outputs/${TASK}_finetune/model.pt" \
  --data "$DATA" --task "$TASK" --split test --device cuda \
  > "outputs/${TASK}_finetune/test_predictions.jsonl"
```

输出每个样本的 ID、任务名和预测文本。采用确定性解码，最多生成 256 个 token。推理从 checkpoint 恢复 encoder 配置；阶段 C 从同目录 `llm/` 和 `tokenizer/` 加载，不访问原始 Qwen 路径，可离线迁移。仅对齐模型的推理仍需要原始基座。

**仅 Task 3** 运行数值评测：

```bash
python scripts/evaluate_task3.py \
  --data data/processed/hierrtl.jsonl \
  --predictions outputs/task3_finetune/test_predictions.jsonl \
  --split test \
  > outputs/task3_finetune/test_metrics.json
```

评测报告缺失数、无效 JSON 数、有效率及四项 PPA 的 MAE/RMSE。误差只在有效输出上计算，必须同时报告有效率。Task 1/2 使用下面的文本评测入口；功能正确性仍需人工或额外验证。

### Task 1/2 文本指标

```bash
pip install -e '.[eval]'
python -m nltk.downloader -d data/raw/nltk punkt_tab
export NLTK_DATA="$PWD/data/raw/nltk"

python scripts/evaluate_text.py \
  --data data/processed/deeprtl_matched/both.jsonl \
  --predictions outputs/task1_finetune/test_predictions.jsonl \
  --task task1 --split test \
  --output outputs/task1_finetune/text_metrics.json
```

Task 2 替换上述 task1。默认只计算本地 BLEU-4 与 ROUGE-1/2/L F1，不访问外部模型。

GPT Score 默认读取本机 `.env.gpt-score`（Git 已忽略，权限设为 600），字段是 `GPT_SCORE_API_KEY` 和 `GPT_SCORE_BASE_URL`。本机已配置智增增，SDK base URL 为 `https://api.zhizengzeng.com/v1`，默认裁判模型仍为 `gpt-4o-mini`。环境变量优先于配置文件；可用 `--judge-env-file` 指定其他文件。迁移服务器时单独配置凭据，不随 Git 上传。

只计算 GPT Score 时使用 `--api-metrics gpt_score`，无需 embedding 的凭据。Embedding 仍独立读取 `OPENAI_API_KEY` / `OPENAI_BASE_URL`；同时计算两项时分别配置：

```bash
python scripts/evaluate_text.py \
  --data data/processed/deeprtl_matched/both.jsonl \
  --predictions outputs/task1_finetune/test_predictions.jsonl \
  --task task1 --split test \
  --api-metrics embedding_similarity gpt_score \
  --embedding-model text-embedding-ada-002 \
  --judge-model gpt-4o-mini \
  --output outputs/task1_finetune/text_metrics_all.json
```

此命令会将参考文本与生成文本发送给 API 服务，产生调用费用；不发送 RTL 或图。使用 OpenAI SDK。GPT 裁判使用上述专用配置，embedding 使用 `OPENAI_BASE_URL`；没有任何专用裁判配置时才回退到通用 OpenAI 配置。模型必须是对应服务可用的模型名。Azure deployment 当前没有单独适配。已完成结果按文本、模型、endpoint、prompt 等配置哈希缓存到 `outputs/text_eval_cache/`，重复执行可复用。

| 指标 | 当前口径 |
|---|---|
| BLEU | NLTK word_tokenize，句级 BLEU-4，method1 平滑，取样本均值 |
| ROUGE-1/2/L | rouge-score F1，启用 stemming，取样本均值 |
| Emb. Sim. | 参考与生成文本 embedding 的余弦相似度，默认 ada-002 |
| GPT Score | 默认 gpt-4o-mini，沿用 GenEDA benchmark 的 0–1 功能相似度裁判提示词，temperature=0 |

BLEU/ROUGE/GPT Score 使用 0–1 标度（乘 100 可展示为百分制），余弦值范围为 -1–1。GPT Score 是裁判评价，不是 token 对数似然，也不是形式化正确性证明。模型生成内容可能影响裁判，正式实验应抽查打分。

默认要求预测覆盖所选集合，拒绝未知/重复 ID 和错误 task。`--allow-missing` 可将缺失预测计为空输出；空输出所有启用指标记 0。API 失败或裁判格式无效记 null，不伪造为 0，报告均值同时给出 scored/failed/coverage。未启用的 API 指标不报告。每样本分数存入同名 `.samples.jsonl`，汇总记录算法、模型配置和库版本。

实现参考 GenEDA commit `0a19fde3f1c1e56f49a367bf5f1914de84e1c951` 的 `eval_metrics.py` 与 Task 1/2 benchmark 脚本。官方不同文件混用 ada-002 和 text-embedding-3-large，本项目以 benchmark 默认的 ada-002 为默认值，可通过参数修改。与官方汇总脚本的区别：不筛掉 ROUGE-1 < 0.35 的样本、不逐样本先四舍五入、按 ID 对齐。因此这些是明确记录口径的 GenEDA-style 指标，不声称与论文分数严格可比；数据集也不同。

## 实验记录与当前限制

- 每卡每次处理一张图，使用 AdamW、梯度裁剪 1.0。支持 DDP、BF16 autocast 和梯度累积；参数与优化器状态保留 FP32。未实现优化器状态续训。
- 只在训练结束保存最终模型，不自动选择验证集最佳轮次。示例 3 个 epoch 是起始设置，并未调优。
- `--checkpoint` 用于阶段间初始化；所有阶段需要一致的 encoder 参数。完整实验应记录数据版本、split、随机种子及基座权重版本。
- 稀疏注意力仍需保存节点和边消息。最大图有 66,105 个节点，全量数据峰值显存尚未验证；当前不静默筛掉大图。
- 均值读出未显式保留节点总数，模型也未使用全部电路属性。建议增加无图、随机 encoder、仅对齐和全量微调 等对照，不能仅靠训练 loss 判断电路理解能力。
- 已通过 16 项本地测试、两进程 CPU/Gloo 的 A→B→C 训练回归，以及移走基座目录后的离线推理；测试确认 LLM 各类权重更新且 GNN 不变。分布式回归使用本地随机初始化的小型 Qwen2，尚未在 A100 上执行完整 Qwen2.5/HierRTL 实验，GPU 显存和吞吐仍待实测。

## 代码导航

| 文件 | 功能 |
|---|---|
| `src/circuit_repr/model.py` | Transformer 消息聚合 GNN、MLP、图条件 LLM |
| `src/circuit_repr/pretrain.py` | 自监督扰动与损失 |
| `src/circuit_repr/data.py` | 图加载与任务答案构造 |
| `src/circuit_repr/train.py` / `infer.py` | 训练 / 推理入口 |
| `scripts/prepare_hierrtl.py` | HierRTL 数据清单 |
| `scripts/match_deeprtl.py` | RTL—文本匹配及审计报告 |
| `scripts/evaluate_task3.py` | PPA 生成评测 |

详细字段见 [数据接口](docs/data_contract.md)。开发检查：`python -m unittest discover -s tests`。合成 demo 仅用于早期调试，不属于正式实验流程。

参考：[GenEDA](https://arxiv.org/abs/2504.09485)、[HierRTL](https://huggingface.co/datasets/JieJayZheng/HierRTL)、[DeepRTL](https://github.com/PeterLau61/DeepRTL)。本项目是自定义 baseline；Task 3 为自定义 PPA 任务，不对应 GenEDA 原论文 Task 3。数据保留上游许可和署名要求。
