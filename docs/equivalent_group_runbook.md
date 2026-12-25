# Cone token alignment 与等价组排序操作手册

## 当前数据是否可用

当前 [Incremental-RTLOpt](https://huggingface.co/datasets/Zhouxxing22/Incremental-RTLOpt) 已按 family 划分为 **240 个训练组 / 60 个验证组**：共 1,078 条有效变体记录（训练 862、验证 216），没有 test 集。13 条不属于有效排序组的记录独立归档。固定划分记录在数据集的 split_manifest.json；导入时原样保留，不再次随机划分。report 的 362 是源运行设计数，不是有效排序设计数。

数据适合训练流程及初步实验；已有 validation，用于模型选择和开发评测；没有独立 test，不能把 validation 结果当作最终无偏测试结果。PPA 容差文件虽有 reviewed=true，说明文字仍声明是 placeholder，不能据此声称经过噪声校准。面积、功耗、整设计 slack 完全相同的组分别有 70、30、32 个。相等标签可学习并列，但不提供严格优劣监督。

## 表示、缓存和训练

每个寄存器的 fan-in cone、每个输出端口的 fan-in cone 各产生一个连续 token。遍历包括数据和控制输入，排除寄存器时钟输入，遇上游寄存器或主输入停止。反馈寄存器的旧 Q 用独立边界节点表示，避免沿反馈边穿透到前一周期。共享组合逻辑允许出现在多个 cone 中，**不是不重叠的图分区**。

每个 cone 的 51 维节点特征输入冻结 GNN，经局部均值读出得到 768 维表示；可训练 MLP 投影为一个 Qwen embedding。整个设计具有可变数量的 cone token，不再先池化整设计再扩成固定 8 个 token。

```text
<circuit>
[cone C0 embedding] [cone C1 embedding] ... [cone Cn embedding]
</circuit>
Cone tokens are ordered C0, C1, ...
Connectivity: C1 sources=[C0,I0], C2 sources=[C1], ...
Local structure: node types, parameters, port widths/constants, pin connections
Task: describe functionality / implementation
```

连接及局部结构来自网表；不提供物理测量结果、参考描述、排序标签或原始设计 ID。数值位宽/signedness/常量等现阶段作为文本结构上下文进入 LLM，尚未增加到预训练 GNN 的 51 维特征中。因此当前是 **cone embeddings + 结构文本** 的模型，不能将全部收益归因于 GNN token；后续需要结构文本消融。

缓存仅保存冻结 GNN 的输出，按包含局部节点、边、参数、位连接的内容摘要索引。每个模型实例独立的 CPU LRU，容量 8,192；不跨 encoder 权重或进程复用。projector/LLM 正在训练，输出不能缓存。当前加载模型后不修改 encoder 权重；若手动替换 encoder，必须清空缓存。

重算所有内容改变的 cone：有重叠逻辑时可能不止一个。文本或连接改变后 LLM 仍需重新前向，**不是复用完整 LLM KV cache**。节点重编号可能造成保守的缓存 miss，不会据“同名寄存器”盲目命中。真实下载的首组 baseline/master_state_1 样本各 9 个 cone，其中 8 个内容摘要一致；这不是全数据复用率。

组内每个变体独立生成 function 和 implementation。所有 function 使用相同参考标签，另加组内功能表示一致性约束；不再通过复制一份生成结果强行保证功能文字相同。实现差异通过变体各自标注学习。共享参考不等于推理必然输出一致，需要评测。

联合损失：

```text
mean CE(function_i) + mean CE(implementation_i)
+ consistency_weight × 改写寄存器 cone 功能向量的平均余弦距离
+ rank_weight × 全组 ListNet KL（三指标均值）
```

阶段 B 默认使用 `--consistency-mode local`。按同一设计的寄存器端点对齐，在各端点按 cone 指纹去重，只计算至少有两种局部实现的寄存器。先对该端点所有不同实现对求平均余弦距离，再对变化端点取平均。没有变化的组贡献零，日志 `validation_changed_registers` 为每个验证组平均变化端点数。指纹反映数组内容，不能证明结构非同构。旧数据通过 graph.npz 旁的原始 Yosys JSON 恢复端点，要求改写保留寄存器身份。阶段 C 默认继承 B 的模式，旧 checkpoint 继承 global。复现旧实验可显式指定 `--consistency-mode global`。不同模式的总损失不宜直接比较。

排序头从各变体最后一个 prompt token 的 LLM 隐藏状态输出三个分数，分别排序面积、功耗和整设计 setup slack；分数越高越优。因果位置在答案之前，不能读取实现参考答案。面积/功耗越小越优、slack 越大越优。局部 cone slack 因终点不同不跨 cone 比较。每个训练样本仍是完整等价组。

## 服务器运行

在 Graph-Embedding-Align 的训练虚拟环境中执行，不使用 ORFS 容器 Python。

```bash
cd ~/workspace/Graph-Embedding-Align
source .venv/bin/activate
python -m pip install -e '.[eval]'
hf download Zhouxxing22/Incremental-RTLOpt --repo-type dataset \
  --revision 108de36b000ffa5f4658a5a3a27fea109f2b102f \
  --local-dir data/raw/Incremental-RTLOpt

python scripts/import_equivalent_dataset.py \
  --export data/raw/Incremental-RTLOpt \
  --pretrain-vocabulary data/extracted/ppa_slack/vocabulary.json \
  --out data/processed/incremental_cones_split_v1
```

不要传 `--validation-families` / `--test-families`，否则已划分数据会被拒绝再次划分。导入器会保留并核对源 split_manifest，记录 mode=preserved。预期 report.json 为 train: 240 组、862 条记录；validation: 60 组、216 条记录；test: 0。使用新的输出目录，避免混入之前的 all-train 导入结果。

划分避免同一设计的变体跨 split，但输入 family 基于源设计哈希，并不自动识别近重复 RTL 家族。严格泛化实验还需审核近重复以及 HierRTL GNN 预训练是否见过下游 holdout。

导入要求词表逐项相同，并读取每个变体 `design_yosys_netlist.json`，合并读取 `train/` 与 `validation/` 的 records/ranking_groups 表并校验目录与 split 字段一致，输出 cones/*.json、groups.jsonl、text.jsonl 和 split_manifest.json。不要只下载 graph.npz。原始图路径相对 manifest 保留，迁移需保留目录关系或重新导入。

### 显存与输入模式

训练只对答案位置按最多 128 个 token 分块计算交叉熵。开启 `--gradient-checkpointing` 时，反向传播按变体和任务重算 Qwen 前向，冻结 Qwen 的阶段 B 也生效。这样保留完整组的联合损失，以额外计算换取显存。

40 GB 显卡可在阶段 B 加 `--connectivity-only`，保留全部 cone token 和来源列表，省去逐节点 JSON。此模式不再通过文本提供位宽、常量和端口细节，属于不同输入配置。阶段 C 和推理会从 checkpoint 继承该设置。原有数据无需重新导入。

### B：先完成 alignment

冻结 GNN 和整个 Qwen，训练功能/实现分支、共享 projector；此命令暂不使用未校准的 PPA 排序监督。

```bash
MODEL=data/models/Qwen2.5-0.5B-Instruct
DATA=data/processed/incremental_cones_split_v1/groups.jsonl
mkdir -p outputs/cone_align
set -o pipefail

torchrun --standalone --nproc_per_node=2 -m circuit_repr.train_group \
  --stage align --data "$DATA" \
  --checkpoint outputs/ssl_pretrain/model.pt \
  --model "$MODEL" --output outputs/cone_align \
  --device cuda --precision bf16 --epochs 10 --lr 1e-4 \
  --max-length 16384 --grad-accum-steps 1 \
  --consistency-weight 0.1 --rank-weight 0 \
  --gradient-checkpointing \
  2>&1 | tee outputs/cone_align/train.log
```

现有 SSL GNN checkpoint 可初始化；它在整图预训练、在独立 cone 推理，存在分布迁移，效果需验证。旧固定 8-token 的 alignment checkpoint 不兼容，必须重新对齐。每个进程一个完整等价组；不能保证双 A100 足以容纳所有大组。完整结构文本可能较长，超出 max-length 明确报错，不静默截断 cone。可先统计样本长度，再选择更高上下文或进一步压缩结构文本。

rank-weight=0 时排序头没有有效监督，其输出不能作为已训练排序结果。调参应使用 validation；保存最低 validation 联合损失的模型，记录各分量。10 epoch 是起始配置，不是最优结论。当前没有优化器断点恢复，重跑用新的输出目录。

### C：全量微调与排序（容差校准后）

校准后重新导入生成新的目标名次，保留数据集既有 split_manifest 划分，不重新随机划分。

```bash
mkdir -p outputs/cone_finetune

torchrun --standalone --nproc_per_node=2 -m circuit_repr.train_group \
  --stage finetune --data "$DATA" \
  --checkpoint outputs/cone_align/model.pt \
  --model "$MODEL" --output outputs/cone_finetune \
  --device cuda --precision bf16 --epochs 2 --lr 1e-5 --alignment-lr 2e-5 --ranking-lr 1e-4 \
  --max-length 16384 --gradient-checkpointing \
  --consistency-weight 0.1 --rank-weight 1 \
  2>&1 | tee outputs/cone_finetune/train.log
```

阶段 C 的 AdamW 使用三组固定学习率。默认 Qwen 使用 `--lr`，两个表征 MLP 和 projector 使用其 2 倍，排序头使用其 10 倍。可用 `--alignment-lr` 和 `--ranking-lr` 分别指定绝对值。旧命令只传 `--lr` 也会启用分组，复现旧实验时请显式将三项设为相同值。实际值记录在启动日志和 checkpoint 的 `config.learning_rates`。阶段 B 仍使用单一学习率。

整个 LLM 全量更新，GNN 保持冻结；不使用 LoRA。也可将 B 阶段 rank-weight 设为 1 做探索性联合 alignment，但应注明容差未经校准。

## 推理与评测

```bash
RUN=outputs/cone_finetune
CUDA_VISIBLE_DEVICES=1 python -m circuit_repr.infer_group \
  --checkpoint "$RUN/model.pt" --data "$DATA" --split validation \
  --device cuda --max-length 16384 \
  --output "$RUN/validation_group_predictions.jsonl"

python scripts/evaluate_group.py \
  --data "$DATA" --predictions "$RUN/validation_group_predictions.jsonl" \
  --split validation --output "$RUN/group_metrics.json" --text-output-dir "$RUN"

export NLTK_DATA="$PWD/data/raw/nltk"
for TASK in task1 task2; do
  python scripts/evaluate_text.py \
    --data data/processed/incremental_cones_split_v1/text.jsonl \
    --predictions "$RUN/${TASK}_predictions.jsonl" \
    --task "$TASK" --split validation --output "$RUN/${TASK}_metrics.json"
done
```

排序输出全部变体的并列层列表。测量容差使用 complete-link 生成层；预测的 --tie-threshold 在模型分数空间，默认 0，只能在 validation 上调节。指标是整组完全正确率、组平均关系准确率及严格优劣准确率；缺失预测计错。文本复用 BLEU/ROUGE；GPT score/embedding similarity 可按原有入口配置。

此版本已进行离线小模型回归和真实图样本的 cone 提取核验；未在用户 GPU 上运行完整 alignment，不能报告实际训练效果或全量缓存命中率。

## 阶段 B 的 cone 表征评测

用 `find outputs -name model.pt` 确认路径，按实际目录修改以下示例。脚本读取 checkpoint 中的 GNN 和两个 MLP，无需加载 Qwen。

```bash
python -u scripts/evaluate_cones.py \
  --data data/processed/incremental_cones_split_v1/groups.jsonl \
  --split validation --device cpu \
  --checkpoints outputs/cone_align_v2/model.pt outputs/cone_align_local/model.pt outputs/cone_align_local_w1/model.pt \
  --output outputs/cone_eval/metrics.json
```

只评测发生变化的寄存器端点，按 cone key 去重。每个查询的正例是同组同端点的其他实现，干扰项来自其他设计家族，未验证功能是否不同。先对查询平均，再按端点、设计逐级平均。余弦相似度差值 gap 等于 positive 减 cross_family。hit@k 表示前 k 个结果中至少有一个正例的概率，并列时按随机顺序取期望。random@k 是在相同候选池随机检索的期望。比较 function 与 gnn 的 gap 和 hit@1，并同时检查 implementation 分支和 Task 2 投影前的 f+s。该评测不衡量文本质量或 PPA 排序准确率。

### 阶段 B 的同设计对比实验

沿用阶段 B 的 SSL 初始化和原实验的提示模式、学习率、梯度累积步数。为新实验指定独立输出目录，并在训练命令中加上以下参数。

```bash
--consistency-mode local --consistency-weight 1.0 --rank-weight 0 \
--contrastive-weight 0.1 --temperature 0.07
```

每组独立计算多正样本监督对比损失。仅用发生改写的寄存器作为锚点，按 cone key 去重，同一寄存器其余实现为正样本。同组其他寄存器提供候选负样本，排除与该寄存器任一版本相同的 key。不同寄存器仍可能功能相同，属于弱监督。输出端口不参与。先对每个锚点的正样本平均负对数概率，再对锚点、有效寄存器逐级平均。只作用于 function 分支，无需跨卡交换向量。没有可用对照的组贡献零对比损失。默认权重为 0，阶段 C 若要继续使用需显式传参。

观察 train_contrastive_coverage 和 validation_contrastive_coverage（有有效对比的组占比），validation_contrastive_loss（含跳过组的原始均值），以及 validation_within_design_margin（仅有效组，最近正例余弦减最近候选负例余弦）。多正样本损失下界随正例数变化，比较不同权重时请分别查看文本和检索指标。在 evaluate_cones.py 命令中加 --within-design 可对新旧 checkpoint 同时评估该间隔和覆盖组数。
