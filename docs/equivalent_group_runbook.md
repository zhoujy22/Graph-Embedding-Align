# Cone token alignment 与等价组排序操作手册

## 当前数据是否可用

核对 [Incremental-RTLOpt](https://huggingface.co/datasets/Zhouxxing22/Incremental-RTLOpt) 的公开索引：1,091 条记录、300 个有效排序组（每组 2–6 个变体），全部为 train。records 涉及 313 个原始设计，但只有 300 个 family 出现在 ranking_groups；导入仅保留有效组成员。report 的 362 是源运行设计数，不是有效排序设计数。

数据适合训练流程及初步实验；没有现成独立验证/测试集。PPA 容差文件虽有 reviewed=true，说明文字仍声明是 placeholder，不能据此声称经过噪声校准。面积、功耗、整设计 slack 完全相同的组分别有 70、30、32 个。相等标签可学习并列，但不提供严格优劣监督。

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
+ consistency_weight × 功能分支池化向量的组内一致性
+ rank_weight × 全组 ListNet KL（三指标均值）
```

排序头从各变体最后一个 prompt token 的 LLM 隐藏状态输出三个分数，分别排序面积、功耗和整设计 setup slack；分数越高越优。因果位置在答案之前，不能读取实现参考答案。面积/功耗越小越优、slack 越大越优。局部 cone slack 因终点不同不跨 cone 比较。每个训练样本仍是完整等价组。

## 服务器运行

在 Graph-Embedding-Align 的训练虚拟环境中执行，不使用 ORFS 容器 Python。

```bash
cd ~/workspace/Graph-Embedding-Align
source .venv/bin/activate
python -m pip install -e '.[eval]'
hf download Zhouxxing22/Incremental-RTLOpt --repo-type dataset \
  --local-dir data/raw/Incremental-RTLOpt

python scripts/import_equivalent_dataset.py \
  --export data/raw/Incremental-RTLOpt \
  --pretrain-vocabulary data/extracted/ppa_slack/vocabulary.json \
  --validation-families 30 --test-families 30 --split-seed 42 \
  --out data/processed/incremental_cones_v1
```

显式重划分只允许 all-train 导出，按 family 分组固定随机划分并写入 split_manifest.json；若这 300 个有效 family 保持不变，将得到 240/30/30 个 family。这避免同一设计的变体跨 split，但输入 family 目前基于源设计哈希，并不自动识别近重复 RTL 家族。严格泛化实验还需审核近重复以及 HierRTL GNN 预训练是否见过下游 holdout。

导入要求词表逐项相同，并读取每个变体 `design_yosys_netlist.json`，输出 cones/*.json、groups.jsonl、text.jsonl 和 split_manifest.json。不要只下载 graph.npz。原始图路径相对 manifest 保留，迁移需保留目录关系或重新导入。

### B：先完成 alignment

冻结 GNN 和整个 Qwen，训练功能/实现分支、共享 projector；此命令暂不使用未校准的 PPA 排序监督。

```bash
MODEL=data/models/Qwen2.5-0.5B-Instruct
DATA=data/processed/incremental_cones_v1/groups.jsonl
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

校准后重新导入生成新的目标名次，保持同一 split_manifest 对应的划分；修改导出集合会影响按数量重划分结果，需核对。

```bash
mkdir -p outputs/cone_finetune

torchrun --standalone --nproc_per_node=2 -m circuit_repr.train_group \
  --stage finetune --data "$DATA" \
  --checkpoint outputs/cone_align/model.pt \
  --model "$MODEL" --output outputs/cone_finetune \
  --device cuda --precision bf16 --epochs 2 --lr 1e-5 \
  --max-length 16384 --gradient-checkpointing \
  --consistency-weight 0.1 --rank-weight 1 \
  2>&1 | tee outputs/cone_finetune/train.log
```

整个 LLM 全量更新，GNN 保持冻结；不使用 LoRA。也可将 B 阶段 rank-weight 设为 1 做探索性联合 alignment，但应注明容差未经校准。

## 推理与评测

```bash
RUN=outputs/cone_finetune
CUDA_VISIBLE_DEVICES=1 python -m circuit_repr.infer_group \
  --checkpoint "$RUN/model.pt" --data "$DATA" --split test \
  --device cuda --max-length 16384 \
  --output "$RUN/test_group_predictions.jsonl"

python scripts/evaluate_group.py \
  --data "$DATA" --predictions "$RUN/test_group_predictions.jsonl" \
  --split test --output "$RUN/group_metrics.json" --text-output-dir "$RUN"

export NLTK_DATA="$PWD/data/raw/nltk"
for TASK in task1 task2; do
  python scripts/evaluate_text.py \
    --data data/processed/incremental_cones_v1/text.jsonl \
    --predictions "$RUN/${TASK}_predictions.jsonl" \
    --task "$TASK" --split test --output "$RUN/${TASK}_metrics.json"
done
```

排序输出全部变体的并列层列表。测量容差使用 complete-link 生成层；预测的 --tie-threshold 在模型分数空间，默认 0，只能在 validation 上调节。指标是整组完全正确率、组平均关系准确率及严格优劣准确率；缺失预测计错。文本复用 BLEU/ROUGE；GPT score/embedding similarity 可按原有入口配置。

此版本已进行离线小模型回归和真实图样本的 cone 提取核验；未在用户 GPU 上运行完整 alignment，不能报告实际训练效果或全量缓存命中率。
