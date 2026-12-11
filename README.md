# Graph Embedding Align

使用电路图训练表征，再将图表征对齐到小型语言模型，完成电路功能描述、实现说明和 PPA 预测。

**运行顺序：准备数据 → 自监督预训练 GNN → 为每个任务训练 MLP → LoRA 微调 → 测试集推理。** 三个任务共享 GNN 初始化，分别训练自己的 MLP 与 LoRA，目前不做联合多任务训练。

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
| C：`lora` | 根据图生成任务答案 | MLP、LoRA | GNN、LLM 原始参数 |

阶段 A 不使用 PPA 或文本标签。默认遮蔽 15% 节点的全部特征、移除 15% 唯一有向边，损失为节点交叉熵与边二分类损失之和。移除边不参与消息传递，负边来自原图不存在的连接。验证使用固定扰动种子。

阶段 B/C 只对答案 token 计算交叉熵。GNN 保持冻结并关闭 dropout；LoRA 作用于 Qwen 的 `q_proj/v_proj`，rank=8、alpha=16。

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
mkdir -p "outputs/${TASK}_align" "outputs/${TASK}_lora"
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

确认对齐完成、生成 checkpoint 后，再训练 LoRA：

```bash
python -m circuit_repr.train \
  --stage lora --task "$TASK" --data "$DATA" \
  --checkpoint "outputs/${TASK}_align/model.pt" \
  --model "$MODEL" --hidden 768 --gnn-layers 4 --heads 12 --dropout 0.1 \
  --device cuda --seed 42 --epochs 3 --lr 1e-4 \
  --output "outputs/${TASK}_lora" \
  > "outputs/${TASK}_lora/train.log" 2>&1
```

阶段 B/C 使用同一模型和 encoder 配置。`MODEL` 可设置为服务器本地 Qwen 权重目录。每个任务必须使用自己的 align checkpoint。最终输出包括 `model.pt`、`adapter/`、`tokenizer/`，基座权重不包含在 checkpoint 中。

Task 3 通过 LLM 生成原始单位的 `area_um2`、`power_mw`、`wns_ns`、`tns_ns`，没有额外 PPA 回归头，也不将标签数值放入输入。预测对应 HierRTL 的实现条件，不适用于任意工艺或约束。

## 5. 测试集推理与评测

沿用上一步的 `TASK`、`DATA` 变量：

```bash
python -m circuit_repr.infer \
  --checkpoint "outputs/${TASK}_lora/model.pt" \
  --adapter "outputs/${TASK}_lora/adapter" \
  --data "$DATA" --task "$TASK" --split test --device cuda \
  > "outputs/${TASK}_lora/test_predictions.jsonl"
```

输出每个样本的 ID、任务名和预测文本。采用确定性解码，最多生成 256 个 token。推理从 checkpoint 恢复 encoder 配置，仍需要访问训练时指定的基座名称或路径。

**仅 Task 3** 运行数值评测：

```bash
python scripts/evaluate_task3.py \
  --data data/processed/hierrtl.jsonl \
  --predictions outputs/task3_lora/test_predictions.jsonl \
  --split test \
  > outputs/task3_lora/test_metrics.json
```

评测报告缺失数、无效 JSON 数、有效率及四项 PPA 的 MAE/RMSE。误差只在有效输出上计算，必须同时报告有效率。Task 1/2 的 BLEU、ROUGE 和功能正确性评测尚未实现。

## 实验记录与当前限制

- 默认逐图更新（batch size=1）、AdamW、梯度裁剪 1.0；未实现混合精度、分布式训练或优化器状态续训。
- 只在训练结束保存最终模型，不自动选择验证集最佳轮次。示例 3 个 epoch 是起始设置，并未调优。
- `--checkpoint` 用于阶段间初始化；所有阶段需要一致的 encoder 参数。完整实验应记录数据版本、split、随机种子及基座权重版本。
- 稀疏注意力仍需保存节点和边消息。最大图有 66,105 个节点，全量数据峰值显存尚未验证；当前不静默筛掉大图。
- 均值读出未显式保留节点总数，模型也未使用全部电路属性。建议增加无图、随机 encoder、仅对齐和 LoRA 等对照，不能仅靠训练 loss 判断电路理解能力。
- 已验证模型测试、真实图小子集自监督训练及文本匹配；尚未执行全量 GNN 训练或实际 Qwen 微调。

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
