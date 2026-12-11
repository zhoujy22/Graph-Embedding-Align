# Circuit Representation Learning

面向 GenEDA Task 1（功能描述）与 Task 2（实现细节）的最小研究框架：

`有向电路图 → GNN → 图级均值池化 → MLP → 8 个软前缀 token → 小型 causal LM`

这是自定义 baseline，不是论文 NetTAG encoder 或原论文结果的严格复现。HierRTL 的 RTL 图与 GenEDA 的门级 netlist 输入也有差异。数据卡只声明 PPA/slack 与 region opportunity 标签，尚无 Task 1/2 配对文本；不能直接拿 PPA 标签训练文本生成。

## 环境与数据

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
python scripts/download_hierrtl.py
```

下载脚本锁定 commit 并校验 SHA256。遇到 401 时先确认数据仓库权限，必要时在本机设置 `HF_TOKEN`（不要提交 token）。2026-12-10 已使用授权凭据成功下载两个归档并通过 SHA256 校验，版本为 `6afe80dc232e0c1e480a8cd088d689921302639a`。已解压到 `data/extracted/`。凭据未保存到项目文件。

## 执行流程

```bash
python scripts/make_demo.py
python -m unittest discover -s tests
python -m circuit_repr.train --stage pretrain --data data/processed/demo.jsonl --epochs 1 --output outputs/pretrain
# 以下需先准备真实配对文本；demo 仅供端到端调试
python -m circuit_repr.train --stage align --data data/processed/demo.jsonl --checkpoint outputs/pretrain/model.pt --output outputs/align
python -m circuit_repr.train --stage lora --data data/processed/demo.jsonl --checkpoint outputs/align/model.pt --output outputs/task1 --task task1
python -m circuit_repr.train --stage lora --data data/processed/demo.jsonl --checkpoint outputs/align/model.pt --output outputs/task2 --task task2
```

默认模型为 Qwen/Qwen2.5-0.5B-Instruct，可用 `--model` 指向本地目录，首次训练文本阶段需下载权重。CPU 默认；GPU 使用 `--device cuda`，Apple Silicon 可试 `--device mps`。当前逐图训练，便于调试，尚未做大图采样与吞吐优化。

预训练更新 GNN 与回归头；align 冻结 GNN/LM，仅训练 MLP；lora 冻结 GNN、训练 MLP 与 LM LoRA。提示词与图前缀的 labels 为 -100，仅答案参与 loss。保存 encoder/projector 及 LoRA adapter；checkpoint 是阶段间初始化，不是含优化器状态的断点续训。

训练报告 train/validation loss，test 保留不用。论文级 BLEU、ROUGE、语义相似度、生成评测及对照实验尚未实现。文本推理命令：`python -m circuit_repr.infer --checkpoint outputs/task1/model.pt --adapter outputs/task1/adapter --data data/processed/demo.jsonl --task task1`。建议后续补齐真实数据转换、文本标注及无图对照后再做实验结论。

数据字段见 [docs/data_contract.md](docs/data_contract.md)。核心代码见 `src/circuit_repr/`。

参考：[GenEDA 论文](https://arxiv.org/abs/2504.09485)、[官方实现](https://github.com/hkust-zhiyao/GenEDA)、[HierRTL 数据](https://huggingface.co/datasets/JieJayZheng/HierRTL)。原始 RTL 保留上游署名与许可。

## 本地验证

已在 Python 3.9 / PyTorch 2.8 环境通过图节点重编号不变性、图到语言模型损失反向传播及冻结 LM 梯度测试，并完成合成数据的一轮预训练与 checkpoint 保存。未下载小模型权重，未运行真实数据 LoRA 或论文评测。已安装版本记录在 `requirements-lock.txt`。

## 真实 HierRTL 数据

```bash
python scripts/prepare_hierrtl.py
python -m circuit_repr.train --stage pretrain --data data/processed/hierrtl.jsonl --output outputs/hierrtl
```

已生成全部 22,848 条轻量清单，NPZ 按需加载。沿用上游 train/valid/test（18,270 / 2,272 / 2,306），仅将 valid 名称改为 validation。此划分按上游提供，不保证近似 RTL 变体无泄漏；哈希检查只覆盖完全相同 RTL。PPA 按官方 train-only normalizer 做 log / signed-log1p 与标准化。

当前 baseline 使用 50 维节点类型 one-hot + 寄存器标记，共 51 维；保留原图 edge_index。暂未使用 edge_role、edge_width、常量连接或 cone 层次关系，因此不是完整 HierRTL 编码器。region_ranking 已下载解压，尚未接入训练；slack 节点头也尚未实现。

真实图与 RTL/source map 路径保存在 `data/processed/hierrtl.jsonl`。这些路径为本机绝对路径，迁移后重新运行 prepare。Task 1/2 仍需按 id 补充真实配对文本，不能把 top 名称或 PPA 当作文本答案。
