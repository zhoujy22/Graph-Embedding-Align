# 统一数据接口

每行一个 JSON 对象，包含：

- `id`: 样本唯一标识。
- `design_group`: 原始设计/项目族；所有变体、区域必须使用相同组名，避免跨集合泄漏。按组 SHA256 固定划分为 80/10/10。
- `x`: N×F 数值节点特征，所有样本 F 相同。禁止把目标值放入特征。
- `edge_index`: [源节点列表, 目标节点列表]，节点编号从 0 开始。无边用 `[[],[]]`。
- `targets`: 历史兼容的标准化 PPA 列表，当前训练不使用。
- `raw_targets`: Task 3 必需，依次为 area_um2、power_mw、wns_ns、tns_ns 四个有限数值。由此自动生成 JSON 答案，不需要 task3 文本字段。
- `vocabulary_size`: 自监督预训练必需。节点特征必须是类型 one-hot + 一列寄存器标记；预训练不读取任何 PPA 标签。
- `task1` / `task2`: 经审核、与本图配对的真实功能描述 / 实现说明，仅对应文本微调阶段必需。

已验证的 HierRTL 适配使用另一种轻量记录：`graph_path` 替代内嵌 x/edge_index，另存 `vocabulary_size=50`、`input_dim=51`、官方 `split`、RTL/source map 路径。graph() 用 allow_pickle=False 读取 NPZ，从 node_token_id 与 node_is_register 构建特征，直接沿用 edge_index，不添加反向边（encoder 内部分别聚合两个方向）。

设计组采用 rtl_sha256，仅能识别完全相同文件，不能证明设计族去重。官方划分优先于哈希划分。PPA 顺序是 area_um2、power_mw、wns_ns、tns_ns，转换与训练集统计量保存到清单同名 .normalizer.json。原图的其他边属性、常量与 cone 字段仍保留在 NPZ，但当前 baseline 未消费。

目前 demo 仅用于检查执行链路，不具有电路功能语义，不用于论文评测。
