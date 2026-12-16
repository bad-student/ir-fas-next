# IRCompactMILNet v3 架构与训练设计说明

## 设计哲学：极简、正交、零冗余、端侧亚毫秒静态 INT8 友好

`IRCompactMILNet` v3（对应消融 C 定版配置 [configs/specgeo_default.json](../configs/specgeo_default.json)）保留纯 CNN 极简主干（无 FFT、无 Haar、无 MHSA、无 FPN-Lite、无 SSDG），围绕近红外活体检测的真实瓶颈形成 4 项正交机制：

1. **早期 `RepCDC2d` + 纯 `ReLU6 / Hardsigmoid` 主干（部署参数 `1.170M`，`159.5M MACs`）**：
   - Stem、Stage 1、Stage 2 前两块（`stage2[0..1]`）使用可重参数化中心差分卷积 `RepCDC2d`，导出前代数折叠为标准 `nn.Conv2d`（重参数化误差 `< 3e-7`，零额外 FLOPs）。
   - Stage 3（`8×8`）采用 4 层 `5×5` 大核深度卷积，以纯 CNN 算子获得近似全脸感受野，规避自注意力在静态 INT8 下的量化风险。
2. **解耦的 `16×16` 真局部 `PatchMILHead`（克制平面/弯曲挖孔攻击 `01_e_s / 02_e_b`）**：
   - 开启 `local_mil_decoupled=true`：移除 `stage1[2]` 的全局 SE，并将 `PatchMILHead` 接点前移至 `stage2[1]` 之后（`stage2[2..3]` 的全局 SE 之前）。
   - 局部头上溯路径含 **0 个全局 SE**，感受野严格锁死在 `51×51` 局部微纹理（单测验证跨象限像素扰动泄漏严格为 `0.0`），以 `0.5 × GlobalMaxPool + 0.5 × GlobalAvgPool` 聚合，避免被弯曲纸的整脸 3D 轮廓欺骗。
   - 全局分支照旧走完 `stage2[2..3](2×SE) → stage3(5×5大核 + 2×SE) → GAP⊕GMP`，最终按 `Global + 0.35 × MIL` 融合。
3. **对称无捷径数据合成 + 干净 `patch_valid` 监督**：
   - **高仿弯曲挖孔合成**：对 CeFA 完整弯曲纸（`print_curved`）采用同域真脸配对、窄眼缝/眼鼻挖孔、眼周环带局部亮度匹配、柱面几何弯曲与耦合朗伯明暗衰减。
   - **正负对称 `Real-on-Real` 贴眼（15%）**：对真脸执行完全相同的同域贴眼管线（标签仍为 `0`、`patch_mask=0`），彻底堵死网络靠“寻找合成接缝”作弊的捷径。
   - **对称域桥接**：在 CeFA 真/假样本上以相同概率叠加 SURF 椭圆黑边（45%）与低清降采样退化（25%），配合训练期 `IRMixStyle`（推理零开销）抹平 CeFA ↔ SURF 传感器域鸿沟。
   - **干净 `patch_valid` 掩码**：自动屏蔽纯黑背景角落及 SURF 已带鼻/嘴挖孔的训练攻击（`04_en_b / 05_enm_s / 06_enm_b`，仅保留 `loss_cls + loss_bag`），消除局部头脏标签污染。
4. **低平滑目标 + 尾层 FP32 静态 INT8 导出**：
   - 极简 2 项损失：`Cls CE (label_smoothing=0.002)` + `0.5 × (Masked Patch BCE + Bag BCE, bce_smoothing=0.01)`，解除高分区 `0.95` 天花板拥挤。
   - 静态 INT8 量化（`QDQ + Percentile + Per-Channel`）通过 `collect_output_head_nodes()` 自动排除末尾 14 个输出/融合节点（仅占 `0.01%` 计算量，保留 FP32），在体积略减（`1.38 MB`）、CPU 延迟破 1 ms（`0.98 ms/img`）的前提下彻底消除高阈值区量化同分平局。
