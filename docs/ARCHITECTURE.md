# IRCompactMILNet 架构设计说明

## 设计哲学：极简、正交、零冗余、100% 纯 CNN 静态 INT8 友好

针对上代 `ir-fas-cefa` 暴露的两大真实瓶颈（未见眼部挖孔 `01_e_s` 24.7% 与 CeFA↔SURF 6× 真人 BPCER 域鸿沟），本架构只保留 **3 个正交且高性价比的核心机制**，剔除所有重叠模块（无 FFT、无 Haar、无 MHSA、无 FPN-Lite、无 SSDG）：

1. **早期单层 `RepCDC2d` + 纯 `ReLU6 / Hardsigmoid` 主干**：
   - Stem 与 Stage 1/2 采用可重参数化中心差分卷积 `RepCDC2d`，导出前折叠为标准 `nn.Conv2d`（零额外 FLOPs）。
   - Stage 3（`8×8`）采用 `5×5` 大核深度卷积，用纯 CNN 算子获得近似全脸感受野，避免自注意力在静态 INT8 下的量化风险。
2. **推理期常驻的 `8×8` 非对称 `PatchMILHead`（克制局部挖孔）**：
   - 直接在 `Stage 3 (160×8×8)` 输出逐块假脸图 `S`，以 `0.6 × GlobalMaxPool(S) + 0.4 × GlobalAvgPool(S)` 与全局分支（`GAP+GMP`）融合。
   - 配合在线眼部/眼鼻挖孔合成与像素级 `8×8` 空间掩码监督，确保任意局部假脸块都能触发报警。
3. **零部署开销跨域对齐（克制 CeFA↔SURF 域偏移）**：
   - Stage 1/2 尾部接训练期 `IRMixStyle`（推理期恒等，0 开销）。
   - 训练期对 CeFA 样本随机施加 SURF 椭圆黑边掩码，彻底切断「黑边 = SURF 攻击」的数据集快捷键。

## 损失函数（极简 2 项）

- `Cls Loss`：带标签平滑与 `spoof_class_weight` 的交叉熵（`lambda_cls = 1.0`）。
- `MIL Loss`：`0.5 × Patch_BCE(8×8 mask) + 0.5 × Bag_BCE(label)`（`lambda_mil = 0.5`）。
