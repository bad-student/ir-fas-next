# IR-FAS-Next（`IRCompactMILNet`）：极简纯 CNN 边缘红外活体检测

位于 `ir-fas-cefa` 同级目录的精简重构版单模态近红外（IR）活体检测工程，软链接复用同一套 **CASIA-SURF CeFA + CASIA-SURF** 数据集与统一零泄漏协议（`stage_a_{train,val,final_test}`）。

核心架构仅保留 3 个正交且直击痛点的设计（详见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)）：
- **纯 CNN + 早期 `RepCDC2d` + Stage 3 `5×5` 大核 DW**：全 `Conv + BN + ReLU6 + Hardsigmoid`，导出折叠为纯标准卷积，静态 INT8 零警告。
- **推理期常驻 `8×8 PatchMILHead`**：`0.6 × MaxPool + 0.4 × AvgPool` 非对称聚合 + 在线挖孔掩码合成，专治 `01_e_s / 02_e_b` 局部挖孔攻击。
- **`IRMixStyle` + CeFA 随机黑边掩码增强**：推理零开销，消除 CeFA ↔ SURF 6× 真人 BPCER 域鸿沟。

## 快速开始

```bash
# 1. 单元测试（含重参数化等价性与 FP32/INT8 ONNX 验证）
python -m unittest discover -s tests -v

# 2. 统一协议训练（CeFA + SURF）
python scripts/train.py \
  --config configs/specgeo_default.json \
  --data-root ./datasets \
  --train-protocol ./protocols/stage_a_train.txt \
  --val-protocol ./protocols/stage_a_val.txt \
  --output-dir ./output/compact_mil_v1 \
  --amp --balanced-sampler

# 3. 重参数化导出 FP32 & 静态 INT8 ONNX
python scripts/export_onnx_int8.py \
  --checkpoint ./output/compact_mil_v1/checkpoint_best.pth \
  --output-onnx ./models/ir_compact_fp32.onnx \
  --output-int8 ./models/ir_compact_int8.onnx \
  --quant-mode static \
  --calib-protocol ./protocols/stage_a_val.txt \
  --data-root ./datasets

# 4. 最终测试集 ISO/IEC 30107-3 + 分域 BPCER 评测
python scripts/evaluate.py \
  --data-root ./datasets \
  --protocol ./protocols/stage_a_final_test.txt \
  --onnx-fp32 ./models/ir_compact_fp32.onnx \
  --onnx-int8 ./models/ir_compact_int8.onnx \
  --output-json ./output/compact_mil_v1/eval_final_test.json
```
