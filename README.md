# IR-FAS-Next（`IRCompactMILNet` v3）：亚毫秒级纯 CNN 边缘红外活体检测

基于 **CASIA-SURF CeFA + CASIA-SURF** 统一零受试者泄漏协议（训练 `289,975` / 验证 `8,352` / 最终测试 `15,619`）的单模态近红外（IR `1×128×128`）活体检测工程。

核心架构与训练设计详见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)：
- **极简纯 CNN 主干（`1.170M` 参数、`159.5M MACs`）**：早期 `RepCDC2d`（部署前代数折叠为标准 `Conv2d`）+ Stage 3 `5×5` 大核 DW + `ReLU6 / Hardsigmoid-SE`，静态 INT8 仅 **`1.38 MB`**、CPU 单帧 **`0.98 ms`**。
- **解耦局部 `16×16 PatchMILHead`**：挂载在 `Stage 2[1]` 纯 `RepCDC` 局部微纹理层（上游 0 个全局 SE、严格局部感受野 `51×51`），与全局 `Stage 3` 3D 语义头按 `Global + 0.35×MIL` 互补融合。
- **对称无捷径数据 + 尾层 FP32 静态 INT8**：同域弯曲挖孔合成 + 正负对称 `Real-on-Real` 贴眼 + `patch_valid` 脏标签屏蔽 + 低平滑目标（`ls=0.002, bce=0.01`）+ 静态 INT8 自动保护末尾 14 个输出/融合节点为 FP32。

## 最终测试集成绩单（`stage_a_final_test`，15,619 样本，静态 INT8）

| 指标 | v2 基线 | 消融 A（+数据/掩码） | 消融 B（+低平滑/尾层FP32） | **v3 / 消融 C（+局部头解耦）** | `v2 → v3` 提升 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ROC-AUC** | 0.9931 | 0.9940 | 0.9971 | **0.9976** | **排序错误率降 65%** |
| **PR-AUC** | 0.9553 | — | 0.9879 | **0.9888** | **+0.0335** |
| **EER** | 1.95% | 1.84% | 1.66% | **1.55%** | **相对降 20.5%** |
| **`TPR@FAR=1e-2`** | 73.72% | — | 96.69% | **97.06%** | **+23.34%** |
| **`@BPCER=1%` (`02_e_b` / `01_e_s` / `03_en_s`)** | 50.0% / 25.4% / 7.9% | — | 28.1% / 20.4% / 5.2% | **20.0% / 16.9% / 2.0%** | **`02_e_b` 直降 30%** |
| **`@BPCER=5%` (`02_e_b` / `01_e_s` / `03_en_s`)** | 18.7% / 9.7% / 2.5% | — | 9.1% / 7.2% / 1.2% | **6.7% / 7.3% / 0.7%** | **`02_e_b` 反超平面纸** |
| **`@BPCER=10%` (`02_e_b` / `01_e_s` / `03_en_s`)** | 15.2% / 8.0% / 2.3% | — | 7.6% / 5.2% / 0.8% | **4.2% / 4.8% / 0.3%** | **全攻击 < 5%** |
| **`mask_3d` / `print_curved` / `replay_screen`** | 0.00% | 0.00% | 0.00% | **全 0.00%** | 零漏检 |
| **默认阈值 `BPCER`（CeFA / SURF）** | 2.06% (2.1/1.7) | 2.50% (2.7/1.7) | 2.28% (2.4/1.5) | **1.64% (1.77/1.00)** | 更低且跨域齐平 |
| **INT8 体积 / CPU 耗时** | 1.41 MB / 1.08 ms | 1.41 MB / 1.13 ms | 1.40 MB / 1.12 ms | **1.38 MB / 0.98 ms** | **更小更快，破 1 ms** |

*(消融实验配置完整保留于 `configs/ablation_{a,b,c}.json`，默认配置 `configs/specgeo_default.json` 已同步为 v3。)*

## 快速开始

```bash
# 1. 单元测试（含空间局部性验证、重参数化等价性与 FP32/INT8 ONNX 端到端测试）
python -m unittest discover -s tests -v

# 2. 统一协议训练（v3 默认配置）
python scripts/train.py \
  --config configs/specgeo_default.json \
  --data-root ./datasets \
  --train-protocol ./protocols/stage_a_train.txt \
  --val-protocol ./protocols/stage_a_val.txt \
  --output-dir ./output/compact_mil_v3 \
  --amp --balanced-sampler

# 3. 重参数化导出 FP32 & 静态 INT8（默认 head=FP32 保护输出尾层）
python scripts/export_onnx_int8.py \
  --checkpoint ./output/compact_mil_v3/checkpoint_best.pth \
  --output-onnx ./models/ir_compact_v3_fp32.onnx \
  --output-int8 ./models/ir_compact_v3_int8.onnx \
  --quant-mode static \
  --calib-protocol ./protocols/stage_a_val.txt \
  --data-root ./datasets

# 4. 最终测试集 ISO/IEC 30107-3 + 分域 BPCER 评测
python scripts/evaluate.py \
  --data-root ./datasets \
  --protocol ./protocols/stage_a_final_test.txt \
  --onnx-fp32 ./models/ir_compact_v3_fp32.onnx \
  --onnx-int8 ./models/ir_compact_v3_int8.onnx \
  --output-json ./output/compact_mil_v3/eval_final_test.json

# 5. 纯 ONNX Runtime 单图推理（无 PyTorch 依赖）
python src/ir_fas_next/inference.py \
  --onnx ./models/ir_compact_v3_int8.onnx \
  --image /path/to/ir_face.png
```

## 端侧部署建议
- **零依赖推理**：直接加载 ONNX 模型使用 [src/ir_fas_next/inference.py](src/ir_fas_next/inference.py)，模型元数据已内置 `input_size`、`use_clahe`、折叠温度与标定阈值。
- **视频流多帧策略**：单帧 CPU 仅 `0.98 ms`，实际摄像头视频流建议连续取 **3~5 帧取最低真脸分（或 P25 / 任意 1 帧判假即拒）**，可进一步收紧极严 FAR 下的长尾漏检。
