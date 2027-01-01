# IR-FAS 卷积块精简实验台（单路纯 CNN 二分类）

> 本分支（`test_2027`）已彻底删除 `PatchMILHead`、`IRMixStyle`、`HSEModule`、贴眼合成增强、双损失、EMA、温度校准等业务补丁，只保留最干净的 **单路 CNN 二分类 + 重参数化导出 + 静态 INT8 量化 + 评测** 链路，专门用来替换和对比各类卷积块。
> *(原版 v3 完整代码完好保留在 `dev` / `master` 分支。)*

## 网络结构（`src/ir_fas_next/model.py`）

```text
输入 [B, 1, 128, 128]
  ↓ Stem   (128 → 64): 3×3 Conv/RepCDC2d → 3×3 DW
  ↓ Stage1 (64  → 32): 3× InvertedResidualBlock (3×3 DW / DW-CDC)
  ↓ Stage2 (32  → 16): 4× InvertedResidualBlock (3×3 DW / DW-CDC)
  ↓ Stage3 (16  →  8): 4× InvertedResidualBlock (5×5 DW)
  ↓ Head   (8   →  1): GlobalAvgPool → Dropout → Linear(2)
```

只用最标准的 `CrossEntropyLoss`，数据增强只有水平翻转和轻微仿射变换。

## 快速开始

```bash
# 1. 跑单元测试（验证前向、MACs、RepCDC2d 折叠等价性、ONNX FP32 & 静态 INT8）
python -m unittest discover -s tests -v

# 2. 冒烟测试（不用真实数据，几秒跑完）
python scripts/train.py --dry-run --epochs 2 --batch-size 16 --output-dir ./output/dry_run

# 3. 正式训练：基线（开 CDC, theta=0.6）
python scripts/train.py \
  --config configs/base_cnn.json \
  --output-dir ./output/exp_cdc06 \
  --amp --balanced-sampler

# 4. 第一个卷积对比实验：关掉 CDC（theta=0.0，纯普通卷积）
python scripts/train.py \
  --config configs/base_cnn.json \
  --cdc-theta 0.0 \
  --output-dir ./output/exp_cdc00 \
  --amp --balanced-sampler

# 5. 导出 FP32 & 静态 INT8 ONNX（自动验证重参数化误差并测 CPU 延迟）
python scripts/export_onnx_int8.py \
  --checkpoint ./output/exp_cdc06/checkpoint_best.pth \
  --output-onnx ./output/exp_cdc06/model_fp32.onnx \
  --output-int8 ./output/exp_cdc06/model_int8.onnx

# 6. 测试集统一评测（FP32 vs INT8 精度、漂移与耗时）
python scripts/evaluate.py \
  --protocol ./protocols/stage_a_final_test.txt \
  --onnx-fp32 ./output/exp_cdc06/model_fp32.onnx \
  --onnx-int8 ./output/exp_cdc06/model_int8.onnx \
  --output-json ./output/exp_cdc06/eval_final_test.json

# 7. 第 1 步体检（按 Stage 统计耗时 + 导出最惨 20 张错题拼图）
python scripts/diagnose_step1.py \
  --onnx ./output/exp_cdc06/model_int8.onnx \
  --protocol ./protocols/stage_a_val.txt \
  --output-dir ./output/exp_cdc06/diag_step1

# 8. 第 2 步拍片（导出特征图对比 + 权重/激活分布量化风险检查）
python scripts/diagnose_step2.py \
  --checkpoint ./output/exp_cdc06/checkpoint_best.pth \
  --badcases-json ./output/exp_cdc06/diag_step1/badcases.json \
  --protocol ./protocols/stage_a_val.txt \
  --output-dir ./output/exp_cdc06/diag_step2
```

## 接下来怎么替换卷积块做实验

只改 `src/ir_fas_next/model.py` 里的积木块即可（每次改完先看启动日志里的 `Deploy MACs`，通过 `--width-mult` 把 MACs 对齐到同一档位）：
1. **CDC 对比**：直接用 `--cdc-theta 0.0` vs `0.6`（不用改代码）
2. **纯 DSConv**：把 `InvertedResidualBlock` 去掉升维和跳连
3. **浅层 Fused-MBConv**：把 `stem` 和 `stage1` 换成 `3×3 标准卷积 → 1×1 卷积`
4. **多分支 RepCDC2d**：给 `RepCDC2d` 加上 `3×3 标准 + 1×1 + Identity` 分支并在 `reparameterize()` 里合并
5. **大核对比**：把 `stage3` 的 `kernel_size=5` 分别改成 `3` 和 `7`
