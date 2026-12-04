# 自建基线

本目录提供两条**不依赖本仓库训练权重**的基线，用于任务书「相对基线提升」维度。
两条基线共用同一套评测代码（`src/ccr/metrics.py`）与同一套 ISO 6346 后处理
（`src/ccr/iso6346.py`），因此差异只来自识别环节本身。

| 基线 | 检测 | 识别 | 定位 |
| --- | --- | --- | --- |
| `classical` | 复用 `models/detector.pt` | 逐槽位字符分割 + 模板最近邻（kNN），**不训练任何神经网络** | 隔离「识别器」的贡献 |
| `ppocr_zero_shot` | PP-OCR 自带 DBNet | PP-OCR 自带 CRNN，零样本，未在本数据集上微调 | 公开基线，衡量与本方法的端到端差距 |

运行：

```bash
python baseline/run_baselines.py --split val
# -> baseline/results.json
```

说明：

- `classical` 复用检测器是**有意为之**：检测阶段与主方法完全一致，这样整串准确率的
  差值可以直接归因到识别器设计（十一槽位位置约束 + 数据增强）而不是检测质量。
- `ppocr_zero_shot` 使用 RapidOCR（Apache-2.0，PP-OCRv4/v5 ONNX 权重），
  与 `tools/prepare_data.py` 里用于自举方向标签的是同一个离线 OCR，
  但其结果只用于**对照**，从不参与主方法的训练或推理。
