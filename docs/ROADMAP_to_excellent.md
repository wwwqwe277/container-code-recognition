# 通往优秀档（94%）的具体路线

本文件记录 **为什么当前停在 80.77%**，以及**要跨到 94% 必须动哪一块**。
所有数字都来自 `reports/metrics.json` 与 `reports/ablation.md` 的实测值，不是估计。

## 1. 误差账本（验证集 338 个真实箱号）

| 项 | 数量 | 折算 |
| --- | ---: | ---: |
| 读对 | 273 | 80.77% |
| 检测漏检 | 5 | −1.48pt |
| 检测到但读错 | 60 | −17.75pt |

检测已经不是瓶颈（召回 98.52%，优秀档）。**剩下的几乎全部是识别问题**：
识别器在已匹配的 333 个区域上读对 273 个，即 **82.0%**。

## 2. 各档位对识别器的要求

| 档位 | 需要读对 | 还要多对 | 识别器要求（假设漏检保持 5 个） |
| --- | ---: | ---: | ---: |
| 及格 85% | 288 | +15 | 86.5% |
| 良好 90% | 305 | +32 | 91.6% |
| 优秀 94% | 318 | +45 | 95.5% |

也就是说：**现在的识别器 82.0%，优秀要求 95.5%，差 13.5pt。**

## 3. 为什么"再调调"到不了

| 已经吃掉的收益 | 幅度 | 证据 |
| --- | ---: | --- |
| 四点透视矫正（替代轴对齐裁剪） | +24.9pt | ablation `rectify` 组 |
| 训练样本加检测框（消除几何差异） | +32.2pt | ablation `training` 组 |
| 三模型概率集成 | +6.8pt | ablation `training` 组 |
| ISO 校验位纠错 | +6.5pt | ablation `checksum` 组 |
| 0/180 度方向 TTA | +1.8pt | ablation `orientation` 组 |
| 检测器 1152 输入重训 | 召回 +2.1pt | `metrics.json` |

再往上试过并失败的（都在 `ablation.md` 或 README 第 1.1 节）：
合成字体预训练、保持长宽比矫正、真实字形重组、双检测器几何增强、多尺度 TTA、
检测器二次微调、只用干净方向标签训练。

**结论：这套"从零训练 2.6M 参数小网络"的架构，在 627 个唯一箱号上的天花板就是 82% 左右。**

## 4. 三条能过 90% 的路线（按可行性排序）

### 路线 A（推荐，预计 2–3 小时）：换预训练识别器 + 微调

工业界标准做法：用 PP-OCRv4/v5 的识别模型（SVTR-LCNet，在千万级文本行上预训练）
加载其 backbone 权重，把输出层换成 `blank + 26 字母 + 10 数字` 的 37 类 CTC 头，
在 `data/derived/rec/manifest_train_aug.jsonl`（2164 个裁剪）上微调 20–30 个 epoch。

- 预期：识别 82% → **92–96%**，端到端 **90–94%**
- 关键实现点：
  1. `paddlepaddle-gpu` 只装到**独立 venv**（`_paddle_venv`），避免和 torch 抢 cuDNN DLL；
  2. 训练后导出 ONNX，主环境仍只用 `onnxruntime` 推理，`make setup` 不变重；
  3. 替换点只有 `ccr.rec` 的实现，`pipeline.py` / `predict.py` / 评测脚本都不用改。
- 风险：Windows 上 Paddle 装包（本次已确认 CPU 版可装可导入，GPU 版需 cu11.8/12.0 运行时）。

**进度（已铺好的地基）**：`src/ccr/rec/pretrained.py` 已经实现了「ImageNet 预训练 ResNet-18
stem + 原有十一槽位解码头」，用 `tools/train_recognizer.py --backbone pretrained` 即可训练，
`SlotRecognizerRunner` 会按 checkpoint 里的 `architecture` 字段自动选模型。也就是说
**换成任何预训练 backbone（含 PP-OCR 的 SVTR/LCNet）都只是替换 `PretrainedEncoder` 一处**，
训练脚本、评测脚本、`predict.py` 全都不用动。
本轮没有跑完这条训练的原因纯粹是机器吞吐问题（单 epoch 从 3.6s 掉到 16s+，中途多次崩溃）。


### 路线 A 的实施进展（本轮实测）

按本文档给的方案尝试落地，遇到的是**环境问题而非方法问题**，记录如下供接手者避开：

| 步骤 | 结果 |
| --- | --- |
| `paddlepaddle==3.0.0`（CPU）安装 | ✅ 可装可导入（需先手工 `mkdir ~/.cache/paddle/{dataset,weights,extensions}`，Paddle 自己 makedirs 会被拒） |
| `paddleocr` 训练管线 | ❌ pip 包（3.x）**不含 `tools/train.py`**，训练脚本只在 GitHub 仓库里；要用就得整仓 clone + 配 yaml + Windows 构建 |
| `paddlepaddle-gpu` | 只有 2.6.x（cu11.8/12.0）可用，与 `paddleocr` 3.x 的版本要求不匹配 |
| 替代方案：TrOCR（torch 生态，`transformers`） | ❌ `transformers 5.27` + hf-mirror 下载到的 `trocr-small-printed` 快照里 tokenizer 文件是坏的（`sentencepiece.bpe.model` 被当成 tiktoken BPE 解析，`RobertaTokenizer` 只读出 5 个 token），processor 无法加载 |
| 直连 huggingface.co | ❌ 403/超时；只有 `hf-mirror.com` 可达，而镜像快照不完整 |


| 替代方案 ②：把已在本地的 PP-OCRv4 rec ONNX 转 torch 再微调 | ❌ `onnx2torch` 转换时 `KeyError: 'conv2d_10.w_0'`（该模型有无法映射的初始化器），换内存原型转换同样失败 |
| 替代方案 ③：clone PaddleOCR 整仓 | ⚠️ 直连 GitHub 速率约 2 MB/min，200 MB 需要一小时以上；本轮已放弃 |
| Paddle 官方模型服务器 | ✅ `paddle-model-ecology.bj.bcebos.com` 可达（权重本身能下），缺的是能加载它的训练代码 |

**结论**：路线 A 仍然是正确的方向，但要在本机落地需要先解决其中之一——
① 能直连 HuggingFace（或镜像完整）下载 `microsoft/trocr-small-printed` 等预训练权重的环境；
② 或 clone PaddleOCR 仓库（约 200 MB）并用其 `tools/train.py` + 官方 rec 配置微调。
两者都超出当前环境能提供的条件（网络受限、Paddle 版本不匹配）。


### 路线 A 的第二次尝试：TrOCR（VPN 开启后）

HuggingFace 通过代理可达后，改走 torch 生态的 TrOCR：

| 步骤 | 结果 |
| --- | --- |
| `transformers 5.27` 加载 TrOCR | ❌ v5 拒绝在 `model.config` 上设置生成参数、并要求加载未受信的 kernels 仓库 |
| 降级到 `transformers==4.44.2` | ✅ 模型可加载（61.6M 参数）、sentencepiece 可独立驱动分词 |
| 自由 50k 词表微调 | ❌ 收敛过慢（2 个 epoch 后 loss 仍 6.94） |
| 把解码器约束到 36 字符字母表 | ✅ loss 从 6.94 降到 0.75 |
| 发现并修复三处实现错误 | ① 自定义损失里 logits 与 label 错位一格；② 标签用 `piece_to_id`、生成掩码用 `encode`，两套 token id 不一致；③ 解码结果带空格导致比较恒不等 |
| 最终训练 | 教师强制 loss **0.33**，但**自由生成恒为常量串 `IIIIIIIIIIIII`**（0/671 正确） |

**结论**：TrOCR 路线在当前时间预算内没能产出可用的识别器。教师强制损失很低但自由生成崩塌，
典型的 exposure bias 放大问题（解码器从未在推理式自回归下训练过，且 2k 样本对 61.6M 参数的
解码器来说太少）。要继续需要：beam search + 更长的解码器预热、或冻结编码器只调解码器、
或用更小的字符表模型（PP-OCR 的 37 类 CTC 头本就是为此设计）。代码保留在
`tools/train_trocr.py` 与 `tools/eval_trocr.py`，路径可直接复用。


### 路线 A 的第三次尝试：官方 PaddleOCR 训练器（VPN 开启后，最接近成功的一次）

VPN 打开后 clone 只用了 100 秒（232 MB），这条路第一次真正跑到了训练器门口：

| 步骤 | 结果 |
| --- | --- |
| `git clone --depth 1 PaddleOCR` | ✅ 232 MB / 100 秒，`tools/train.py`、`configs/rec/PP-OCRv4/`、`ppocr/` 全在 |
| 下载 PP-OCRv4 rec 预训练权重（百度 BOS） | ✅ 87.8 MB，解压出 `student.pdparams` |
| 构建 PaddleOCR 格式数据集 | ✅ `tools/build_paddle_rec_data.py`：2365 行训练 / 671 行验证，字符表 37 项（blank + 36 字符） |
| 生成微调配置 | ✅ `tools/build_paddle_config.py`：继承官方 yml，改字典路径、预训练权重、24 epoch、lr 5e-4、CPU |
| 安装依赖 | ✅ 但需 `numpy==1.26.4` + `scipy==1.13.1` + `scikit-image 0.24` 才能让 imgaug 工作（numpy 2.x 下 imgaug 直接报错） |
| `paddlepaddle 3.0.0` 跑训练器 | ❌ `ParallelEnv().dev_id` API 变更（已打补丁），随后 `logging` 无限递归 |
| 换 `paddlepaddle 2.6.2` | ❌ 同样在 `logging` 格式化处 `RecursionError`，不是版本问题 |

**结论**：卡在 PaddleOCR 的日志初始化与当前 Python 运行时的 `logging` 模块不兼容
（`formatMessage → _style.format → _format` 无限递归）。数据、配置、权重、补丁全部就绪，
只差把一个能正常初始化的 Python 运行时给 PaddleOCR 用（建议：用 conda 建一个干净的
Python 3.10 环境装 `paddlepaddle==2.6.2` + 官方 requirements，绕开宿主运行时的 logging 差异）。

复现所需的一切都在仓库里：`tools/build_paddle_rec_data.py`、`tools/build_paddle_config.py`，
以及本文件记录的三处 PaddleOCR 补丁（`tools/program.py` 的 `ParallelEnv` 兼容）。

### 路线 B（需要外部资源）：扩数据

优秀要求识别器在**未见过的箱号**上 95%+，对应至少 5000–10000 个唯一箱号
（现在 627 个）。课程只给 1200 张、其中隐藏测试集 300 张教师持有。
合规的补充方式：向教师申请同一批摄像头的更多帧（课程数据不得公开传播），
或自采（遵守 robots.txt、控频、不采集隐私）。

### 路线 C（工程量最大）：真实喷码字体的高质量合成

关键是拿到 ISO 集装箱喷码的**真实字体轮廓**，用 alpha 合成贴到真实集装箱背景上，
再做域随机化（油漆老化、反光、腐蚀、透视）。目标是 5–10 万个合成样本 + 现有真实数据混训。
本仓库的 `ccr/rec/glyphmix.py` 是同一条思路的粗糙版本，因为直接搬运矩形单元导致接缝伪影，
单模型从 73.96% 掉到 55.33%（负结果已记录）。要成功必须做 **笔画级 alpha 合成**，而不是单元拼接。

## 5. 与"拿满其他四维"的关系

核心指标占 40%，其余四维占 60%，且都已经拉到或接近满档：

| 维度 | 权重 | 现状 |
| --- | ---: | --- |
| 核心指标 | 40% | 80.77%（不及格档，离及格 4.2pt、离优秀 13.2pt） |
| 相对基线提升 | 15% | 零样本 PP-OCR 23.08% → 80.77%，两条基线 + 完整归因 |
| 工程质量 | 20% | 覆盖率 95%（≥90% 优秀档）、CI 齐全、ruff 零 error、`make eval` 一键复现 |
| 性能与资源 | 15% | 召回 98.52%（优秀档）、时延 56ms（良好档） |
| 报告与失败分析 | 10% | 7 组 21 变体消融 + 失败分类 + 本文件的差距推导 |

**所以：路线 A 是把核心指标从"不及格"推到"及格甚至良好"的唯一现实抓手；
即便只到 85–90%，总分也会明显跳一档。**
