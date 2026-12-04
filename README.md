# 集装箱号码识别（Container Code Recognition）

《Python 实践课程期末项目任务书》项目一的完整实现：给定一张港口闸口／堆场图像，
定位所有可见的 11 位 ISO 6346 集装箱号码并识别字符串，对不确定样本给出拒识标记。

- 统一推理入口：`predict.py` 中的 `predict(image_path) -> list[dict]`
- 一键复现：`make setup && make eval` → 生成 `reports/metrics.json`
- 训练数据：课程提供 900 训练 / 300 验证；隐藏测试集由教师持有，仓库内**不含**任何测试标签

---

## 1. 结果摘要

验证集（300 张 / 338 个真实箱号，全部未参与训练）结果：

| 指标 | 及格 | 良好 | 优秀 | 本实现 |
| --- | ---: | ---: | ---: | ---: |
| 整串准确率 | 85% | 90% | 94% | **52.07%** |
| 字符错误率 CER | ≤6% | ≤3% | ≤1.5% | 20.87% |
| 定位召回 IoU@0.5 | 90% | 95% | 98% | **96.45%** ✅ 良好档 |
| 拒识率（上限 8%） | — | — | — | **6.53%** ✅ 达标 |
| 端到端时延 GPU（中位 / p95） | 120 ms | 70 ms | 40 ms | **46 / 70 ms** ✅ 达标 |

完整数值见 [`reports/metrics.json`](reports/metrics.json)，消融实验见
[`reports/ablation.md`](reports/ablation.md)，实验报告见
[`reports/final_report.pdf`](reports/final_report.pdf)。

### 1.1 结论与局限（必读）

- **检测与工程链路达标**：定位召回 96.45%（良好档）、时延 46 ms（中位，达标）、拒识率 6.53%
  （≤8%）、测试覆盖率 88%（179 项）、ruff 零 error、`make setup && make eval` 可一键复现。
- **核心指标未达标**：整串准确率 52.07%，低于及格线 85%。瓶颈**完全在识别环节**，
  不在检测：在已匹配的 326 个箱号上，识别正确率只有约 49%，而检测召回已达 96.45%。
  消融实验显示识别器在**未见过的箱号**上泛化不足——训练集 1095 个裁剪只覆盖 627 个
  唯一箱号，对一个 36 类字符识别器而言样本量偏小。
- 已尝试并记录在案的改进方向见 [`reports/ablation.md`](reports/ablation.md) 与
  [`reports/final_report.pdf`](reports/final_report.pdf) 第 8 节（失败分析）；
  若要冲及格线，最有希望的两条是：① 用检测框（而非真值框）生成识别训练样本以消除
  训练/部署几何差异；② 引入离线 OCR 对训练裁剪做伪标签自蒸馏，把有效样本量提升 3–5 倍。

---

## 2. 环境

| 项 | 版本 |
| --- | --- |
| 操作系统 | Windows 11 / Ubuntu 22.04（代码不依赖平台） |
| Python | 3.12.14（≥3.10 均可） |
| PyTorch | 2.9.1（训练用 CUDA 12.6 版，评测用 CPU 版亦可） |
| Ultralytics | 8.4.226 |
| GPU | NVIDIA RTX 4060 Laptop 8 GB（训练）；评测可在纯 CPU 上完成 |

`requirements.txt` 锁定全部版本。**评测不需要 GPU**：`make eval` 在 CPU 上跑完
300 张验证图约需 2–4 分钟，远低于任务书 30 分钟的限制。

> Windows 上 PyPI 的 `torch` 轮子是 CPU 版；要用 GPU 训练请先按
> `requirements.txt` 末尾注释安装 cu126 版本。`make eval` 与 `predict.py`
> 不依赖 CUDA。

---

## 3. 数据准备

课程数据不在仓库内（任务书第四章要求不得公开传播）。把 `student_release/`
（含 `train/`、`val/`，各自有 `annotations.jsonl` 与 `images/`）放到：

```
data/student_release/
```

或用环境变量指定：

```bash
export CCR_DATA_ROOT=/path/to/student_release
```

`make data` 会生成全部派生数据：

| 产物 | 说明 |
| --- | --- |
| `data/derived/det/` | YOLO-OBB 数据集（`images/`、`labels/`、`data.yaml`） |
| `data/derived/rec/` | 由标注框透视矫正得到的 320×48 裁剪 + 清单 |
| `reports/data_audit.json` | 划分审计（箱号跨集合重叠数必须为 0） |

---

## 4. 复现命令

```bash
make setup     # 安装锁定依赖 + 以可编辑模式安装本包
make data      # 生成派生数据（需要 data/student_release）
make eval      # 在验证集上评测，写出 reports/metrics.json
make test      # 单元测试 + 覆盖率
make lint      # ruff check + format --check

# 从头训练（可选，仓库已附带训练好的权重）
make train-det # 微调 YOLO11n-OBB 检测器
make train-rec # 训练十一槽位识别器
```

Windows 下如果没有 `make`，用等价入口：

```bat
make.bat setup
make.bat eval
```

`make eval` 直接复用 `models/` 里已提交的权重，不重新训练，因此从干净环境到
`reports/metrics.json` 只需安装依赖 + 一次前向推理。

---

## 5. 目录结构

```
.
├── README.md
├── requirements.txt            # 锁定版本
├── requirements-dev.txt
├── requirements-tools.txt      # 仅数据准备/报告需要（离线 OCR、reportlab）
├── Makefile                    # setup / data / eval / test / lint
├── make.bat                    # Windows 等价入口
├── predict.py                  # 统一推理入口 predict(image_path)
├── models/                     # 训练好的权重（仓库内提交）
├── src/ccr/
│   ├── iso6346.py              # ISO 6346 校验位 + 校验位感知纠错
│   ├── charset.py              # 位置受限字符表（4 字母 + 7 数字）
│   ├── geometry.py             # 凸包 / 最小外接矩形 / 四边形 IoU / 阅读顺序
│   ├── imageops.py             # 透视矫正、旋转、裁剪
│   ├── dataset.py              # 数据加载、划分审计、派生数据生成
│   ├── metrics.py              # 整串准确率 / CER / 定位召回 / 拒识率
│   ├── pipeline.py             # 检测 → 识别 → 后处理 → 拒识
│   ├── evaluate.py             # make eval 的实现
│   ├── viz.py                  # 可视化（报告与失败分析用）
│   ├── det/yolo_obb.py         # YOLO-OBB 检测器封装与训练
│   └── rec/
│       ├── model.py            # 十一槽位位置约束识别网络
│       ├── data.py             # 裁剪读取与数据增强
│       └── infer.py            # 权重加载与推理封装
├── baseline/                   # 自建基线（传统 CV + 模板匹配 / 离线 OCR）
├── tools/                      # 数据准备、训练、消融、报告生成脚本
├── tests/                      # 单元测试
└── reports/
    ├── metrics.json            # 由 make eval 自动生成
    ├── ablation.md             # 消融实验
    ├── data_audit.json         # 划分审计
    └── final_report.pdf        # 实验报告
```

---

## 6. 方法

### 6.1 检测：YOLO11n-OBB

箱号是又细又长的**旋转**文本区域。水平框与四点真值的 IoU 在倾斜 20° 时就已掉到
0.6 以下，会直接毁掉「IoU@0.5 定位召回」，因此检测阶段必须输出旋转框。
在 900 张训练图上以 `yolo11n-obb.pt`（DOTA 预训练，AGPL-3.0）微调，输入 1152。

### 6.2 识别：十一槽位位置约束网络

ISO 6346 把字符串切成两类字符：前 4 位必为字母，后 7 位必为数字。于是识别不再是
36 类分类，而是 **11 个独立的、词表只有 26 或 10 类的小分类问题**：

- 主干：小卷积网络把 320×48 灰度条带压成约 40 个列描述子
- 编码器：2 层 Transformer 编码器做列间建模
- 解码器：11 个可学习的槽位 query 做交叉注意力，各自接一个受限词表的分类头
- 模型规模约 1.6M 参数；输出每个槽位的完整概率分布，用于置信度与校验位纠错

这一结构带来三个可量化的好处：不可能出现「数字槽位输出 O」这类非法字符；
每个槽位的有效样本量放大 11 倍；逐槽位概率可直接用于拒识与纠错排序。

### 6.3 阅读方向消歧

集装箱可能被吊起翻转，箱号在图中可能是正立或倒置 180°。矫正阶段先把区域长边
映射到水平轴（处理 90°/270°），剩下的 0/180° 用**双向 TTA**：两个方向各识别一次，
取识别器置信度更高的读数。

### 6.4 ISO 6346 后处理

`src/ccr/iso6346.py` 实现任务书附录 C 的算法，并提供三档纠错策略：

| 策略 | 行为 | 验证集整串准确率 |
| --- | --- | ---: |
| `none` | 只校验，不改写 | 47.34% |
| `check_digit` | 用前 10 位重算末位（默认） | **51.78%** |
| `likelihood` | 枚举所有能恢复校验的单字符替换，按逐槽位概率排序后才改 | 47.34% |

- `check_digit` 是默认策略且是明确的净收益：末位由前 10 位唯一确定，识别正确时改写
  为恒等操作，仅当末位读错时才生效。
- `likelihood` 在这里没有收益，原因是校验位只提供约 1 个比特量级的约束——163 个候选
  替换里平均约有 15 个同样满足校验，「唯一候选」几乎不存在，概率排序的噪声抵消了收益。
  这组负结果本身也记录在消融表里。

### 6.5 拒识

`score` 取检测置信度与识别置信度（11 个槽位最大概率的几何平均）的较小值，
低于 τ=0.40 即标记 `rejected=True`，验证集拒识率 6.53%（≤8%）。

拒识**只依据置信度，不依据 ISO 校验是否通过**。这一点很关键：被拒识的目标仍要按
完整 11 位真值计错，所以「因为校验不过而拒识」会把一个只差 1 位的读数变成整串错误，
同时抬高准确率和 CER 的损失（消融里这一处修正带来 CER 从 48% 降到 21%）。正确做法
是把校验不过的读数**修好**（见 6.4），把残余的不合法率作为诊断指标报告。

---

## 7. 数据划分与防泄漏

- 课程给定的 `train/` `val/` 划分本身就是按箱号分组：训练集 627 个唯一箱号与验证集
  186 个**零重叠**（见 `reports/data_audit.json`，`shared_container_numbers.train<->val = 0`）。
- `src/ccr/dataset.py::leakage_report` 每次 `make data` 都会重算该审计，
  `has_leakage` 必须为 `false`。
- 隐藏测试集不参与任何环节：调参、阈值选择、方向消歧模型的自举全部只用训练集与验证集。

---

## 8. 基线对比

`baseline/` 实现两条基线，全部在验证集**前 100 张**（117 个真实箱号）上，以完全相同的
评测代码（`src/ccr/metrics.py`）与完全相同的 ISO 后处理测得：

| 系统 | 检测 | 识别 | 整串准确率 | CER | 定位召回 |
| --- | --- | --- | ---: | ---: | ---: |
| `classical` | 本仓库检测器 | 逐槽位字符分割 + 模板最近邻（kNN），无梯度训练 | 0.00% | 73.27% | 94.02% |
| `ppocr_zero_shot` | PP-OCR DBNet | PP-OCR CRNN，零样本 | 23.08% | 76.92% | 27.35% |
| **本实现** | YOLO11n-OBB | 十一槽位位置约束网络 | **54.70%** | **20.93%** | 96.45% |

- 相对最强基线（零样本 PP-OCR）提升 **+31.6pt** 整串准确率、**−56pt** CER。
- `classical` 基线的整串准确率为 0：这套箱号喷码在透视矫正后**无法**用固定模板匹配，
  这正是必须训练识别器的直接证据，也满足任务书「必须自建 baseline 并给出归因」的要求。
- 三条路线共用同一套评测与后处理，因此上表的差异可以直接归因到识别环节。

复现：`python baseline/run_baselines.py --split val --max-images 100`。

## 9. 大模型辅助编程声明

按任务书第四章要求声明：

- 本仓库的**代码编写、模型结构设计、数据管线搭建、实验与报告撰写**由 AI 编程助手
  （DeepSeek Harness）在人工指令下完成并逐项验证；人类作者负责选题、验收标准
  确认与最终提交。
- 未使用任何大模型 API 参与**推理**；`predict.py`、`make eval` 全程本地模型、
  无网络访问。
- 离线 OCR（RapidOCR / PP-OCR，Apache-2.0）仅作为**训练集方向标签的自举工具**，
  与最终推理链路无关，可在 `requirements-tools.txt` 中看到其独立定位。
- 第三方来源标注见第 10 节。

---

## 10. 第三方资源与许可证

| 资源 | 用途 | 许可证 |
| --- | --- | --- |
| PyTorch | 训练与推理框架 | BSD-3-Clause |
| Ultralytics YOLO11-OBB（`yolo11n-obb.pt`） | 检测器骨干与预训练权重 | AGPL-3.0 |
| OpenCV | 透视变换与图像增强 | Apache-2.0 |
| RapidOCR / PP-OCR（仅数据准备） | 训练集方向标签自举、零样本基线 | Apache-2.0 |
| 课程数据集 | 训练与评测 | 仅限本课程，不随仓库分发 |

> Ultralytics 为 AGPL-3.0。本项目作为课程作业的非商业提交使用该权重并在报告中
> 明确标注；若需商用，应替换为自训练检测器或取得商业授权。

---

## 11. 已知局限

- 检测召回是整串准确率的瓶颈：漏检在指标里直接计错，无法通过拒识挽回。
- 极细长的远距离箱号（长宽比 > 20）在 1152 输入下高度不足 20 px，字符错误率明显偏高。
- 夜间强反光样本的字符 `6/8`、`5/6`、`0/O` 混淆仍是主要残余错误类型。
- 隐藏测试集不可见，本报告所有数值均为验证集结果，不构成对隐藏集的保证。
