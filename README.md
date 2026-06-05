# MobileNetV3 Small 050 — ImageNette 微调

使用 `timm` 库在 [ImageNette](https://github.com/fastai/imagenette) 数据集上对 **MobileNetV3-Small-050**（最小 MobileNetV3 变体）进行全参数微调。

## 环境要求

| 依赖 | 版本 (最低) |
|------|-------------|
| Python | 3.10+ |
| torch | 2.0.0+ |
| timm | 1.0.0+ |
| tensorboard | 2.12+ |
| tqdm | 4.60+ |

安装依赖：

```bash
pip install torch timm tensorboard tqdm
```

## 数据集

ImageNette 是 ImageNet 的一个子集，包含 **10 个易区分的类别**。

数据集目录结构需为：

```
ImageNette/
├── train/
│   ├── n01440764/
│   ├── n02102040/
│   ├── n02979186/
│   ├── n03000684/
│   ├── n03028079/
│   ├── n03394916/
│   ├── n03417042/
│   ├── n03425413/
│   ├── n03445777/
│   └── n03888257/
└── val/
    ├── n01440764/
    ├── n02102040/
    ├── ...
```

- 训练集: ~9,500 张图片
- 验证集: ~3,900 张图片

## 训练配置

| 配置项 | 值 |
|--------|-----|
| **模型** | `mobilenetv3_small_050`（578K 参数） |
| **预训练** | ImageNet-1K 权重 |
| **微调策略** | 全参数微调（所有层参与训练） |
| **优化器** | AdamW（lr=1e-3, weight_decay=0.01） |
| **学习率调度** | 3 epoch warmup + 47 epoch cosine annealing |
| **总轮数** | 50 |
| **批大小** | 128 |
| **精度** | FP16 自动混合精度 (AMP) |
| **损失函数** | 交叉熵 (CrossEntropyLoss) |

### 调度器细节

```
学习率曲线:
max_lr ─╱╲
        ╱  ╲
       ╱    ╲
      ╱      ╲
min_lr ────────╲________________
        ↑warmup↑   cosine annealing
        0     3          50 epoch
```

## 启动训练

```bash
# 1. 启动 TensorBoard（可选，端口 6006）
tensorboard --logdir ./runs --port 6006

# 2. 运行训练
python train.py
```

训练过程将：

- 自动检测并使用 GPU（CUDA）
- 每个 epoch 结束后在验证集上评估
- 保存验证集准确率最高的权重到 `best_model.pth`
- 向 `./runs/ImageNette/` 目录写入 TensorBoard 日志

## 运行结果

| 指标 | 值 |
|------|-----|
| 最佳验证准确率 | **96.08%** |
| 最佳验证 Loss | ~0.13 |
| 模型参数量 | 578,474 |
| 单 epoch 耗时 | ~8 秒 (NVIDIA GPU) |
| 总训练耗时 | ~7 分钟 |

### TensorBoard 曲线

启动 TensorBoard 后访问 `http://localhost:6006` 可查看实时曲线：

- **train/loss** — 训练集滑动平均损失
- **train/lr** — 实时学习率变化（可见 warmup 上升 + cosine 下降）
- **val/loss** — 验证集损失
- **val/acc** — 验证集 Top-1 准确率

## 代码结构

```
.
├── train.py         # 训练脚本（含详细注释）
├── best_model.pth   # 训练产出的最佳模型权重
├── runs/            # TensorBoard 日志目录（gitignore）
├── .gitignore
└── README.md
```

## 文件说明

### `train.py`

主训练脚本，主要流程：

1. **超参数配置** — 数据集路径、学习率、批次大小等
2. **模型加载** — timm.create_model 创建预训练模型
3. **数据准备** — create_dataset / create_loader 构建 DataLoader
4. **优化器与调度器** — AdamW + Cosine Warmup Scheduler
5. **训练循环** —
   - AMP 上下文进行 FP16 前向传播
   - NativeScaler 封装梯度缩放
   - TensorBoard 记录 loss / lr
6. **验证循环** —
   - 无梯度模式下评估
   - 计算 Top-1 准确率
   - 保存最佳模型
