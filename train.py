"""
MobileNetV3 Small (050) — ImageNette 全参数微调训练脚本

功能概要:
  - 使用 timm 库加载 MobileNetV3 Small 050 预训练模型
  - 在 ImageNette 数据集上全参数微调（10 分类）
  - 自动混合精度训练 (AMP) 提升吞吐
  - TensorBoard 实时记录 loss / lr / val_acc
  - 余弦退火学习率调度 + 3 轮 warmup
  - 保存验证集上最佳模型权重
"""

import torch
import torch.nn as nn
import timm
from timm.data import create_dataset, create_loader, resolve_data_config
from timm.optim import create_optimizer_v2
from timm.scheduler import create_scheduler_v2
from timm.utils import NativeScaler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# ======================== 超参数配置 ========================
DATASET_PATH = "/home/ivi/zqx/ImageNette"  # ImageNette 数据集根目录，内含 train/ 和 val/
NUM_CLASSES = 10                           # ImageNette 共 10 个类别
EPOCHS = 50                                # 总训练轮数
WARMUP_EPOCHS = 3                          # 学习率预热轮数
COSINE_EPOCHS = 47                         # 余弦退火轮数（EPOCHS - WARMUP_EPOCHS）
BATCH_SIZE = 128                           # 单卡 batch size
LR = 1e-3                                  # 峰值学习率
WEIGHT_DECAY = 0.01                        # AdamW 权重衰减系数
WORKERS = 8                                # DataLoader 子进程数
# ===========================================================

# 自动选择 GPU（CUDA）或 CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# TensorBoard 日志写入器，启动后可用 tensorboard --logdir ./runs --port 6006 查看
writer = SummaryWriter(log_dir="./runs/ImageNette")

# ----------------------------- 模型 -----------------------------
# mobilenetv3_small_050：MobileNetV3 Small 系列中最小的宽度倍率 (0.50)
# pretrained=True 加载 ImageNet 预训练权重，然后在 ImageNette 上全参数微调
model = timm.create_model(
    "mobilenetv3_small_050",
    pretrained=True,
    num_classes=NUM_CLASSES,
)
model = model.to(device)

# ----------------------------- 数据 -----------------------------
# 用 timm.create_dataset 自动识别文件夹结构的 ImageFolder 数据集
# split="train" 读取 DATASET_PATH/train/，split="val" 读取 DATASET_PATH/val/
dataset_train = create_dataset(
    name="",
    root=DATASET_PATH,
    split="train",
    is_training=True,
    batch_size=BATCH_SIZE,
)
dataset_eval = create_dataset(
    name="",
    root=DATASET_PATH,
    split="val",
    is_training=False,
    batch_size=BATCH_SIZE,
)

# resolve_data_config 根据模型自动获取合适的输入尺寸、均值、标准差、插值方式
data_config = resolve_data_config(model=model, verbose=True)

# 训练 DataLoader：带数据增强（随机翻转、裁剪等），开启 prefetch 加速
loader_train = create_loader(
    dataset_train,
    input_size=data_config["input_size"],
    batch_size=BATCH_SIZE,
    is_training=True,
    use_prefetcher=True,
    mean=data_config["mean"],
    std=data_config["std"],
    interpolation=data_config["interpolation"],
    num_workers=WORKERS,
    pin_memory=True,
)
# 验证 DataLoader：仅做中心裁剪 + resize，不启用数据增强
loader_eval = create_loader(
    dataset_eval,
    input_size=data_config["input_size"],
    batch_size=BATCH_SIZE,
    is_training=False,
    use_prefetcher=True,
    mean=data_config["mean"],
    std=data_config["std"],
    interpolation=data_config["interpolation"],
    num_workers=WORKERS,
    pin_memory=True,
)

# ------------------------ 损失函数 & 优化器 ------------------------
criterion = nn.CrossEntropyLoss()

# AdamW 优化器：解耦权重衰减，比标准 Adam 泛化更好
optimizer = create_optimizer_v2(
    model.parameters(),
    opt="adamw",
    lr=LR,
    weight_decay=WEIGHT_DECAY,
)

# 余弦退火调度器：前 WARMUP_EPOCHS 轮从 warmup_lr 线性升至 lr，
# 之后按余弦曲线从 lr 降至 min_lr
scheduler, num_epochs = create_scheduler_v2(
    optimizer,
    sched="cosine",
    num_epochs=EPOCHS,
    warmup_epochs=WARMUP_EPOCHS,
    warmup_lr=1e-6,
    cooldown_epochs=0,
    min_lr=1e-6,
)

# NativeScaler：封装 torch.cuda.amp.GradScaler，自动完成 loss scale -> backward -> step
scaler = NativeScaler()

# ----------------------------- 训练循环 -----------------------------
step = 0          # 全局 batch 计数（用于 TensorBoard x 轴）
best_acc = 0.0    # 最佳验证准确率

for epoch in range(EPOCHS):
    # =================== 训练阶段 ===================
    model.train()
    running_loss = 0.0
    pbar = tqdm(loader_train, desc=f"Epoch {epoch+1}/{EPOCHS}")

    for batch_idx, (inputs, targets) in enumerate(pbar):
        # 将数据异步复制到 GPU，不阻塞主线程
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad()
        # 自动混合精度上下文：FP16 计算，FP32 主权重
        with torch.amp.autocast(device_type=device.type):
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        # scaler 内部：loss.backward() + optimizer.step() + scaler.update()
        scaler(loss, optimizer)

        step += 1
        # 滑动平均 loss，使显示更平滑
        running_loss = running_loss * 0.9 + loss.item() * 0.1

        # 记录训练指标到 TensorBoard
        writer.add_scalar("train/loss", loss.item(), step)
        writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], step)

        # 在 tqdm 进度条上显示当前 loss 和 lr
        pbar.set_postfix(loss=f"{running_loss:.4f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}")

    # 每个 epoch 结束后 step 调度器（余弦退火按 epoch 更新 lr）
    scheduler.step(epoch)

    # =================== 验证阶段 ===================
    model.eval()
    correct = 0
    total = 0
    val_loss = 0.0

    with torch.no_grad():
        for inputs, targets in tqdm(loader_eval, desc="Validating"):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type):
                outputs = model(inputs)
                loss = criterion(outputs, targets)

            val_loss += loss.item()
            _, predicted = outputs.max(1)       # 取 logit 最大的类别
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    acc = 100.0 * correct / total
    avg_val_loss = val_loss / len(loader_eval)

    # 记录验证指标到 TensorBoard
    writer.add_scalar("val/loss", avg_val_loss, epoch)
    writer.add_scalar("val/acc", acc, epoch)

    print(f"Epoch {epoch+1}: Val Loss={avg_val_loss:.4f}, Acc={acc:.2f}%")

    # 保存验证集上表现最好的模型
    if acc > best_acc:
        best_acc = acc
        torch.save(model.state_dict(), "best_model.pth")
        print(f"Saved best model (acc={acc:.2f}%)")

writer.close()
print(f"Training complete. Best accuracy: {best_acc:.2f}%")
