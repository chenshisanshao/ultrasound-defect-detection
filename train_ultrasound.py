"""
超声相控阵成像缺陷检测 - YOLO11n 训练脚本
============================================

应用场景：超声相控阵(Phased Array)成像缺陷预测
关键特点：
  - 图像左侧带有深度坐标尺，缺陷类型由其深度位置决定
  - 图像尺寸不一致（1013-1195 × 536-662）
  - 6类缺陷，存在严重的类别不平衡

训练策略：
  1. flipud=0.0 — 禁止垂直翻转（深度决定类别，翻转会破坏深度关系）
  2. rect=True — 保持原始宽高比，保护深度坐标比例
  3. copy_paste=0.3 — 缓解类别不平衡（对少样本类别复制粘贴）
  4. mixup=0.1 — 混合增强，提高泛化性
  5. cls=1.0 — 提高分类损失权重，改善少样本类的分类
  6. label_smoothing=0.1 — 标签平滑，缓解过拟合
  7. 200 epoch + early stopping patience=30
  8. close_mosaic=15 — 最后15轮关闭mosaic进行精调

使用方法：
  python train_ultrasound.py
"""

from ultralytics import YOLO


if __name__ == '__main__':
    # ============================================================
    # 1. 加载预训练模型
    # ============================================================
    # 方式A：从官方预训练权重开始（推荐首次训练）
    model = YOLO(r"yolo11n.pt")

    # 方式B：从上次训练的最佳权重继续训练（取消注释即可）
    # model = YOLO(r"results\weld-plate-steel-yolo11n-V2\weights\best.pt")

    # ============================================================
    # 2. 训练配置
    # ============================================================
    model.train(
        # ---- 数据 ----
        data=r"weld-plate-steel.yaml",           # 数据集配置文件
        imgsz=640,                                # 输入图像尺寸
        batch=-1,                                 # 自动批大小（根据GPU显存）
        cache="ram",                              # 数据集缓存到RAM加速
        workers=2,                                # 数据加载线程数

        # ---- 训练轮次 ----
        epochs=200,                               # 最大训练轮次
        patience=30,                              # 早停耐心值（mAP连续30轮不提升则停止）
        close_mosaic=15,                          # 最后15轮关闭mosaic增强

        # ---- 宽高比保留（关键！） ----
        # rect=True 保持原始宽高比，通过letterbox填充到统一尺寸
        # 这对于保持深度坐标比例非常重要，因为图像左侧有深度坐标尺
        rect=True,

        # ---- 增强策略 ----
        flipud=0.0,          # 【关键】禁止垂直翻转！深度决定类别
        fliplr=0.5,          # 水平翻转保持（缺陷水平位置不影响分类）
        mosaic=1.0,          # Mosaic增强
        mixup=0.1,           # Mixup增强，提高泛化性
        copy_paste=0.3,      # 【关键】复制粘贴增强，缓解类别不平衡
        scale=0.5,           # 尺度变化范围
        translate=0.1,       # 平移增强
        hsv_h=0.015,         # 色调变化
        hsv_s=0.7,           # 饱和度变化
        hsv_v=0.4,           # 明度变化
        degrees=0.0,         # 不旋转（旋转会破坏深度坐标的方向）
        shear=0.0,           # 不剪切
        perspective=0.0,     # 不透视变换
        erasing=0.4,         # Random erasing增强
        auto_augment="randaugment",  # 自动增强

        # ---- 损失函数 ----
        box=7.5,             # Box损失权重
        cls=1.0,             # 【关键】提高分类损失权重（默认0.5）帮助少样本类
        dfl=1.5,             # DFL损失权重
        label_smoothing=0.1, # 标签平滑，缓解过拟合和类别不平衡

        # ---- 优化器 ----
        optimizer="AdamW",   # AdamW优化器（比SGD收敛更快）
        lr0=0.001,           # 初始学习率（AdamW推荐0.001）
        lrf=0.01,            # 最终学习率比例
        momentum=0.937,      # SGD动量（AdamW也会使用）
        weight_decay=0.0005, # 权重衰减
        warmup_epochs=3,     # 预热轮次
        warmup_momentum=0.8, # 预热动量
        warmup_bias_lr=0.1,  # 预热偏置学习率

        # ---- 其他 ----
        seed=42,             # 随机种子
        deterministic=True,  # 确定性训练
        amp=True,            # 混合精度训练
        val=True,            # 每个epoch后验证
        plots=True,          # 生成训练曲线和图表
        save=True,           # 保存checkpoint
        save_period=10,      # 每10轮保存一次中间权重
        project="results",   # 保存路径
        name="ultrasound-yolo11n-V3",  # 实验名称
        exist_ok=False,      # 不覆盖已存在的同名目录
    )
