# 导入Python内置库，不需要额外安装任何包
import os
import shutil
import random

# -------------------------- 【小白必看：在这里修改参数】 --------------------------
# 数据集根目录（和你提供的路径完全一致，不用改）
dataset_root = r"D:\deeplearning\ultralytics-8.3.163\datasets\weld-plate-weld-dataset"

# 数据集划分比例：训练集:验证集:测试集，三个数加起来必须等于1
train_ratio = 0.7  # 70% 用于训练
val_ratio = 0.2  # 20% 用于验证
test_ratio = 0.1  # 10% 用于测试

# 支持的图片格式（如果有其他格式，在这里添加即可）
image_extensions = (".png", ".jpg", ".jpeg", ".bmp")


# -----------------------------------------------------------------------------------

def main():
    # ====================== 第一步：创建所有需要的子文件夹 ======================
    print("=" * 60)
    print("正在创建目标文件夹...")

    # 定义所有需要创建的子文件夹路径
    folders_to_create = [
        os.path.join(dataset_root, "images", "train"),
        os.path.join(dataset_root, "images", "val"),
        os.path.join(dataset_root, "images", "test"),
        os.path.join(dataset_root, "labels", "train"),
        os.path.join(dataset_root, "labels", "val"),
        os.path.join(dataset_root, "labels", "test")
    ]

    # 循环创建文件夹，如果已经存在也不会报错
    for folder in folders_to_create:
        os.makedirs(folder, exist_ok=True)
        print(f"✅ 文件夹已准备好：{folder}")

    # ====================== 第二步：扫描并验证图片-标签对 ======================
    print("\n" + "=" * 60)
    print("正在扫描图片和标签文件...")

    # 源文件夹路径（图片和标签都在根目录下的images和labels文件夹里）
    source_images_folder = os.path.join(dataset_root, "images")
    source_labels_folder = os.path.join(dataset_root, "labels")

    # 存储所有有效的（图片路径+标签路径+文件名前缀）
    valid_pairs = []

    # 遍历源图片文件夹中的所有文件
    for filename in os.listdir(source_images_folder):
        # 只处理图片文件（忽略文件夹和其他类型的文件）
        if filename.lower().endswith(image_extensions):
            # 获取文件名前缀（不带扩展名），例如 "a1.png" -> "a1"
            file_basename = os.path.splitext(filename)[0]
            # 对应的标签文件名应该是 "a1.txt"
            label_filename = f"{file_basename}.txt"

            # 构建完整的文件路径
            image_full_path = os.path.join(source_images_folder, filename)
            label_full_path = os.path.join(source_labels_folder, label_filename)

            # 检查对应的标签文件是否存在
            if os.path.isfile(label_full_path):
                # 如果图片和标签都存在，就把这对文件加入有效列表
                valid_pairs.append((image_full_path, label_full_path, file_basename))
            else:
                print(f"⚠️  警告：图片 {filename} 没有找到对应的标签文件 {label_filename}，已跳过")

    # 检查是否找到了有效数据
    if not valid_pairs:
        print("❌ 错误：没有找到任何有效的图片-标签对！")
        return

    total_count = len(valid_pairs)
    print(f"\n✅ 扫描完成！共找到 {total_count} 对有效的图片和标签")

    # ====================== 第三步：随机打乱并划分数据集 ======================
    print("\n" + "=" * 60)
    print("正在打乱并划分数据集...")

    # 固定随机种子，保证每次运行划分结果都一样
    # 如果你想换一种划分方式，把42改成其他任意数字即可
    random.seed(42)
    # 随机打乱所有数据对的顺序
    random.shuffle(valid_pairs)

    # 计算每个数据集应该包含的样本数量
    train_count = int(total_count * train_ratio)
    val_count = int(total_count * val_ratio)
    # 测试集数量用剩下的，避免因为四舍五入导致总数不对
    test_count = total_count - train_count - val_count

    # 按照计算好的数量进行划分
    train_set = valid_pairs[:train_count]
    val_set = valid_pairs[train_count:train_count + val_count]
    test_set = valid_pairs[train_count + val_count:]

    # 打印划分结果
    print(f"📊 划分结果统计：")
    print(f"   训练集：{train_count} 对 ({train_ratio * 100:.1f}%)")
    print(f"   验证集：{val_count} 对 ({val_ratio * 100:.1f}%)")
    print(f"   测试集：{test_count} 对 ({test_ratio * 100:.1f}%)")

    # ====================== 第四步：移动文件到对应文件夹 ======================
    print("\n" + "=" * 60)
    print("开始移动文件...")

    # 定义一个辅助函数，用来移动一个数据集的所有文件
    def move_dataset(dataset, dataset_name, target_image_folder, target_label_folder):
        print(f"\n📂 正在移动 {dataset_name} 集 ({len(dataset)} 对)...")
        success_count = 0

        # 遍历数据集中的每一对文件
        for i, (image_path, label_path, basename) in enumerate(dataset, 1):
            try:
                # 获取图片文件的扩展名（.png/.jpg等）
                image_ext = os.path.splitext(image_path)[1]

                # 构建目标文件路径
                target_image_path = os.path.join(target_image_folder, basename + image_ext)
                target_label_path = os.path.join(target_label_folder, basename + ".txt")

                # 移动图片和标签文件（shutil.move会保留文件的所有属性）
                shutil.move(image_path, target_image_path)
                shutil.move(label_path, target_label_path)

                success_count += 1

                # 显示简单的进度条（不用额外库）
                progress = int(i / len(dataset) * 50)
                bar = "█" * progress + " " * (50 - progress)
                print(f"\r   进度：|{bar}| {i}/{len(dataset)}", end="")

            except Exception as e:
                print(f"\n❌  移动失败：{basename}，错误信息：{str(e)}")

        # 换行并显示该数据集的移动结果
        print(f"\n✅ {dataset_name} 集移动完成！成功移动 {success_count} 对")
        return success_count

    # 分别移动训练集、验证集和测试集
    total_success = 0
    total_success += move_dataset(
        train_set, "训练",
        os.path.join(dataset_root, "images", "train"),
        os.path.join(dataset_root, "labels", "train")
    )

    total_success += move_dataset(
        val_set, "验证",
        os.path.join(dataset_root, "images", "val"),
        os.path.join(dataset_root, "labels", "val")
    )

    total_success += move_dataset(
        test_set, "测试",
        os.path.join(dataset_root, "images", "test"),
        os.path.join(dataset_root, "labels", "test")
    )

    # ====================== 第五步：显示最终结果 ======================
    print("\n" + "=" * 60)
    print("🎉 数据集划分全部完成！")
    print(f"📊 总计成功移动：{total_success} 对图片和标签")
    print(f"📍 数据集根目录：{dataset_root}")
    print("=" * 60)
    print("\n💡 重要提示：")
    print("   1. 原文件已经被移动到对应的train/val/test文件夹中")
    print("   2. 根目录下的images和labels文件夹现在是空的")
    print("   3. 每次运行划分结果都一样（因为设置了random.seed(42)）")
    print("   4. 如果想重新划分，需要先把所有文件移回根目录的images和labels文件夹")


# 程序入口（Python脚本的标准写法）
if __name__ == "__main__":
    main()