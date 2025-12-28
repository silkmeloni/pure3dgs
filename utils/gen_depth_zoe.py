import torch
import os
import argparse
from PIL import Image
import numpy as np
import cv2
from tqdm import tqdm

# === 设备配置 ===
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def get_args():
    parser = argparse.ArgumentParser(description="使用 ZoeDepth 批量生成深度图")

    # 添加命令行参数
    parser.add_argument(
        "--input_dir", "-i",
        type=str,
        required=True,
        help="输入图片文件夹路径 (例如: ./images)"
    )
    parser.add_argument(
        "--output_dir", "-o",
        type=str,
        required=True,
        help="输出文件夹路径 (例如: ./output)"
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="ZoeD_N",
        choices=["ZoeD_N", "ZoeD_K", "ZoeD_NK"],
        help="选择模型版本: ZoeD_N (室内外通用), ZoeD_K (室外自动驾驶), ZoeD_NK (混合)"
    )

    return parser.parse_args()


def process_dataset(input_dir, output_dir, model_name):
    # 1. 加载 ZoeDepth 模型
    print(f"正在加载模型 {model_name} 到 {DEVICE}...")
    # 注意：首次运行会自动下载模型权重
    model = torch.hub.load("isl-org/ZoeDepth", model_name, pretrained=True).to(DEVICE)
    model.eval()
    print("模型加载完成。")

    # 2. 准备输出子目录
    raw_dir = os.path.join(output_dir, 'raw_16bit')  # 存放给算法用的高精度深度
    vis_dir = os.path.join(output_dir, 'visualization')  # 存放可视化的伪彩色图

    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)

    # 3. 检查输入文件夹
    if not os.path.exists(input_dir):
        print(f"错误: 输入文件夹 '{input_dir}' 不存在！")
        return

    image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

    if len(image_files) == 0:
        print(f"警告: 文件夹 '{input_dir}' 中没有找到图片文件。")
        return

    print(f"开始处理 {len(image_files)} 张图片...")
    print(f"输入: {input_dir}")
    print(f"输出: {output_dir}")

    # 4. 批量推理
    for img_name in tqdm(image_files):
        img_path = os.path.join(input_dir, img_name)
        save_name = os.path.splitext(img_name)[0] + ".png"

        try:
            # 读取图片
            image = Image.open(img_path).convert("RGB")

            # --- 推理 ---
            with torch.no_grad():
                # infer_pil 返回 Metric Depth (单位：米)
                depth_tensor = model.infer_pil(image)

                # --- 保存原始深度 (16-bit PNG) ---
            # 这里的逻辑是：将深度值乘以 1000 保存为整数。
            # 读取时：pixel_value / 1000.0 = depth_in_meters
            depth_numpy = depth_tensor
            depth_16bit = (depth_numpy * 1000).astype(np.uint16)
            cv2.imwrite(os.path.join(raw_dir, save_name), depth_16bit)

            # --- 保存可视化深度 (伪彩色) ---
            from matplotlib import pyplot as plt
            # 归一化到 0-1 之间以便绘图
            depth_normalized = (depth_numpy - depth_numpy.min()) / (depth_numpy.max() - depth_numpy.min() + 1e-6)
            # 使用 'magma' 配色方案 (黑-紫-橙-白，对比度高)
            colored_map = plt.get_cmap('magma')(depth_normalized)[:, :, :3]
            colored_img = (colored_map * 255).astype(np.uint8)
            # 转换为 BGR 给 OpenCV 保存
            colored_img = cv2.cvtColor(colored_img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(vis_dir, save_name), colored_img)

        except Exception as e:
            print(f"处理图片 {img_name} 时出错: {e}")

    print("全部处理完成！")


if __name__ == '__main__':
    args = get_args()
    process_dataset(args.input_dir, args.output_dir, args.model)