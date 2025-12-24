import os
import argparse
import torch
from torchvision.utils import save_image, make_grid

from model.unet import UNet
from utils.diffusion import Diffusion

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

def generate(checkpoint_path: str, num_samples: int = 16, outdir: str = "samples", img_size: int = 64, device: str = None):
    """从已训练的 UNet 模型生成样本并保存到磁盘，用于验证模型效果。

    参数:
    - checkpoint_path: 训练得到的 `checkpoint_epoch_*.pth` 路径
    - num_samples: 生成样本数量
    - outdir: 输出目录
    - img_size: 生成图像大小（需与训练一致）
    - device: 设备，如 'cuda' 或 'cpu'（默认自动检测）
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(outdir, exist_ok=True)

    # 1) 构建模型与扩散器
    model = UNet().to(device)
    diffusion = Diffusion(img_size=img_size, device=device)

    # 2) 加载 checkpoint
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    # 3) 采样生成
    samples_uint8 = diffusion.sample(model, num_samples)  # [N, 3, H, W], uint8, 0..255

    # 转为 float 0..1 以便保存
    samples = samples_uint8.float() / 255.0

    # 4) 分别保存与保存拼图网格
    for i in range(num_samples):
        save_image(samples[i], os.path.join(outdir, f"sample_{i:03d}.png"))

    grid = make_grid(samples, nrow=int(max(1, num_samples ** 0.5)))
    save_image(grid, os.path.join(outdir, "grid.png"))

    print(f"生成完成，共保存 {num_samples} 张样本，网格图保存为 {os.path.join(outdir, 'grid.png')}，设备: {device}")


def main():
    parser = argparse.ArgumentParser(description="DDPM 生成/验证脚本")
    parser.add_argument("--generate", action="store_true", help="执行生成以验证模型效果")
    parser.add_argument("--checkpoint", type=str, default="checkpoint_epoch_299.pth", help="checkpoint 路径")
    parser.add_argument("--num", type=int, default=16, help="生成样本数量")
    parser.add_argument("--outdir", type=str, default="samples", help="输出目录")
    parser.add_argument("--img_size", type=int, default=64, help="图像大小（需与训练一致）")
    parser.add_argument("--device", type=str, default=None, help="运行设备，如 cuda/cpu（默认自动）")

    args = parser.parse_args()

    if args.generate:
        generate(
            checkpoint_path=args.checkpoint,
            num_samples=args.num,
            outdir=args.outdir,
            img_size=args.img_size,
            device=args.device,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
