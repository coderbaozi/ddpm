import torch
from tqdm import tqdm
from dataset.dataloader import load_data
from model.unet import UNet
from torch import nn
from torch.optim import AdamW
from utils.diffusion import Diffusion
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

def train():
    dataloader = load_data()
    model = UNet().to(device)
    mse = nn.MSELoss()
    optimizer = AdamW(model.parameters(), lr=3e-4)
    diffusion = Diffusion(img_size=64, device=device)
    epochs = 1000

    for epoch in range(epochs):
        pbar = tqdm(dataloader)
        for i, images in enumerate(pbar):
            images = images.to(device)
            t = diffusion.sample_timesteps(images.shape[0]).to(device)
            x_t, noise = diffusion.noise_images(images, t)
            
            predicted_noise = model(x_t, t)
            
            loss = mse(noise, predicted_noise)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            pbar.set_postfix(MSE=loss.item())

        if (epoch + 1) % 100 == 0:  
            save_path = f"checkpoints/checkpoint_epoch_{epoch}.pth"
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            }
            torch.save(checkpoint, save_path)
            print(f"Saved checkpoint at epoch {epoch}")

if __name__ == "__main__":
    train()