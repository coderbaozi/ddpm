import torch
import pathlib
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import transforms
from torch.utils.data.dataset import Dataset
from PIL import Image
from typing import Tuple

TARGET_DIR = "data"
BATCH_SIZE = 128
IMG_SIZE = 64

class CartoonDataset(Dataset):
    def __init__(self, targ_dir: str, transform=None) -> None:
        self.root = pathlib.Path(targ_dir)
        self.transform = transform
        self.paths = list(self.root.glob("*.jpg"))

    def load_image(self, index: int) -> Image.Image:
        "Opens an image via a path and returns it."
        image_path = self.paths[index]
        return Image.open(image_path).convert("RGB")

    def __len__(self) -> int:
        "Returns the total number of samples."
        return len(self.paths)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        img = self.load_image(index)
        if self.transform:
            return self.transform(img)
        else:
            return img


def load_data():
    data_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        # transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) # 归一化到 [-1, 1]
    ])
    dataset = CartoonDataset(targ_dir=TARGET_DIR,transform=data_transform)
    train_dataloader = DataLoader(dataset=dataset, 
                                  batch_size=BATCH_SIZE, 
                                  shuffle=True,
                                  num_workers=0)
    return train_dataloader

def show_tensor_image():
    dataset = load_data()
    image = next(iter(dataset))
    print(image,image.shape)

show_tensor_image()