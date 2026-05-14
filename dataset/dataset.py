import os
import torch
from torch.utils.data import Dataset
from torchvision.transforms import Compose, ToTensor, Resize, Normalize
import PIL

class CelebADataset(Dataset):
    def __init__(self, img_folder_path, mode="train", img_size=(256, 256), split_ratio=0.8):
        super().__init__()
        self.img_folder_path = img_folder_path
        self.img_size = img_size
        
        imgs_paths = os.listdir(img_folder_path)
        split_idx = int(split_ratio * len(imgs_paths))
        
        if mode == "train":
            self.imgs_paths = imgs_paths[:split_idx]
        else:
            self.imgs_paths = imgs_paths[split_idx:]
            
        self.transform = self.get_transform()
        
    def get_transform(self):
        return Compose([
            Resize(self.img_size),
            ToTensor(),
            Normalize(std=(0.5, 0.5, 0.5), mean=(0.5, 0.5, 0.5))
        ])
    
    def get_mask(self, img_shape):
        c, h, w = img_shape
        mask = torch.ones((1, h, w))
        # Provide a centered mask
        mask[:, h//4 : h//4 + h//2, w//4 : w//4 + w//2] = 0
        return mask
    
    def __len__(self):
        return len(self.imgs_paths)
    
    def __getitem__(self, index):
        img_id = self.imgs_paths[index]
        img_path = os.path.join(self.img_folder_path, img_id)
        img = PIL.Image.open(img_path).convert("RGB")
        
        if self.transform:
            img = self.transform(img)

        mask = self.get_mask(img.shape)
        # The conditional image has random noise in the masked area
        cond_mask = img * (1 - mask) + torch.randn_like(img) * mask

        return {
            "gt_img": img,
            "mask": mask,
            "cond_mask": cond_mask
        }
