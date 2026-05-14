import torch
from torch import nn

def mae(input, target):
    with torch.no_grad():
        loss = nn.L1Loss()
        output = loss(input, target)
    return output

class Trainer:
    def __init__(self, train_dataloader, val_dataloader, model, optimizer, epoch, device):
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.model = model
        self.optimizer = optimizer
        self.epoch = epoch
        self.device = device

    def train_step(self):
        losses = []
        self.model.train()
        for images in self.train_dataloader:
            gt_img = images["gt_img"].to(self.device)
            mask = images["mask"].to(self.device)
            img_cond = images["cond_mask"].to(self.device)

            self.optimizer.zero_grad()
            loss = self.model(gt_img, img_cond, mask, 100)
            loss.backward()
            losses.append(loss.item())
            self.optimizer.step()
            
        return sum(losses) / len(losses) if losses else 0
    
    def val_step(self):
        losses = []
        metrics = []
        self.model.eval()
        with torch.no_grad():
            for images in self.val_dataloader:
                gt_img = images["gt_img"].to(self.device)
                mask = images["mask"].to(self.device)
                img_cond = images["cond_mask"].to(self.device)

                loss = self.model(gt_img, img_cond, mask)
                losses.append(loss.item())

                output, _ = self.model.restoration(
                    y_cond=img_cond, y_t=img_cond, y_0=gt_img, mask=mask, sample_num=8
                )
                mae_score = mae(gt_img, output)
                metrics.append(mae_score.item())

        return sum(losses) / len(losses) if losses else 0, sum(metrics) / len(metrics) if metrics else 0
    
    def train(self):
        for i in range(self.epoch):
            train_loss = self.train_step()
            val_loss, val_mae = self.val_step()
            print(f"Epoch {i+1:03d}/{self.epoch:03d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val MAE: {val_mae:.4f}")
