import torch
from torch import nn
import math

class Block(nn.Module):
    def __init__(self, in_chans, out_chans, time_emb_dim, encode=True):
        super().__init__()
        self.encode = encode
        self.time_mlp = nn.Linear(time_emb_dim, out_chans)
        
        if encode:
            self.conv1 = nn.Conv2d(in_chans, out_chans, 3, padding=1)
            self.transform = nn.Conv2d(out_chans, out_chans, 4, 2, 1)
        else:
            self.conv1 = nn.Conv2d(2 * in_chans, out_chans, 3, padding=1)
            self.transform = nn.ConvTranspose2d(out_chans, out_chans, 4, 2, 1)

        self.conv2 = nn.Conv2d(out_chans, out_chans, 3, padding=1)
        self.bnorm1 = nn.BatchNorm2d(out_chans)
        self.bnorm2 = nn.BatchNorm2d(out_chans)
        self.relu = nn.ReLU()

    def forward(self, x, t, x2=None):
        if not self.encode:
            x = torch.cat((x, x2), dim=1)

        h = self.bnorm1(self.relu(self.conv1(x)))
        time_emb = self.relu(self.time_mlp(t))
        time_emb = time_emb[(..., ) + (None, ) * 2]
        h = h + time_emb
        h = self.bnorm2(self.relu(self.conv2(h)))
        return self.transform(h)


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class Unet(nn.Module):
    def __init__(self, pe_dim=32, scale=[64, 128, 256, 512, 1024]):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(pe_dim),
            nn.Linear(pe_dim, pe_dim),
            nn.ReLU()
        )
        # Using 6 input channels because of conditioning img (3) + mask (3) or similar logic
        self.conv1 = nn.Conv2d(in_channels=6, out_channels=scale[0], kernel_size=3, padding="same")
        self.encode = nn.ModuleList([Block(in_chans=scale[i], out_chans=scale[i+1], time_emb_dim=pe_dim, encode=True) for i in range(len(scale)-1)])
        self.decode = nn.ModuleList([Block(in_chans=scale[i], out_chans=scale[i-1], time_emb_dim=pe_dim, encode=False) for i in range(len(scale)-1, 0, -1)])
        self.return_size = nn.Conv2d(in_channels=scale[0], out_channels=3, kernel_size=1)

    def forward(self, x, timestep):
        t = self.time_mlp(timestep)
        x = self.conv1(x)
        encode_val = []
        for down in self.encode:
            x = down(x, t)
            encode_val.append(x)

        for up in self.decode:
            residual_x = encode_val.pop()
            x = up(x, t, residual_x)
            
        return self.return_size(x)
