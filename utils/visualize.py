import matplotlib.pyplot as plt
import torch
import numpy as np
from torchvision import transforms

def show_tensor_image(image, show=True):
    reverse_transforms = transforms.Compose([
        transforms.Lambda(lambda t: (t + 1) / 2),
        transforms.Lambda(lambda t: t.permute(1, 2, 0)), # CHW to HWC
        transforms.Lambda(lambda t: t * 255.),
        transforms.Lambda(lambda t: t.numpy().astype(np.uint8)),
        transforms.ToPILImage(),
    ])

    if len(image.shape) == 4:
        image = image[0, :, :, :]
        
    if show:
        plt.imshow(reverse_transforms(image.cpu()))

def inference(model, test_sample, device):
    model.eval()
    with torch.no_grad():
        output, visuals = model.restoration(
            y_cond=test_sample['cond_mask'].unsqueeze(0).to(device),
            y_t=test_sample['cond_mask'].unsqueeze(0).to(device),
            y_0=test_sample['gt_img'].unsqueeze(0).to(device),
            mask=test_sample['mask'].unsqueeze(0).to(device)
        )
    return output, visuals
