# Image Inpainting using Denoising Diffusion Probabilistic Models (DDPM)

This repository contains a complete pipeline for solving Image Inpainting tasks using Denoising Diffusion Probabilistic Models (DDPM). The implementation is built from scratch using PyTorch and trained on the CelebA dataset.

---

## 📁 Project Structure

```text
.
├── main.py                     # Entry point for training
├── README.md                   # Documentation
└── src/
    ├── dataset/
    │   └── dataset.py          # Custom CelebA dataset loader and masking logic
    ├── models/
    │   ├── diffusion.py        # DDPM core: forward/reverse processes, loss functions
    │   └── unet.py             # U-Net architecture with time embeddings
    ├── training/
    │   └── trainer.py          # Training loop and validation logic
    └── utils/
        └── visualize.py        # Visualization utilities for inferences
```

---

## 🧠 Theoretical Background

Denoising Diffusion Probabilistic Models (DDPMs) are a class of generative models that learn a data distribution by iteratively adding noise to the data (forward process) and then learning to reverse this process (denoising process) to construct desired data samples from pure noise.

### 1. Forward Process (Diffusion)
In the forward process, Gaussian noise is gradually added to the input image $`\mathbf{x}_0`$ over $`T`$ steps according to a variance schedule $`\beta_1, \dots, \beta_T`$. 

The transition distribution is defined as:

$$
q(\mathbf{x}_t \vert \mathbf{x}_{t-1}) = \mathcal{N}(\mathbf{x}_t; \sqrt{1 - \beta_t} \mathbf{x}_{t-1}, \beta_t \mathbf{I})
$$

A useful property of the forward process is that we can sample $`\mathbf{x}_t`$ directly from $`\mathbf{x}_0`$ without iterating step-by-step:

$$
q(\mathbf{x}_t \vert \mathbf{x}_0) = \mathcal{N}(\mathbf{x}_t; \sqrt{\bar{\alpha}_t} \mathbf{x}_0, (1 - \bar{\alpha}_t) \mathbf{I})
$$

where $`\alpha_t = 1 - \beta_t`$ and $`\bar{\alpha}_t = \prod_{s=1}^t \alpha_s`$.

Thus, a noisy sample $`\mathbf{x}_t`$ can be constructed as:

$$
\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon} \quad \text{where} \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})
$$

### 2. Reverse Process (Denoising)
The reverse process is a learned parameterized Markov chain starting from pure noise $`p(\mathbf{x}_T) = \mathcal{N}(\mathbf{x}_T; \mathbf{0}, \mathbf{I})`$.

$$
p_\theta(\mathbf{x}_{t-1} \vert \mathbf{x}_t) = \mathcal{N}(\mathbf{x}_{t-1}; \boldsymbol{\mu}_\theta(\mathbf{x}_t, t), \boldsymbol{\Sigma}_\theta(\mathbf{x}_t, t))
$$

A neural network (typically a U-Net) is trained to predict the noise $`\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)`$ that was added to the sample $`\mathbf{x}_t`$. The mean $`\boldsymbol{\mu}_\theta`$ can be expressed in terms of the predicted noise:

$$
\boldsymbol{\mu}_\theta(\mathbf{x}_t, t) = \frac{1}{\sqrt{\alpha_t}} \left( \mathbf{x}_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}} \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) \right)
$$

### 3. Application to Image Inpainting
For the task of image inpainting, we want to reconstruct missing regions of an image based on the known context. In our approach, we condition the U-Net predictor on both the **Time Embedding** $`t`$ and a **Conditional Image** $`\mathbf{y}_{cond}`$.

The model input is modified to take a concatenation of:
1. Noisy image $`\mathbf{x}_t`$
2. Conditional image $`\mathbf{y}_{cond}`$ (the masked version of the ground truth).
   
The model is trained using a Mean Squared Error (MSE) objective function focusing mostly on restoring the missing regions defined by a specific `mask`:

$$
\mathcal{L} = \mathbb{E}_{t, \mathbf{x}_0, \boldsymbol{\epsilon}} \left[ \| \mathbf{M} \odot (\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_{t}, t, \mathbf{y}_{cond})) \|^2 \right]
$$

*Where $`\mathbf{M}`$ is the binary mask (1 for missing regions to inpaint, 0 otherwise).*

---

## 🏗️ Model Architecture (U-Net)

The core backbone is based on a standard **U-Net** modified appropriately to support temporal embeddings.

1. **Sinusoidal Positional Embeddings**: To inform the network about the current diffusion step $`t`$, we compute continuous sinusoidal features which are passed through Multi-Layer Perceptrons (MLPs). This time embedding vector is then injected (added) into the intermediate feature maps of the ResNet blocks.
2. **Encoder**: A series of 2D Convolutions combined with Batch Normalizations and ReLU activations. The resolution decreases progressively.
3. **Conditioning Concatenation**: The network receives an input of 6 channels $\rightarrow$ Context/Conditional Mask (3 channels) + Noisy latent (3 channels).
4. **Decoder**: Transposed convolutions are used to upsample the spatial resolution in combination with skip-connections from the encoding phase to preserve fine-grained structural details.

---

## 🚀 Setup & Usage

### 1. Requirements

Ensure you have PyTorch and associated image processing tools installed:
```bash
pip install torch torchvision numpy matplotlib
```

### 2. Dataset Preparation
Create the following directory structure and download the CelebA dataset into it:
```text
archive/img_align_celeba/img_align_celeba/
    ├── 000001.jpg
    ├── 000002.jpg
    └── ...
```

### 3. Training
Start the model training routine directly via the main entry script. The process uses your accelerator (CUDA) natively if available.
```bash
python main.py
```

### 4. Inference / Restoration
To visualize and run tests, you can use the functions provided in `src/utils/visualize.py` passing your trained instance of `GaussianDiffusion` model and testing conditional targets over your dataloaders.
