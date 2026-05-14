# Image Inpainting Repo

This repository contains a complete pipeline for solving Image Inpainting tasks using Denoising Diffusion Probabilistic Models (DDPM).

## Structure
- `src/dataset`: Handles custom loading of CelebA mask and gt images.
- `src/models`: UNet and GaussianDiffusion definition logic.
- `src/training`: The main training loop.
- `src/utils`: Helper functions for visualization.

## Usage
Simply run `python main.py` to start training.