import torch
from torch import nn
from src.models.unet import Unet

def get_betas(start=1e-5, end=0.02, steps=100):
    return torch.linspace(start, end, steps, dtype=torch.float32)

def get_alpha_cumprod(betas):
    alpha = 1 - betas
    return alpha, torch.cumprod(alpha, dim=0)

def get_index_from_list(vals, index):
    return torch.gather(input=vals, index=index, dim=0)

class GaussianDiffusion(nn.Module):
    def __init__(self, pe_dim=32, iteration=20):
        super().__init__()
        self.betas = get_betas(steps=iteration)
        alpha, alpha_cumprod = get_alpha_cumprod(self.betas)
        alpha_cumprod_prev = torch.cat((torch.tensor([1.0]), alpha_cumprod[:-1]))
        
        self.diff_model = Unet(pe_dim=pe_dim)
        self.iteration = iteration
        
        self.register_buffer('alpha', alpha)
        self.register_buffer('alpha_cumprod', alpha_cumprod)
        
        # Precalculations for posterior q(x_{t-1} | x_t, x_0)
        self.register_buffer('posterior_variance', self.betas * (1. - alpha_cumprod_prev) / (1. - alpha_cumprod))
        self.register_buffer('posterior_log_variance_clipped', torch.log(self.posterior_variance.clamp(min=1e-20)))
        self.register_buffer('posterior_mean_coef1', self.betas * torch.sqrt(alpha_cumprod_prev) / (1. - alpha_cumprod))
        self.register_buffer('posterior_mean_coef2', (1. - alpha_cumprod_prev) * torch.sqrt(alpha) / (1. - alpha_cumprod))

        # Precalculations for predict_start_from_noise
        self.register_buffer('sqrt_recip_gammas', torch.sqrt(1. / alpha_cumprod))
        self.register_buffer('sqrt_recipm1_gammas', torch.sqrt(1. / alpha_cumprod - 1))

    def q_sample(self, y0, sample_gamma, noise=None):
        if noise is None:
            noise = torch.randn_like(y0)
        sample_gamma = sample_gamma.view(y0.shape[0], -1)[:, :, None, None]
        yt = torch.sqrt(sample_gamma) * y0 + torch.sqrt(1 - sample_gamma) * noise
        return yt, noise
    
    def predict_start_from_noise(self, yt, t, noise):
        sqrt_recip_gammas_t = get_index_from_list(self.sqrt_recip_gammas, t).view(-1, 1, 1, 1)
        sqrt_recipm1_gammas_t = get_index_from_list(self.sqrt_recipm1_gammas, t).view(-1, 1, 1, 1)
        return sqrt_recip_gammas_t * yt - sqrt_recipm1_gammas_t * noise

    def q_posterior(self, y_0_hat, y_t, t):
        posterior_mean = (
            get_index_from_list(self.posterior_mean_coef1, t, y_t.shape) * y_0_hat +
            get_index_from_list(self.posterior_mean_coef2, t, y_t.shape) * y_t
        )
        posterior_log_variance_clipped = get_index_from_list(self.posterior_log_variance_clipped, t, y_t.shape)
        return posterior_mean, posterior_log_variance_clipped

    def p_mean_variance(self, yt, t, y_cond):
        noise_level = get_index_from_list(self.alpha_cumprod, t, x_shape=(1, 1)).to(yt.device)
        predicted_noise = self.diff_model(torch.cat([y_cond, yt], dim=1), noise_level)
        y0_hat = self.predict_start_from_noise(yt, t, predicted_noise)
        y0_hat.clamp_(-1., 1.)
        
        mean, posterior_log_variance = self.q_posterior(y_0_hat=y0_hat, y_t=yt, t=t)
        return mean, posterior_log_variance
    
    def p_sample(self, yt, t, y_cond):
        mean, log_variance = self.p_mean_variance(yt, t, y_cond)
        noise = torch.randn_like(yt)
        nonzero_mask = (t != 0).float().view(-1, *([1] * (len(yt.shape) - 1)))
        return mean + nonzero_mask * (0.5 * log_variance).exp() * noise
    
    def restoration(self, y_cond, y_t=None, y_0=None, mask=None, sample_num=8):
        b, *_ = y_cond.shape
        y_t = y_t if y_t is not None else torch.randn_like(y_cond)
        visuals = [y_t]
        sample_inter = self.iteration // sample_num

        for i in reversed(range(0, self.iteration)):
            t = torch.full((b,), i, device=y_cond.device, dtype=torch.long)
            y_t = self.p_sample(y_t, t, y_cond)
            if mask is not None and y_0 is not None:
                # Keep ground truth where mask == 1, update generating region
                y_t = y_0 * mask + (1. - mask) * y_t

            if i % sample_inter == 0:
                visuals.append(y_t)

        return y_t, torch.stack(visuals)
        
    def forward(self, y0, y_cond, mask, time_step=None):
        b, *_ = y0.shape
        t = torch.randint(1, self.iteration, (b,), device=y0.device).long()
        
        gamma_t1 = get_index_from_list(self.alpha_cumprod, t-1)
        sqrt_gamma_t2 = get_index_from_list(self.alpha_cumprod, t)
        
        sample_gamma = (sqrt_gamma_t2 - gamma_t1) * torch.rand((b,), device=y0.device) + gamma_t1
        
        yt, noise = self.q_sample(y0, sample_gamma)
        
        if mask is not None:
            noise_pred = self.diff_model(torch.cat([y_cond, yt * (1.-mask) + mask * y0], dim=1), sample_gamma)
            loss = torch.nn.functional.mse_loss((1.-mask) * noise, (1.-mask) * noise_pred)
        else:
            noise_pred = self.diff_model(torch.cat([y_cond, yt], dim=1), sample_gamma)
            loss = torch.nn.functional.mse_loss(noise, noise_pred)
            
        return loss
