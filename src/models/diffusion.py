"""Gaussian diffusion utilities: schedule, forward process, DDIM sampling.

This module contains no neural networks — only the mathematical operations
for the diffusion process. The denoising network is defined separately.

References:
    - Ho et al. (2020) "Denoising Diffusion Probabilistic Models" (DDPM)
    - Nichol & Dhariwal (2021) "Improved DDPMs" (cosine schedule)
    - Song et al. (2020) "Denoising Diffusion Implicit Models" (DDIM)
"""
import math
import torch
import torch.nn.functional as F


def cosine_schedule(T, s=0.008):
    """Cosine noise schedule (Nichol & Dhariwal, 2021).

    Defines alpha_bar_t = (cos((t/T + s) / (1 + s) * pi/2))^2 / (cos(s/(1+s) * pi/2))^2,
    which decays smoothly from ~1 at t=0 to ~0 at t=T, avoiding the sharp
    transitions at the endpoints that plague linear schedules.

    Args:
        T (int): number of diffusion timesteps.
        s (float): small offset to prevent alpha_bar from being exactly 0 or 1
            at the endpoints. Default 0.008 (from Nichol & Dhariwal).

    Returns:
        alpha_bar (torch.Tensor): shape (T+1,), float32.
            alpha_bar[t] is the cumulative signal retention factor at step t.
            alpha_bar[0] ≈ 1.0 (no noise), alpha_bar[T] ≈ 0.0 (pure noise).
    """
    steps = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos((steps / T + s) / (1 + s) * math.pi / 2) ** 2
    alpha_bar = f / f[0]
    return alpha_bar.float()


class GaussianDiffusion:
    """Manages the forward and reverse diffusion processes.

    This class is a stateless utility: it holds the precomputed noise schedule
    and exposes methods for the forward noising process (q_sample), the
    training objective (training_loss), and DDIM reverse sampling (ddim_sample).
    It does not inherit from nn.Module — no learnable parameters live here.

    Args:
        T (int): number of diffusion timesteps. Default 1000.
        s (float): cosine schedule offset. Default 0.008.
    """

    def __init__(self, T=1000, s=0.008):
        self.T = T
        self.alpha_bar = cosine_schedule(T, s)  # (T+1,), not a Parameter

    def q_sample(self, x_0, t, noise):
        """Forward process: add noise to x_0 at timestep t.

        Computes the closed-form marginal q(x_t | x_0):

            x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * noise

        where noise ~ N(0, I). This is the reparameterised form that allows
        sampling any timestep without iterating through all previous steps.

        Args:
            x_0 (torch.Tensor): shape (B, C, L), clean signal.
            t (torch.Tensor): shape (B,), integer timesteps in [0, T-1],
                0-indexed.
            noise (torch.Tensor): shape (B, C, L), standard Gaussian noise,
                same shape as x_0.

        Returns:
            x_t (torch.Tensor): shape (B, C, L), noised signal at timestep t.
        """
        alpha_bar_t = self.alpha_bar[t.cpu()].to(x_0.device)  # (B,)
        # Reshape for broadcasting over channel and length dims
        alpha_bar_t = alpha_bar_t.view(-1, 1, 1)  # (B, 1, 1)
        return alpha_bar_t.sqrt() * x_0 + (1 - alpha_bar_t).sqrt() * noise

    def training_loss(self, predicted_noise, true_noise):
        """Simple MSE loss between predicted and true noise (epsilon objective).

        The denoising network is trained to predict the noise eps that was
        added to x_0, i.e. the epsilon-prediction parameterisation from Ho
        et al. (2020). The loss is the mean squared error over all elements.

        Args:
            predicted_noise (torch.Tensor): shape (B, C, L), model output.
            true_noise (torch.Tensor): shape (B, C, L), noise that was added
                via q_sample.

        Returns:
            loss (torch.Tensor): scalar, the MSE between predicted and true
                noise.
        """
        return F.mse_loss(predicted_noise, true_noise)

    def compute_v(self, x_0, t, noise):
        """Compute v-prediction target (Salimans & Ho, 2022).

        v = sqrt(alpha_bar_t) * noise - sqrt(1 - alpha_bar_t) * x_0

        At high noise (alpha_bar_t -> 0): v ≈ -x_0 (predict signal)
        At low noise  (alpha_bar_t -> 1): v ≈ noise (predict noise)

        This naturally balances the training objective across timesteps,
        preventing the model from taking the denoising shortcut.

        Args:
            x_0 (torch.Tensor): (B, C, L) clean signal.
            t (torch.Tensor): (B,) integer timesteps.
            noise (torch.Tensor): (B, C, L) Gaussian noise.

        Returns:
            v (torch.Tensor): (B, C, L) v-prediction target.
        """
        alpha_bar_t = self.alpha_bar[t.cpu()].to(x_0.device).view(-1, 1, 1)
        return alpha_bar_t.sqrt() * noise - (1 - alpha_bar_t).sqrt() * x_0

    @torch.no_grad()
    def ddim_sample(self, denoise_fn, shape, num_steps, device, eta=0.0,
                    prediction_type='epsilon', clamp_range=None,
                    initial_noise=None):
        """DDIM deterministic sampling (Song et al., 2020).

        Supports both epsilon-prediction and v-prediction parameterizations.
        Optional x0 clamping prevents scale explosion at high noise levels.

        Args:
            denoise_fn (callable): function(x_t, t_batch) -> model_output.
            shape (tuple): (B, C, L) for the output tensor.
            num_steps (int): number of DDIM denoising steps (e.g. 50).
            device (torch.device): device on which to run sampling.
            eta (float): stochasticity parameter. Default 0.0 (deterministic).
            prediction_type (str): 'epsilon' or 'v'. Determines how to
                interpret the model output and recover x_0 and eps.
            clamp_range (float or None): if set, clamp x_0_pred to
                [-clamp_range, clamp_range] at each step. Prevents scale
                explosion from numerical amplification at high noise levels.
            initial_noise (torch.Tensor or None): if provided, use this as the
                starting noise instead of sampling fresh noise. Must have the
                same shape as ``shape``. Essential for fair CFG scale
                comparisons: same initial noise ensures delta-r measures
                conditioning effect, not noise variance.

        Returns:
            x_0 (torch.Tensor): shape (B, C, L), generated signal.
        """
        step_size = self.T // num_steps
        timesteps = list(range(self.T - 1, -1, -step_size))
        if timesteps[-1] != 0:
            timesteps.append(0)

        alpha_bar = self.alpha_bar.to(device)
        if initial_noise is not None:
            x_t = initial_noise.to(device)
        else:
            x_t = torch.randn(shape, device=device)

        for i in range(len(timesteps) - 1):
            t_cur = timesteps[i]
            t_prev = timesteps[i + 1]

            t_batch = torch.full((shape[0],), t_cur, device=device,
                                 dtype=torch.long)

            output = denoise_fn(x_t, t_batch)

            ab_cur = alpha_bar[t_cur]
            ab_prev = alpha_bar[t_prev]

            # Recover x_0 prediction from model output
            if prediction_type == 'v':
                x_0_pred = ab_cur.sqrt() * x_t - (1 - ab_cur).sqrt() * output
            else:
                x_0_pred = (x_t - (1 - ab_cur).sqrt() * output) / ab_cur.sqrt()

            # Clamp x_0 to training data range
            if clamp_range is not None:
                x_0_pred = x_0_pred.clamp(-clamp_range, clamp_range)

            # Recompute eps from (possibly clamped) x_0_pred for DDIM update
            eps_pred = (x_t - ab_cur.sqrt() * x_0_pred) / (
                (1 - ab_cur).sqrt().clamp(min=1e-8)
            )

            # DDIM update
            x_t = ab_prev.sqrt() * x_0_pred + (1 - ab_prev).sqrt() * eps_pred

        return x_t
