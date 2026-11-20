"""CardioWave: conditional diffusion model for EEG-to-ECG waveform generation.

Wraps EEGEncoder + UNet1D + GaussianDiffusion into a single module with
training_step() and sample() interfaces. Implements Classifier-Free Guidance
(CFG) with a learnable null conditioning embedding.

Usage:
    model = CardioWave()
    # Training:
    loss = model.training_step(eeg, ecg)  # returns scalar loss
    # Inference:
    ecg_gen = model.sample(eeg, num_steps=50, cfg_scale=2.0)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.diffusion import GaussianDiffusion
from src.models.unet_1d import UNet1D


class EEGEncoder(nn.Module):
    """Lightweight CNN that compresses raw EEG into a temporal context sequence.

    (B, 128, 2500) -> (B, 125, out_dim) via 3 strided Conv1d layers.
    Each output token covers 20ms (10 samples at 500 Hz) of EEG.

    Stride decomposition: 5 * 2 * 2 = 20 (total temporal downsampling factor),
    giving 2500 / 20 = 125 output tokens.

    Args:
        in_channels (int): number of EEG channels. Default 128.
        out_dim (int): output feature dimension per token. Default 256.
    """

    def __init__(self, in_channels=128, out_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=25, stride=5, padding=10),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv1d(64, 128, kernel_size=7, stride=2, padding=3),
            nn.GroupNorm(16, 128),
            nn.SiLU(),
            nn.Conv1d(128, out_dim, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(32, out_dim),
            nn.SiLU(),
        )

    def forward(self, x):
        """Encode raw EEG into a channels-last context sequence.

        Args:
            x (torch.Tensor): (B, in_channels, 2500) raw EEG.

        Returns:
            context (torch.Tensor): (B, 125, out_dim) context sequence,
                channels-last format for cross-attention (B, L, D).
        """
        h = self.net(x)          # (B, out_dim, 125)
        return h.permute(0, 2, 1)  # (B, 125, out_dim)


class CardioWave(nn.Module):
    """Conditional DDPM for EEG-to-ECG generation with Classifier-Free Guidance.

    The model conditions a 1D U-Net denoiser on a learned EEG context sequence.
    During training, CFG randomly replaces the EEG context with a learnable
    null embedding so the network learns both conditional and unconditional
    denoising. During sampling, DDIM reverse diffusion is used with optional
    guidance amplification.

    Supports both epsilon-prediction and v-prediction parameterizations.
    v-prediction (Salimans & Ho, 2022) balances signal and noise prediction
    across timesteps, preventing the model from ignoring conditioning.

    Args:
        eeg_channels (int): number of EEG input channels. Default 128.
        context_dim (int): EEG encoder output dimension. Default 256.
        unet_channels (tuple): U-Net channel counts per level.
            Default (128, 128, 256, 512).
        T (int): number of diffusion timesteps. Default 1000.
        cfg_drop_prob (float): probability of replacing EEG context with
            null_cond during training (CFG conditioning dropout). Default 0.1.
        prediction_type (str): 'epsilon' (predict noise) or 'v' (predict
            v = sqrt(alpha)*noise - sqrt(1-alpha)*signal). Default 'epsilon'.
        clamp_range (float): clamp x0_pred to [-clamp_range, clamp_range]
            during DDIM sampling. Prevents scale explosion. Default 10.0.
        concat_cond (bool): if True, the conditioning signal is ALSO fed to the
            U-Net input by channel concatenation, [x_t, cond * m, m], with m a
            binary presence mask (SR3 / Palette style). Appropriate when the
            condition is sample-aligned with the target (e.g. a 1-channel
            virtual cardiac channel); cross-attention is kept. CFG dropout is
            then applied per sample instead of per batch. Default False
            (CW-1/2/3 behaviour).
        t_high_frac (float): fraction of each batch whose timestep is drawn
            uniformly from [t_high_min, T) instead of [0, T). Puts training
            pressure on the high-noise regime, the only one where the
            conditioning carries information the noisy sample does not.
            Default 0.0 (uniform, CW-1/2/3 behaviour).
        t_high_min (int): lower bound of the high-noise band. Default 900.
    """

    def __init__(self, eeg_channels=128, context_dim=256,
                 unet_channels=(128, 128, 256, 512),
                 T=1000, cfg_drop_prob=0.1, prediction_type='epsilon',
                 clamp_range=10.0, concat_cond=False, t_high_frac=0.0,
                 t_high_min=900):
        super().__init__()
        self.cfg_drop_prob = cfg_drop_prob
        self.prediction_type = prediction_type
        self.clamp_range = clamp_range
        self.concat_cond = concat_cond
        self.eeg_channels = eeg_channels
        self.t_high_frac = t_high_frac
        self.t_high_min = t_high_min

        # EEG conditioning encoder: raw EEG -> temporal context tokens
        self.eeg_encoder = EEGEncoder(in_channels=eeg_channels, out_dim=context_dim)

        # LayerNorm on encoder output: ensures context features have consistent
        # scale regardless of EEG amplitude, and matches the null_cond regime
        self.context_norm = nn.LayerNorm(context_dim)

        # Learnable null embedding for CFG (used when conditioning is dropped).
        # Initialized to zeros: with LayerNorm on the encoder, zero context means
        # "no information" — cross-attention K/V are zero, output = residual.
        self.null_cond = nn.Parameter(torch.zeros(1, 125, context_dim))

        # Denoising U-Net: predicts noise/v from noisy ECG + timestep + context
        # Input channels: noisy ECG, plus (concat mode) the aligned condition
        # and its presence mask
        unet_in = 1 + (eeg_channels + 1 if concat_cond else 0)
        self.unet = UNet1D(
            in_channels=unet_in,
            out_channels=1,
            channels=unet_channels,
            time_emb_dim=512,
            context_dim=context_dim,
            attn_levels=[1, 2],
            num_heads=8,
        )

        # Diffusion process: cosine schedule, q_sample, training loss, DDIM
        self.diffusion = GaussianDiffusion(T=T)

    def forward(self, x_t, t, context, cond_channels=None):
        """Raw forward pass: predict noise/v from noisy ECG + timestep + context.

        This is the low-level denoising call. Use training_step() or sample()
        for the full pipeline.

        Args:
            x_t (torch.Tensor): (B, 1, 2500) noisy ECG at timestep t.
            t (torch.Tensor): (B,) integer diffusion timesteps.
            context (torch.Tensor): (B, 125, context_dim) EEG context or
                null_cond embedding.
            cond_channels (torch.Tensor or None): (B, eeg_channels + 1, 2500)
                concatenated condition [cond * m, m] (concat mode only); build
                it with _cond_channels().

        Returns:
            out (torch.Tensor): (B, 1, 2500) predicted noise or v.
        """
        if self.concat_cond:
            x_t = torch.cat([x_t, cond_channels], dim=1)
        return self.unet(x_t, t, context)

    def _cond_channels(self, eeg, present):
        """Concat-mode input channels [eeg * m, m] for a per-sample mask.

        Args:
            eeg (torch.Tensor): (B, eeg_channels, 2500) conditioning signal.
            present (torch.Tensor): (B,) bool, False where the condition is
                dropped (CFG unconditional branch).

        Returns:
            (B, eeg_channels + 1, 2500) tensor.
        """
        m = present.to(eeg.dtype).view(-1, 1, 1)
        mask = m.expand(-1, 1, eeg.shape[-1])
        return torch.cat([eeg * m, mask], dim=1)

    def _sample_timesteps(self, B, device):
        """Uniform timesteps, with a fraction drawn from the high-noise band."""
        t = torch.randint(0, self.diffusion.T, (B,), device=device)
        if self.t_high_frac > 0:
            high = torch.rand(B, device=device) < self.t_high_frac
            t_high = torch.randint(self.t_high_min, self.diffusion.T, (B,), device=device)
            t = torch.where(high, t_high, t)
        return t

    def _encode_context(self, eeg):
        """Encode EEG and apply LayerNorm for consistent feature scale.

        Args:
            eeg (torch.Tensor): (B, eeg_channels, 2500) raw EEG.

        Returns:
            context (torch.Tensor): (B, 125, context_dim) normalized context.
        """
        return self.context_norm(self.eeg_encoder(eeg))

    def training_step(self, eeg, ecg):
        """One training step: add noise to ECG, predict target, return MSE loss.

        Implements CFG via conditioning dropout: with probability cfg_drop_prob,
        the EEG context is replaced by the learnable null_cond embedding, forcing
        the network to also learn unconditional denoising.

        Supports both epsilon-prediction (predict noise) and v-prediction
        (predict v = sqrt(alpha)*noise - sqrt(1-alpha)*signal).

        Args:
            eeg (torch.Tensor): (B, eeg_channels, 2500) raw EEG input.
            ecg (torch.Tensor): (B, 1, 2500) clean ECG target.

        Returns:
            loss (torch.Tensor): scalar MSE loss.
        """
        B = eeg.shape[0]
        device = eeg.device

        if self.concat_cond:
            # Per-sample CFG dropout, applied consistently to both paths
            present = torch.rand(B, device=device) >= (self.cfg_drop_prob if self.training else 0.0)
            context = torch.where(present.view(-1, 1, 1), self._encode_context(eeg),
                                  self.null_cond.expand(B, -1, -1))
            cond_channels = self._cond_channels(eeg, present)
        else:
            # CW-1/2/3 behaviour: whole batch dropped with prob cfg_drop_prob
            if self.training and torch.rand(1).item() < self.cfg_drop_prob:
                context = self.null_cond.expand(B, -1, -1)
            else:
                context = self._encode_context(eeg)
            cond_channels = None

        t = self._sample_timesteps(B, device)

        noise = torch.randn_like(ecg)
        x_t = self.diffusion.q_sample(ecg, t, noise)

        output = self.forward(x_t, t, context, cond_channels)

        if self.prediction_type == 'v':
            target = self.diffusion.compute_v(ecg, t, noise)
        else:
            target = noise

        return F.mse_loss(output, target)

    @torch.no_grad()
    def sample(self, eeg, num_steps=50, cfg_scale=1.0, initial_noise=None):
        """Generate ECG waveforms conditioned on EEG using DDIM + CFG.

        Runs the reverse diffusion process from pure Gaussian noise, with
        optional classifier-free guidance to amplify the EEG conditioning
        signal. Works with both epsilon and v-prediction parameterizations.

        Args:
            eeg (torch.Tensor): (B, eeg_channels, 2500) raw EEG conditioning.
            num_steps (int): number of DDIM denoising steps. Default 50.
            cfg_scale (float): guidance scale. Default 1.0.
            initial_noise (torch.Tensor or None): if provided, use as starting
                noise for DDIM instead of fresh random noise. Shape (B, 1, 2500).
                Pass the same noise across different CFG scales to ensure
                delta-r measures conditioning effect, not noise variance.

        Returns:
            samples (torch.Tensor): (B, 1, 2500) generated ECG waveforms.
        """
        B = eeg.shape[0]
        device = eeg.device

        cond = self._encode_context(eeg)                 # (B, 125, context_dim)
        uncond = self.null_cond.expand(B, -1, -1)        # (B, 125, context_dim)
        if self.concat_cond:
            ones = torch.ones(B, dtype=torch.bool, device=device)
            cc_cond = self._cond_channels(eeg, ones)
            cc_uncond = self._cond_channels(eeg, ~ones)
        else:
            cc_cond = cc_uncond = None

        def denoise_fn(x_t, t_batch):
            if cfg_scale == 0.0:
                return self.forward(x_t, t_batch, uncond, cc_uncond)
            elif cfg_scale == 1.0:
                return self.forward(x_t, t_batch, cond, cc_cond)
            else:
                out_uncond = self.forward(x_t, t_batch, uncond, cc_uncond)
                out_cond = self.forward(x_t, t_batch, cond, cc_cond)
                return out_uncond + cfg_scale * (out_cond - out_uncond)

        return self.diffusion.ddim_sample(
            denoise_fn=denoise_fn,
            shape=(B, 1, 2500),
            num_steps=num_steps,
            device=device,
            prediction_type=self.prediction_type,
            clamp_range=self.clamp_range,
            initial_noise=initial_noise,
        )
