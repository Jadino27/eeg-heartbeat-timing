"""
Loss components for CardioTranslator Phase 1 training.

Phase 1 jointly trains the EEG encoder to align with the frozen ECG latent
space, while an adversarial subject classifier encourages subject-invariant
representations. This module provides all the loss functions and utilities:

  - InfoNCELoss: contrastive alignment between EEG and ECG embeddings
  - _GradientReverse / GradientReverseLayer: gradient reversal for DANN
  - SubjectClassifier: adversarial head for subject-invariant learning
  - dann_lambda: sigmoid ramp scheduler for adversarial loss weight
  - calibrate_beta: dynamic balancing between contrastive and MSE losses
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function


class InfoNCELoss(nn.Module):
    """Contrastive loss that pulls EEG-ECG pairs together in embedding space.

    Given a batch of B paired (z_eeg, z_ecg) latent sequences, this loss
    treats the diagonal of the similarity matrix as positives and all
    off-diagonal entries as negatives. Symmetric formulation averages the
    loss from both directions (EEG->ECG and ECG->EEG), following SimCLR.

    The time dimension is pooled out before computing similarities, so the
    loss operates on global embeddings rather than per-timestep features.
    """

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        # Temperature controls the sharpness of the softmax distribution.
        # Lower tau = sharper peaks = harder contrastive learning.
        # 0.07 is the SimCLR default and works well for normalized embeddings.
        self.temperature = temperature

    def forward(self, z_eeg: torch.Tensor, z_ecg: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_eeg: (B, 128, 125) -- EEG latent sequences from EEG encoder
            z_ecg: (B, 128, 125) -- ECG latent sequences from frozen ECG encoder
        Returns:
            loss: scalar -- symmetric InfoNCE loss
        """
        # Pool over time to get a single vector per sample
        # (B, 128, 125) -> (B, 128)
        e_eeg = z_eeg.mean(dim=2)
        e_ecg = z_ecg.mean(dim=2)

        # L2-normalize so cosine similarity = dot product
        # This bounds similarities to [-1, +1] and prevents magnitude effects
        e_eeg = F.normalize(e_eeg, dim=1)  # (B, 128)
        e_ecg = F.normalize(e_ecg, dim=1)  # (B, 128)

        # Cosine similarity matrix: sim[i,j] = dot(eeg_i, ecg_j)
        # Divided by temperature to control softmax sharpness
        # (B, 128) @ (128, B) -> (B, B)
        sim = torch.mm(e_eeg, e_ecg.t()) / self.temperature

        # Labels: sample i's positive pair is at index i (the diagonal)
        labels = torch.arange(sim.size(0), device=sim.device)  # (B,)

        # Symmetric cross-entropy: average both directions
        # EEG->ECG: for each EEG, which ECG is its match?
        # ECG->EEG: for each ECG, which EEG is its match?
        loss_eeg_to_ecg = F.cross_entropy(sim, labels)
        loss_ecg_to_eeg = F.cross_entropy(sim.t(), labels)
        loss = (loss_eeg_to_ecg + loss_ecg_to_eeg) / 2.0

        return loss


class _GradientReverse(Function):
    """Autograd function that reverses gradients during backpropagation.

    This is the core trick behind Domain-Adversarial Neural Networks (DANN,
    Ganin et al. 2016). During the forward pass, it acts as an identity
    function -- the input passes through unchanged. During the backward pass,
    it multiplies the incoming gradient by -lambda, effectively reversing its
    direction.

    Why this works: the subject classifier learns to predict which subject
    produced a given representation. Gradient reversal makes the encoder
    MAXIMIZE the classifier's loss (i.e., confuse it), which forces the
    encoder to produce subject-invariant features.

    Implementation note: we use @staticmethod with ctx to store lambda,
    following PyTorch's custom Function API. The @staticmethod is required
    by PyTorch -- these are NOT regular methods.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, lam: float) -> torch.Tensor:
        """Forward: identity. Just stores lambda for the backward pass."""
        # save_for_backward only works with tensors, so we store lambda
        # as a plain attribute on the context object instead
        ctx.lam = lam
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """Backward: negate and scale the gradient by lambda.

        Returns a gradient for each forward() input: one for x, None for lam
        (lam is not a tensor and doesn't need gradients).
        """
        return -ctx.lam * grad_output, None


class GradientReverseLayer(nn.Module):
    """Module wrapper around _GradientReverse for use in nn.Sequential or forward().

    Usage:
        grl = GradientReverseLayer()
        reversed_features = grl(encoder_output, lam=0.5)
        # Forward: reversed_features == encoder_output
        # Backward: gradients flowing through grl are multiplied by -0.5
    """

    def forward(self, x: torch.Tensor, lam: float = 1.0) -> torch.Tensor:
        """
        Args:
            x: (B, ...) -- any tensor (gradient reversal is element-wise)
            lam: float -- reversal strength. 0 = no reversal, 1 = full reversal
        Returns:
            x: (B, ...) -- same tensor (identity in forward pass)
        """
        return _GradientReverse.apply(x, lam)


class SubjectClassifier(nn.Module):
    """Adversarial classifier that predicts which subject produced a representation.

    Placed after the gradient reversal layer, this classifier tries to identify
    the subject from the encoder's output. Combined with GRL, the encoder is
    trained to FOOL this classifier -- producing representations that carry no
    subject-specific information.

    Intentionally small (~12K params) so it doesn't overpower the main task.
    Architecture: global average pooling -> Linear -> ReLU -> Linear -> logits.
    """

    def __init__(self, n_subjects: int = 65) -> None:
        super().__init__()
        self.grl = GradientReverseLayer()
        self.classifier = nn.Sequential(
            # Linear(128, 64): compress the 128-dim embedding
            nn.Linear(128, 64),
            nn.ReLU(),
            # Linear(64, n_subjects): output logits for each subject
            nn.Linear(64, n_subjects),
        )

    def forward(self, z: torch.Tensor, lam: float = 1.0) -> torch.Tensor:
        """
        Args:
            z: (B, 128, 125) -- latent representation from EEG encoder
            lam: float -- gradient reversal strength (0 during warmup, ramps to 1)
        Returns:
            logits: (B, n_subjects) -- unnormalized subject predictions
        """
        # Pool over time: (B, 128, 125) -> (B, 128)
        z_pooled = z.mean(dim=2)

        # Reverse gradients before the classifier
        z_reversed = self.grl(z_pooled, lam)

        # Predict subject identity
        logits = self.classifier(z_reversed)  # (B, n_subjects)
        return logits


def dann_lambda(epoch: int, total_epochs: int, warmup_epochs: int = 5) -> float:
    """Compute the DANN gradient reversal strength for a given epoch.

    During warmup (epochs 0 to warmup-1), returns 0.0 so the encoder can
    learn basic representations without adversarial interference.

    After warmup, ramps from 0 to 1 using a sigmoid schedule (smooth and
    gradual). This prevents the adversarial signal from destabilizing early
    training while eventually reaching full strength.

    The sigmoid formula is from Ganin et al. 2016:
        lambda = 2 / (1 + exp(-10 * p)) - 1
    where p is the progress from 0 (start of ramp) to 1 (end of training).

    Args:
        epoch: current epoch (0-indexed)
        total_epochs: total number of training epochs
        warmup_epochs: number of epochs with lambda=0 (default: 5)
    Returns:
        lam: float in [0.0, 1.0]
    """
    if epoch < warmup_epochs:
        return 0.0

    # Progress through the post-warmup phase, from 0.0 to 1.0
    remaining = total_epochs - warmup_epochs
    if remaining <= 0:
        # Edge case: warmup >= total epochs, just return 0
        return 0.0
    p = (epoch - warmup_epochs) / remaining

    # Sigmoid ramp: starts slow, accelerates in the middle, saturates near 1
    lam = 2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0
    return lam


def calibrate_beta(infonce_loss_value: float, mse_loss_value: float) -> float:
    """Compute a scaling factor to balance InfoNCE and MSE loss magnitudes.

    InfoNCE and MSE operate on very different scales -- InfoNCE is typically
    ~log(B) while MSE depends on the signal amplitude. Without balancing,
    one loss can dominate and starve the other of gradient signal.

    Returns the ratio infonce/mse, which can be used to scale MSE so that
    both losses contribute equally: total = infonce + beta * mse.

    Args:
        infonce_loss_value: float -- current InfoNCE loss value
        mse_loss_value: float -- current MSE reconstruction loss value
    Returns:
        beta: float -- scaling factor for MSE loss, clamped to [0.01, 100.0]
    """
    # Guard against division by zero or near-zero MSE
    if mse_loss_value < 1e-8:
        return 1.0  # Safe fallback: don't scale

    beta = infonce_loss_value / mse_loss_value

    # Clamp to a reasonable range to prevent extreme scaling
    # 0.01 = MSE is 100x more important, 100.0 = InfoNCE is 100x more important
    beta = max(0.01, min(100.0, beta))

    return beta


class TemporalInfoNCELoss(nn.Module):
    """Temporal contrastive loss with intra-subject hard negatives.

    For each anchor A_i, the positive is B_i (adjacent window, same subject)
    and negatives are: N_i (hard neg, same subject +60s) plus all B_j for j!=i
    (easy negs, other subjects' positives).

    This makes subject identity useless: the hard negative shares the same
    identity as the anchor, forcing the model to learn temporal dynamics.

    Args:
        temperature: softmax temperature (0.07 = SimCLR default)
    """

    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_anchors, z_positives, z_hard_negs):
        """
        Args:
            z_anchors:   (B, D) -- L2-normalized projections of anchor windows
            z_positives: (B, D) -- L2-normalized projections of positive windows
            z_hard_negs: (B, D) -- L2-normalized projections of hard negative windows
        Returns:
            loss: scalar -- mean InfoNCE loss over all anchors
        """
        B = z_anchors.size(0)

        # Cosine similarities (all already L2-normalized, so dot = cosine)
        # Positive: anchor_i with positive_i -> (B,)
        sim_pos = (z_anchors * z_positives).sum(dim=1) / self.temperature

        # Hard negative: anchor_i with hard_neg_i -> (B,)
        sim_hard = (z_anchors * z_hard_negs).sum(dim=1) / self.temperature

        # Easy negatives: anchor_i with all positive_j -> (B, B)
        sim_easy = torch.mm(z_anchors, z_positives.t()) / self.temperature

        # Mask out the diagonal (anchor_i with positive_i is the positive, not a negative)
        mask = ~torch.eye(B, dtype=torch.bool, device=z_anchors.device)
        sim_easy_masked = sim_easy[mask].view(B, B - 1)  # (B, B-1)

        # Numerator: exp(sim with positive)
        numerator = sim_pos  # (B,)

        # Denominator: exp(positive) + exp(hard_neg) + sum(exp(easy_negs))
        # Use logsumexp for numerical stability
        # Stack all logits: (B, 1 + 1 + (B-1)) = (B, B+1)
        all_logits = torch.cat([
            sim_pos.unsqueeze(1),       # (B, 1) -- positive
            sim_hard.unsqueeze(1),      # (B, 1) -- hard neg
            sim_easy_masked,            # (B, B-1) -- easy negs
        ], dim=1)

        # InfoNCE = -log(exp(pos) / sum(exp(all)))
        #         = -pos + logsumexp(all)
        loss = -numerator + torch.logsumexp(all_logits, dim=1)

        return loss.mean()


def cross_modal_info_nce(eeg_vec, ecg_vec, temperature=0.07):
    """Cross-modal InfoNCE with stratified normalization.

    Stratified normalization: each modality is z-scored independently
    before L2 normalization. This removes modality-specific magnitude
    biases, following PhysioSync's approach.

    Args:
        eeg_vec: (B, D) -- pooled EEG representations
        ecg_vec: (B, D) -- pooled ECG representations
        temperature: softmax temperature (0.07 default)

    Returns:
        loss: scalar -- symmetric InfoNCE loss
        acc: float -- top-1 accuracy (for monitoring)
    """
    B = eeg_vec.size(0)

    # Stratified normalization: z-score each modality independently
    eeg_normed = (eeg_vec - eeg_vec.mean(dim=0)) / (eeg_vec.std(dim=0) + 1e-3)
    ecg_normed = (ecg_vec - ecg_vec.mean(dim=0)) / (ecg_vec.std(dim=0) + 1e-3)

    # L2 normalize
    eeg_normed = F.normalize(eeg_normed, dim=1)
    ecg_normed = F.normalize(ecg_normed, dim=1)

    # Cosine similarity matrix
    sim = torch.mm(eeg_normed, ecg_normed.t()) / temperature  # (B, B)

    # Labels: diagonal = positives
    labels = torch.arange(B, device=eeg_vec.device)

    # Symmetric loss
    loss = (F.cross_entropy(sim, labels) + F.cross_entropy(sim.t(), labels)) / 2.0

    # Top-1 accuracy (for monitoring)
    with torch.no_grad():
        pred = sim.argmax(dim=1)
        acc = (pred == labels).float().mean().item() * 100.0

    return loss, acc


if __name__ == "__main__":
    """Verification of all components -- shapes, values, and gradient behavior."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # ---- 1. InfoNCE Loss ----
    print("=" * 50)
    print("1. InfoNCE Loss")
    print("=" * 50)
    B = 16
    infonce = InfoNCELoss(temperature=0.07).to(device)
    z_eeg = torch.randn(B, 128, 125, device=device)
    z_ecg = torch.randn(B, 128, 125, device=device)
    loss = infonce(z_eeg, z_ecg)
    expected = math.log(B)  # ~2.77 for B=16
    print(f"  Batch size: {B}")
    print(f"  Loss value: {loss.item():.4f}")
    print(f"  Expected ~log(B) = {expected:.4f}")
    print(f"  Ratio loss/log(B): {loss.item() / expected:.2f} (should be ~1.0)")
    assert loss.dim() == 0, "Loss should be scalar"
    assert loss.item() > 0, "Loss should be positive"
    print("  PASSED\n")

    # ---- 2. Gradient Reversal Layer ----
    print("=" * 50)
    print("2. Gradient Reversal Layer")
    print("=" * 50)
    grl = GradientReverseLayer()

    # Check forward is identity
    x = torch.randn(4, 10, device=device, requires_grad=True)
    y = grl(x, lam=1.0)
    print(f"  Forward identity check: allclose = {torch.allclose(x, y)}")
    assert torch.allclose(x, y), "GRL forward should be identity"

    # Check backward negates gradient
    loss_grl = y.sum()
    loss_grl.backward()
    # Without GRL, d(sum)/dx = ones. With GRL (lam=1), should be -ones.
    expected_grad = -torch.ones_like(x)
    print(f"  Backward negate check: allclose = {torch.allclose(x.grad, expected_grad)}")
    assert torch.allclose(x.grad, expected_grad), "GRL backward should negate gradients"

    # Check with lam=0.5
    x2 = torch.randn(4, 10, device=device, requires_grad=True)
    y2 = grl(x2, lam=0.5)
    y2.sum().backward()
    expected_grad2 = -0.5 * torch.ones_like(x2)
    print(f"  Backward lam=0.5 check: allclose = {torch.allclose(x2.grad, expected_grad2)}")
    assert torch.allclose(x2.grad, expected_grad2), "GRL with lam=0.5 should scale by -0.5"
    print("  PASSED\n")

    # ---- 3. Subject Classifier ----
    print("=" * 50)
    print("3. Subject Classifier")
    print("=" * 50)
    n_subj = 65
    clf = SubjectClassifier(n_subjects=n_subj).to(device)
    z_in = torch.randn(B, 128, 125, device=device)
    logits = clf(z_in, lam=0.5)
    n_params = sum(p.numel() for p in clf.classifier.parameters())
    print(f"  Input shape:  {z_in.shape}")
    print(f"  Output shape: {logits.shape}  (expected: ({B}, {n_subj}))")
    print(f"  Classifier params: {n_params:,}  (expected ~12K)")
    assert logits.shape == (B, n_subj), f"Shape mismatch: {logits.shape}"
    assert 10_000 < n_params < 15_000, f"Params out of range: {n_params}"
    print("  PASSED\n")

    # ---- 4. DANN Lambda Scheduler ----
    print("=" * 50)
    print("4. DANN Lambda Scheduler")
    print("=" * 50)
    total = 200
    warmup = 5
    test_epochs = [0, 4, 5, 50, 199]
    for ep in test_epochs:
        lam = dann_lambda(ep, total, warmup)
        print(f"  epoch={ep:>3d}: lambda={lam:.6f}")

    # Verify warmup is zero
    for ep in range(warmup):
        assert dann_lambda(ep, total, warmup) == 0.0, f"Warmup epoch {ep} should be 0"
    # Verify post-warmup is positive and increasing
    prev = 0.0
    for ep in range(warmup, total):
        lam = dann_lambda(ep, total, warmup)
        assert lam >= prev, f"Lambda should be non-decreasing: {lam} < {prev} at epoch {ep}"
        prev = lam
    # Verify last epoch is near 1.0
    assert dann_lambda(total - 1, total, warmup) > 0.99, "Last epoch should be ~1.0"
    print("  PASSED\n")

    # ---- 5. Beta Calibration ----
    print("=" * 50)
    print("5. Beta Calibration")
    print("=" * 50)
    test_cases = [
        (2.77, 0.50, "InfoNCE >> MSE"),
        (2.77, 2.77, "Equal losses"),
        (2.77, 10.0, "MSE >> InfoNCE"),
        (2.77, 0.0,  "MSE near zero (fallback)"),
    ]
    for info_val, mse_val, desc in test_cases:
        beta = calibrate_beta(info_val, mse_val)
        print(f"  InfoNCE={info_val:.2f}, MSE={mse_val:.2f} -> beta={beta:.4f}  ({desc})")
    # Verify fallback
    assert calibrate_beta(2.0, 0.0) == 1.0, "Should fallback to 1.0 for zero MSE"
    # Verify clamping
    assert calibrate_beta(100.0, 0.001) == 100.0, "Should clamp to 100.0"
    assert calibrate_beta(0.001, 100.0) == 0.01, "Should clamp to 0.01"
    print("  PASSED\n")

    # ---- 6. Temporal InfoNCE Loss ----
    print("=" * 50)
    print("6. Temporal InfoNCE Loss")
    print("=" * 50)
    B = 32
    D = 128
    tcl_loss = TemporalInfoNCELoss(temperature=0.07)

    # Random embeddings (already L2-normalized)
    z_a = F.normalize(torch.randn(B, D, device=device), dim=1)
    z_b = F.normalize(torch.randn(B, D, device=device), dim=1)
    z_n = F.normalize(torch.randn(B, D, device=device), dim=1)

    loss = tcl_loss(z_a, z_b, z_n)
    expected_random = math.log(B + 1)  # log(33) for 32 negs + 1 pos
    print(f"  Batch size: {B}")
    print(f"  Loss (random): {loss.item():.4f}")
    print(f"  Expected ~log(B+1) = {expected_random:.4f}")
    assert loss.dim() == 0, "Loss should be scalar"
    assert loss.item() > 0, "Loss should be positive"

    # Perfect alignment test: if z_a == z_b, loss should be low
    z_a_perf = F.normalize(torch.randn(B, D, device=device), dim=1)
    loss_perf = tcl_loss(z_a_perf, z_a_perf.clone(), z_n)
    print(f"  Loss (perfect pos): {loss_perf.item():.4f} (should be << {expected_random:.4f})")
    assert loss_perf.item() < loss.item(), "Perfect alignment should have lower loss"
    print("  PASSED\n")

    print("=" * 50)
    print("ALL VERIFICATIONS PASSED")
    print("=" * 50)
