"""Domain Adversarial Neural Network — binary same/different subject discriminator.

The GRL (Gradient Reversal Layer) passes input unchanged during forward,
but reverses the gradient during backward. This pushes the encoder
to produce representations that are indistinguishable across subjects.

The BinaryDANN receives pairs of embeddings and predicts whether they
come from the same subject. More stable than N-class subject classifier
and scales to any number of subjects.
"""
import torch
import torch.nn as nn
from torch.autograd import Function


class _GradientReverse(Function):
    """Autograd function: identity forward, negated gradient backward."""

    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lam * grad_output, None


class GradientReversalLayer(nn.Module):
    """Wraps _GradientReverse for use as nn.Module."""

    def forward(self, x, lam=1.0):
        return _GradientReverse.apply(x, lam)


class BinaryDANN(nn.Module):
    """Binary discriminator: do two embeddings come from the same subject?

    Architecture: GRL → concat(emb_a, emb_b) → Linear → ReLU → Linear → Sigmoid

    Args:
        embed_dim: dimension of each input embedding (default 128)
        hidden_dim: hidden layer size (default 64)
    """

    def __init__(self, embed_dim=128, hidden_dim=64):
        super().__init__()
        self.grl = GradientReversalLayer()
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, emb_a, emb_b, lam=1.0):
        """Predict probability that emb_a and emb_b are from the same subject.

        Args:
            emb_a: (B, embed_dim) first embedding
            emb_b: (B, embed_dim) second embedding
            lam: gradient reversal strength (0 = no reversal, 1 = full reversal)

        Returns:
            prob: (B, 1) probability of same subject
        """
        emb_a = self.grl(emb_a, lam)
        emb_b = self.grl(emb_b, lam)
        combined = torch.cat([emb_a, emb_b], dim=1)
        return self.classifier(combined)
