"""Variational task-role encoder and continuous link proposer.

Extracted from the experiment's paper-based G-Designer reconstruction.
This is a local implementation, not the external baseline authors' code.
"""
from dataclasses import dataclass
import math
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv

@dataclass(frozen=True)
class PaperConfig:
    input_dim: int = 384
    hidden_dim: int = 32
    latent_dim: int = 16
    rank: int = 2
    temperature: float = 0.01
    zeta: float = 0.1
    anchor_weight: float = 1.0
    sparse_weight: float = 1.0
    use_refiner: bool = True

    def __post_init__(self):
        if min(self.input_dim, self.hidden_dim, self.latent_dim, self.rank) < 1:
            raise ValueError("Dimensions and rank must be positive")
        values = (self.temperature, self.zeta, self.anchor_weight, self.sparse_weight)
        if not all(math.isfinite(x) for x in values) or self.temperature <= 0:
            raise ValueError("Finite coefficients and positive temperature required")
        if min(self.zeta, self.anchor_weight, self.sparse_weight) < 0:
            raise ValueError("Regularization coefficients must be nonnegative")


def augment_with_task(agent_features: Tensor, task_feature: Tensor, anchor: Tensor):
    """Eq. (8): task is the last node, bidirectionally linked to every worker."""
    n, d = agent_features.shape
    if task_feature.shape != (d,) or anchor.shape != (n, n):
        raise ValueError("Incompatible agent, task, or anchor dimensions")
    features = torch.cat((agent_features, task_feature.unsqueeze(0)), dim=0)
    augmented = anchor.new_zeros(n + 1, n + 1)
    augmented[:n, :n] = anchor
    augmented[n, :n] = 1
    augmented[:n, n] = 1
    return features, augmented.nonzero().t().contiguous()


class GCNHead(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super().__init__()
        self.first = GCNConv(input_dim, hidden_dim)
        self.second = GCNConv(hidden_dim, latent_dim)

    def forward(self, features, edges):
        return self.second(F.relu(self.first(features, edges)), edges)


class VariationalEncoder(nn.Module):
    def __init__(self, config: PaperConfig):
        super().__init__()
        dims = (config.input_dim, config.hidden_dim, config.latent_dim)
        self.mean = GCNHead(*dims)
        self.log_std = GCNHead(*dims)

    def forward(self, features, edges):
        # Numerical bound, explicitly recorded in the reconstruction contract.
        return self.mean(features, edges), self.log_std(features, edges).clamp(-5, 2)


class SketchDecoder(nn.Module):
    def __init__(self, config: PaperConfig):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(3 * config.latent_dim, config.hidden_dim),
                                     nn.ReLU(), nn.Linear(config.hidden_dim, 1))

    def forward(self, latent):
        n = latent.shape[0] - 1
        source = latent[:n, None, :].expand(n, n, -1)
        target = latent[None, :n, :].expand(n, n, -1)
        task = latent[-1].expand(n, n, -1)
        return self.network(torch.cat((source, target, task), dim=-1)).squeeze(-1)


def sample_binary_concrete(logits: Tensor, temperature: float, generator=None):
    """Eq. (13), plus elementwise log-density scores in logit coordinates."""
    if temperature <= 0 or not math.isfinite(temperature) or not torch.isfinite(logits).all():
        raise ValueError("Finite logits and positive temperature required")
    with torch.no_grad():
        uniform = torch.rand(logits.shape, dtype=torch.float64, device=logits.device, generator=generator)
        uniform = uniform.clamp(torch.finfo(uniform.dtype).eps, 1 - torch.finfo(uniform.dtype).eps)
        sketch_logit = (logits.double() + uniform.log() - torch.log1p(-uniform)) / temperature
        sketch = torch.sigmoid(sketch_logit)
    residual = temperature * sketch_logit - logits.double()
    log_density = math.log(temperature) - F.softplus(residual) - F.softplus(-residual)
    return sketch, log_density
