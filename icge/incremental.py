"""Unchanged paper q/p_s with conditional autoregressive p_c and trajectory loss."""
from dataclasses import asdict, dataclass
import math

import torch
from torch import Tensor, nn

from .backbone import (PaperConfig, VariationalEncoder, SketchDecoder,
                                augment_with_task, sample_binary_concrete)
from .editor import (ConditionalEditRefiner, EditorConfig,
                                                 EdgeCosts, EditLimits, EditResult, binary_graph)


@dataclass
class IncrementalSample:
    latent: Tensor
    sketch: Tensor
    refinement: EditResult
    latent_log_prob: Tensor
    sketch_log_prob: Tensor

    @property
    def adjacency(self):
        return self.refinement.adjacency

    @property
    def score_log_prob(self):
        return self.latent_log_prob + self.sketch_log_prob + self.refinement.log_prob

    def diagnostics(self):
        return {**self.refinement.diagnostics(), "sketch": self.sketch.detach().tolist(),
                "latent_log_prob": self.latent_log_prob.detach().item(),
                "sketch_log_prob": self.sketch_log_prob.detach().item()}


class IncrementalDesigner(nn.Module):
    def __init__(self, backbone: PaperConfig, editor: EditorConfig):
        super().__init__()
        self.backbone_config, self.editor_config = backbone, editor
        # Reuse the original classes verbatim, not altered copies.
        self.encoder = VariationalEncoder(backbone)
        self.sketch_decoder = SketchDecoder(backbone)
        self.refiner = ConditionalEditRefiner(backbone.latent_dim, editor)

    def load_backbone(self, paper_designer):
        """Copy only q and p_s weights; the original model is never modified."""
        if (paper_designer.config.input_dim, paper_designer.config.hidden_dim, paper_designer.config.latent_dim) != (
                self.backbone_config.input_dim, self.backbone_config.hidden_dim, self.backbone_config.latent_dim):
            raise ValueError("Backbone dimensions differ")
        self.encoder.load_state_dict(paper_designer.encoder.state_dict())
        self.sketch_decoder.load_state_dict(paper_designer.sketch_decoder.state_dict())

    def sample(self, agent_features: Tensor, task_feature: Tensor, *, old_graph: Tensor,
               public_context: Tensor, costs: EdgeCosts, allowed_edges=None,
               limits: EditLimits = None, generator=None, greedy=False) -> IncrementalSample:
        """Inputs must be public; no raw private worker observations or future truth.

        The coordinator is an ordinary controlled business node. The extra task
        node exists only in q and p_s; it is not an execution/aggregation channel.
        greedy=True only makes p_c greedy; q and p_s remain stochastic.
        """
        if agent_features.ndim != 2 or len(agent_features) < 1 or agent_features.shape[1] != self.backbone_config.input_dim:
            raise ValueError("Incompatible agent feature shape")
        n, d = agent_features.shape
        if task_feature.shape != (d,) or task_feature.device != agent_features.device:
            raise ValueError("Incompatible public task feature")
        if not torch.isfinite(agent_features).all() or not torch.isfinite(task_feature).all():
            raise ValueError("Features must be finite")
        anchor = binary_graph(old_graph, n, agent_features.device, "Old graph")
        allowed = ~torch.eye(n, dtype=torch.bool, device=agent_features.device)
        if allowed_edges is not None:
            allowed &= binary_graph(allowed_edges, n, agent_features.device, "Allowed edges")
        if anchor[~allowed].any():
            raise ValueError("Old graph violates execution permissions")
        features, edges = augment_with_task(agent_features, task_feature, anchor.to(agent_features.dtype))
        mean, log_std = self.encoder(features, edges)
        # Exactly the reconstruction's score-function sampling path for q and p_s.
        with torch.no_grad():
            noise = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator)
            latent = mean + log_std.exp() * noise
        latent_log_prob = torch.distributions.Normal(mean, log_std.exp()).log_prob(latent).sum()
        logits = self.sketch_decoder(latent)
        sketch, density = sample_binary_concrete(logits, self.backbone_config.temperature, generator)
        sketch = sketch * allowed
        sketch_log_prob = density[allowed].sum()
        refinement = self.refiner(sketch, latent[:n], anchor, public_context, costs,
                                  allowed_edges=allowed, limits=limits, generator=generator, greedy=greedy)
        return IncrementalSample(latent, sketch, refinement, latent_log_prob, sketch_log_prob)

    def metadata(self):
        return {"method": "conditional_autoregressive_refiner_v1", "backbone": asdict(self.backbone_config),
                "editor": asdict(self.editor_config),
                "unused_backbone_fields": ["rank", "zeta", "anchor_weight", "sparse_weight", "use_refiner"]}


def trajectory_loss(trajectories, rewards, *, discount=1.0, baselines=None):
    """On-policy REINFORCE with discounted reward-to-go, averaged by episode.

    Caller supplies net rewards with all common business/communication/deployment
    costs already included. No nuclear penalty or duplicated edit charge. Optional
    baselines must be fixed before each action (e.g. a lagged running mean), never
    derived from that same action's outcome. Their tensors are detached here.
    """
    if not trajectories or len(trajectories) != len(rewards) or not math.isfinite(discount) or not 0 <= discount <= 1:
        raise ValueError("Nonempty aligned trajectories and discount in [0,1] required")
    if baselines is not None and len(baselines) != len(trajectories):
        raise ValueError("One baseline sequence per trajectory required")
    surrogates, objectives, lengths = [], [], []
    for episode, (samples, episode_rewards) in enumerate(zip(trajectories, rewards)):
        if not samples or len(samples) != len(episode_rewards):
            raise ValueError("One reward per sampled period required")
        if any(sample.refinement.mode != "sample" for sample in samples):
            raise ValueError("Trajectory loss requires on-policy sampled edits, not greedy/replayed edits")
        scores = torch.stack([sample.score_log_prob for sample in samples])
        r = torch.as_tensor(episode_rewards, dtype=scores.dtype, device=scores.device).detach()
        baseline = torch.zeros_like(r) if baselines is None else torch.as_tensor(
            baselines[episode], dtype=scores.dtype, device=scores.device).detach()
        if r.shape != scores.shape or baseline.shape != scores.shape:
            raise ValueError("Rewards and baselines must have one scalar per period")
        if not torch.isfinite(scores).all() or not torch.isfinite(r).all() or not torch.isfinite(baseline).all():
            raise ValueError("Nonfinite score, reward or baseline")
        returns, tail = [], r.new_zeros(())
        for value in r.flip(0):
            tail = value + discount * tail
            returns.append(tail)
        returns = torch.stack(returns[::-1])
        weights = discount ** torch.arange(len(r), device=r.device, dtype=r.dtype)
        surrogates.append(-((returns - baseline) * weights * scores).sum())
        objectives.append(-(weights * r).sum())
        lengths.append(len(samples))
    surrogate, objective = torch.stack(surrogates).mean(), torch.stack(objectives).mean()
    loss = objective + (surrogate - surrogate.detach())
    return loss, {"loss": objective.item(), "mean_discounted_net_return": -objective.item(),
                  "episodes": len(trajectories), "periods": sum(lengths), "discount": discount}
