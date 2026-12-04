"""Conditional ADD / DELETE / STOP refinement of a previous deployment graph.

Edges are directed (source, target). Cycles are permitted by the synchronous
executor. Only public features belong in the conditioner; private role messages
are sent after graph deployment. This module does not invoke any LLM or tool.
"""
from dataclasses import asdict, dataclass
import math
from typing import Optional, Sequence

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class EditorConfig:
    context_dim: int = 8
    hidden_dim: int = 64
    max_edits: int = 12
    temperature: float = 1.0

    def __post_init__(self):
        for value in (self.context_dim, self.hidden_dim, self.max_edits):
            if type(value) is not int or value < 0:
                raise ValueError("Dimensions and edit budget must be nonnegative integers")
        if self.hidden_dim < 1 or not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Positive hidden dimension and finite positive temperature required")


@dataclass(frozen=True)
class EdgeCosts:
    communication: Tensor  # cost per deployment period (all rounds included by caller)
    add: Tensor            # deployment cost for absent -> present relative to old graph
    delete: Tensor         # deployment cost for present -> absent relative to old graph

    @classmethod
    def constant(cls, n, *, communication=1.0, add=0.5, delete=0.5, device=None):
        return cls(*(torch.full((n, n), float(v), device=device)
                     for v in (communication, add, delete)))


@dataclass(frozen=True)
class EditLimits:
    max_edges: Optional[int] = None
    max_communication_cost: Optional[float] = None

    def __post_init__(self):
        if self.max_edges is not None and (type(self.max_edges) is not int or self.max_edges < 0):
            raise ValueError("Edge budget must be a nonnegative integer")
        if self.max_communication_cost is not None and (
                not math.isfinite(self.max_communication_cost) or self.max_communication_cost < 0):
            raise ValueError("Communication budget must be finite and nonnegative")


@dataclass(frozen=True)
class EditAction:
    kind: str
    source: Optional[int] = None
    target: Optional[int] = None

    def __post_init__(self):
        if self.kind not in ("ADD", "DELETE", "STOP"):
            raise ValueError("Unknown edit action")
        if self.kind == "STOP":
            if self.source is not None or self.target is not None:
                raise ValueError("STOP has no endpoints")
        elif any(type(x) is not int or x < 0 for x in (self.source, self.target)):
            raise ValueError("Edit endpoints must be nonnegative integers")

    def index(self, n):
        if self.kind == "STOP":
            return 2 * n * n
        if self.source >= n or self.target >= n:
            raise ValueError("Endpoint outside graph")
        return (n * n if self.kind == "DELETE" else 0) + self.source * n + self.target

    @classmethod
    def from_index(cls, index, n):
        if index == 2 * n * n:
            return cls("STOP")
        kind = "ADD" if index < n * n else "DELETE"
        edge = index % (n * n)
        return cls(kind, edge // n, edge % n)


@dataclass
class EditStep:
    action: EditAction
    log_prob: Tensor
    entropy: Tensor
    legal_actions: int


@dataclass
class EditResult:
    adjacency: Tensor
    steps: tuple
    log_prob: Tensor
    termination_reason: str
    mode: str
    communication_cost: float
    deployment_edit_cost: float

    @property
    def stopped(self):
        return self.termination_reason == "STOP"

    def diagnostics(self):
        return {"adjacency": self.adjacency.int().tolist(), "mode": self.mode,
                "termination_reason": self.termination_reason, "stopped": self.stopped,
                "edit_count": sum(s.action.kind != "STOP" for s in self.steps),
                "sequence_log_prob": self.log_prob.detach().item(),
                "communication_cost": self.communication_cost,
                "deployment_edit_cost": self.deployment_edit_cost,
                "actions": [dict(asdict(s.action), log_prob=s.log_prob.detach().item(),
                                 entropy=s.entropy.detach().item(), legal_actions=s.legal_actions)
                            for s in self.steps]}


def binary_graph(value, n, device, name):
    if value.shape != (n, n) or value.device != device or not torch.all((value == 0) | (value == 1)):
        raise ValueError(f"{name} must be binary N by N on the feature device")
    return value.detach().bool().clone()


class ConditionalEditRefiner(nn.Module):
    """One policy distribution over all legal edits and STOP at each step.

    Pair scores depend on current graph, old graph, sketch, endpoint features,
    public context, heterogeneous costs and a GRU edit-history state. Intermediate
    toggles are allowed and counted in edit_count. Deployment cost is charged on
    the final graph difference; edit-limit truncation is never mislabeled STOP.
    """
    PAIR_SCALARS = 10
    GLOBAL_SCALARS = 6

    def __init__(self, node_dim: int, config: EditorConfig):
        super().__init__()
        if type(node_dim) is not int or node_dim < 1:
            raise ValueError("Positive node dimension required")
        self.node_dim, self.config = node_dim, config
        h = config.hidden_dim
        self.pair_encoder = nn.Sequential(
            nn.Linear(2 * node_dim + config.context_dim + self.PAIR_SCALARS, h), nn.Tanh(),
            nn.Linear(h, h), nn.Tanh())
        self.initial_state = nn.Linear(node_dim + config.context_dim + self.GLOBAL_SCALARS, h)
        self.edit_head = nn.Sequential(nn.Linear(2 * h + self.GLOBAL_SCALARS, h), nn.Tanh(), nn.Linear(h, 2))
        self.stop_head = nn.Sequential(nn.Linear(2 * h + self.GLOBAL_SCALARS, h), nn.Tanh(), nn.Linear(h, 1))
        self.history = nn.GRUCell(h + 2, h)

    def _validate(self, sketch, nodes, old_graph, context, costs, allowed_edges, limits):
        parameter = next(self.parameters())
        if nodes.ndim != 2 or len(nodes) < 1 or nodes.shape[1] != self.node_dim:
            raise ValueError("Node representations must be nonempty N by node_dim")
        if nodes.device != parameter.device or nodes.dtype != parameter.dtype or not torch.isfinite(nodes).all():
            raise ValueError("Node features must be finite and match module device/dtype")
        n, device = len(nodes), nodes.device
        if context.shape != (self.config.context_dim,) or context.device != device or not torch.isfinite(context).all():
            raise ValueError("Invalid public context")
        if sketch.shape != (n, n) or sketch.device != device or not torch.isfinite(sketch).all():
            raise ValueError("Invalid sketch")
        if torch.any((sketch < 0) | (sketch > 1)):
            raise ValueError("Sketch scores must lie in [0,1]")
        old = binary_graph(old_graph, n, device, "Old graph")
        allowed = ~torch.eye(n, dtype=torch.bool, device=device)
        if allowed_edges is not None:
            allowed &= binary_graph(allowed_edges, n, device, "Allowed edges")
        if old[~allowed].any():
            raise ValueError("Old graph is infeasible: forbidden edge or self-loop; repair explicitly upstream")
        for matrix in (costs.communication, costs.add, costs.delete):
            if matrix.shape != (n, n) or matrix.device != device or not torch.isfinite(matrix).all() or (matrix < 0).any():
                raise ValueError("Cost matrices must be finite, nonnegative N by N on the feature device")
        max_edges = int(allowed.sum()) if limits.max_edges is None else limits.max_edges
        if int(old.sum()) > max_edges:
            raise ValueError("Old graph already exceeds edge budget")
        if limits.max_communication_cost is not None and self._comm(old, costs) > limits.max_communication_cost + 1e-9:
            raise ValueError("Old graph already exceeds communication budget")
        return old, allowed, max_edges

    @staticmethod
    def _comm(graph, costs):
        return (graph * costs.communication.double()).sum().item()

    def _global(self, graph, step, max_edges, costs, limits, like):
        space = max(1, graph.numel() - len(graph))
        cap = limits.max_communication_cost
        return like.new_tensor([int(graph.sum()) / space, max_edges / space,
                                step / max(1, self.config.max_edits),
                                math.log1p(self._comm(graph, costs)),
                                0.0 if cap is None else math.log1p(cap), float(cap is not None)])

    def _pairs(self, sketch, nodes, graph, old, context, costs, allowed):
        n = len(nodes)
        src, dst = nodes[:, None, :].expand(n, n, -1), nodes[None, :, :].expand(n, n, -1)
        out_degree = graph.sum(1).to(nodes.dtype)[:, None].expand(n, n) / max(1, n - 1)
        in_degree = graph.sum(0).to(nodes.dtype)[None, :].expand(n, n) / max(1, n - 1)
        scalars = torch.stack([sketch.to(nodes.dtype), graph.to(nodes.dtype), old.to(nodes.dtype),
                               costs.communication.log1p().to(nodes.dtype), costs.add.log1p().to(nodes.dtype),
                               costs.delete.log1p().to(nodes.dtype), allowed.to(nodes.dtype),
                               out_degree, in_degree, (graph != old).to(nodes.dtype)], dim=-1)
        public = context.to(nodes.dtype).expand(n, n, -1)
        return self.pair_encoder(torch.cat([src, dst, public, scalars], dim=-1))

    @staticmethod
    def _mask(graph, allowed, costs, limits, max_edges):
        add = allowed & ~graph
        if int(graph.sum()) >= max_edges:
            add = torch.zeros_like(add)
        if limits.max_communication_cost is not None:
            current = (graph * costs.communication.double()).sum()
            add &= current + costs.communication.double() <= limits.max_communication_cost + 1e-9
        return torch.cat([add.flatten(), (allowed & graph).flatten(),
                          torch.ones(1, dtype=torch.bool, device=graph.device)])

    def forward(self, sketch: Tensor, node_repr: Tensor, old_graph: Tensor, public_context: Tensor,
                costs: EdgeCosts, *, allowed_edges=None, limits=None, generator=None,
                greedy=False, actions: Optional[Sequence[EditAction]] = None) -> EditResult:
        """Sample, greedily decode, or replay a specified sequence to score it.

        Replay enforces the same masks. It requires STOP before the edit cap, or
        exactly max_edits non-STOP actions. Replay/greedy outputs are not eligible
        for the on-policy trajectory loss used by IncrementalDesigner.
        """
        if greedy and actions is not None:
            raise ValueError("Choose greedy decoding or sequence replay")
        limits = EditLimits() if limits is None else limits
        old, allowed, max_edges = self._validate(sketch, node_repr, old_graph, public_context,
                                                  costs, allowed_edges, limits)
        n, graph = len(node_repr), old.clone()
        global_state = self._global(graph, 0, max_edges, costs, limits, node_repr)
        hidden = torch.tanh(self.initial_state(torch.cat([node_repr.mean(0), public_context.to(node_repr.dtype), global_state])))
        steps = []
        reason = "edit_limit"
        for step in range(self.config.max_edits):
            global_state = self._global(graph, step, max_edges, costs, limits, node_repr)
            pairs = self._pairs(sketch, node_repr, graph, old, public_context, costs, allowed)
            pair_logits = self.edit_head(torch.cat([pairs, hidden.expand(n, n, -1),
                                                    global_state.expand(n, n, -1)], dim=-1))
            pool = (pairs * allowed.unsqueeze(-1)).sum((0, 1)) / allowed.sum().clamp_min(1)
            stop = self.stop_head(torch.cat([hidden, pool, global_state]))
            logits = torch.cat([pair_logits[..., 0].flatten(), pair_logits[..., 1].flatten(), stop]) / self.config.temperature
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite policy logits")
            mask = self._mask(graph, allowed, costs, limits, max_edges)
            distribution = torch.distributions.Categorical(logits=logits.masked_fill(~mask, -torch.inf))
            if actions is not None:
                if step >= len(actions):
                    raise ValueError("Replay ended before STOP or edit limit")
                index = actions[step].index(n)
            elif greedy:
                index = int(distribution.logits.argmax())
            else:
                index = int(torch.multinomial(distribution.probs, 1, generator=generator))
            if not mask[index]:
                raise ValueError("Replay contains an illegal edit")
            action = EditAction.from_index(index, n)
            steps.append(EditStep(action, distribution.log_prob(torch.tensor(index, device=graph.device)),
                                  distribution.entropy(), int(mask.sum())))
            if action.kind == "STOP":
                reason = "STOP"
                break
            # New tensor each step: do not mutate a value retained by autograd.
            updated = graph.clone()
            updated[action.source, action.target] = action.kind == "ADD"
            graph = updated
            kind = node_repr.new_tensor([float(action.kind == "ADD"), float(action.kind == "DELETE")])
            hidden = self.history(torch.cat([pairs[action.source, action.target], kind]), hidden)
        if actions is not None and len(actions) != len(steps):
            raise ValueError("Replay contains actions after STOP or beyond the edit limit")
        # At max_edits there is no fabricated STOP probability.
        log_prob = torch.stack([s.log_prob for s in steps]).sum() if steps else self.initial_state.weight.sum() * 0
        edit_cost = ((graph & ~old) * costs.add.double() + (old & ~graph) * costs.delete.double()).sum().item()
        return EditResult(graph, tuple(steps), log_prob, reason,
                          "replay" if actions is not None else "greedy" if greedy else "sample",
                          self._comm(graph, costs), edit_cost)

    def metadata(self):
        return {"node_dim": self.node_dim, **asdict(self.config)}
