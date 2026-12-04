"""Original public-state feature packing for six roles."""
import torch

INPUT_DIM = 64
CONTEXT_DIM = 16

def public_features(public):
    """Every method sees the same public history, old graph, costs and masks."""
    history = public['history']
    last = history[-1] if history else {'order': 0., 'sales': 0.}
    average = sum(r['sales'] for r in history[-7:]) / max(1, len(history[-7:]))
    context = torch.tensor([public['t'] / 28, public['weekday'] / 6,
                            last['order'] / 100, last['sales'] / 100, average / 100,
                            *public['health'], public['max_edges'] / 30, public['budget'] / 10,
                            public['selling_price'] / 50, public['add'] / 10, public['delete'] / 10], dtype=torch.float32)
    old = torch.tensor(public['old_graph'], dtype=torch.float32)
    allowed = torch.tensor(public['allowed'], dtype=torch.bool)
    features = torch.zeros(6, INPUT_DIM)
    features[:, :6] = torch.eye(6)
    features[:, 6:22] = context
    features[:, 22:28] = old
    features[:, 28:34] = old.t()
    features[:, 34:40] = torch.tensor(public['cost']) / 10
    features[:, 40:46] = public['add'] / 10
    features[:, 46:52] = public['delete'] / 10
    features[:, 52:58] = allowed
    features[:, 58:64] = allowed.t()
    task = torch.zeros(INPUT_DIM)
    task[:16] = context
    task[16:52] = old.flatten()
    task[52:58] = allowed.sum(1) / 5
    task[58:64] = torch.tensor(public['cost']).sum(1) / 10
    return features, task, context, old, allowed
