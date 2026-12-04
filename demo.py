"""CPU smoke example: sample a graph, account for costs, take one gradient step."""
import argparse
import json
from types import SimpleNamespace
import torch
from icge import build_icge, EdgeCosts, EditLimits, trajectory_loss
from icge.accounting import ChannelLedger, channels
from icge.data import load_cases, public_view
from icge.features import public_features


def run(case_id='FORMAL-X1-0', seed=1701):
    case = load_cases()[case_id]
    public = public_view(case, 0, [], [[False]*6 for _ in range(6)])
    features, task, context, old, allowed = public_features(public)
    model = build_icge(seed)
    costs = EdgeCosts(torch.tensor(public['cost']), torch.full((6,6), public['add']),
                      torch.full((6,6), public['delete']))
    sample = model.sample(features, task, old_graph=old, public_context=context,
                          costs=costs, allowed_edges=allowed,
                          limits=EditLimits(public['max_edges'], public['budget']),
                          generator=torch.Generator().manual_seed(seed+1000))
    ledger = ChannelLedger(SimpleNamespace(**case))
    ledger.deploy(channels(sample.adjacency.tolist()), 'daily_graph')
    bill = ledger.report()
    # A cost-only diagnostic objective, not the inventory net-return experiment.
    reward = -bill['communication'] - bill['editing']
    loss, stats = trajectory_loss([[sample]], [[reward]])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    optimizer.zero_grad()
    loss.backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0))
    optimizer.step()
    return {
        'mode': 'untrained CPU smoke example; cost-only objective, no LLM execution',
        'case_id': case_id, 'seed': seed,
        'parameters': sum(p.numel() for p in model.parameters()),
        'encoder_parameters': sum(p.numel() for p in model.encoder.parameters()),
        'deployed_graph': sample.adjacency.int().tolist(),
        'edit_actions': [step.action.kind for step in sample.refinement.steps],
        'termination': sample.refinement.termination_reason,
        'communication_cost': bill['communication'], 'adjustment_cost': bill['editing'],
        'deployed_edge_changes': bill['graph_changes'],
        'gradient_norm_before_clipping': grad_norm,
        'cost_only_reward': reward, 'optimizer_steps': 1,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', default='FORMAL-X1-0', choices=sorted(load_cases()))
    parser.add_argument('--seed', default=1701, type=int)
    args = parser.parse_args()
    print(json.dumps(run(args.case, args.seed), indent=2))
