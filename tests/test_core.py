import copy
from dataclasses import replace
from types import SimpleNamespace
import unittest

import torch

from icge import build_icge, EdgeCosts, EditLimits, EditAction, trajectory_loss
from icge.accounting import ChannelLedger
from icge.data import load_cases, public_view
from icge.editor import ConditionalEditRefiner, EditorConfig
from icge.features import public_features


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.editor = ConditionalEditRefiner(4, EditorConfig(context_dim=2, hidden_dim=8, max_edits=3))
        self.old = torch.zeros(3, 3, dtype=torch.bool)
        self.nodes = torch.randn(3, 4)
        self.context = torch.zeros(2)
        self.sketch = torch.full((3, 3), 0.5)
        self.costs = EdgeCosts.constant(3, communication=0.04, add=0.2, delete=0.1)

    def replay(self, actions, **kwargs):
        return self.editor(self.sketch, self.nodes, self.old, self.context, self.costs,
                           actions=actions, **kwargs)

    def test_formal_architecture_and_gradient(self):
        model = build_icge()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 10988)
        self.assertEqual(sum(p.numel() for p in model.encoder.parameters()), 2216)
        case = load_cases()['FORMAL-X1-0']
        state = public_view(case, 0, [], [[False]*6 for _ in range(6)])
        x, task, context, old, allowed = public_features(state)
        sample = model.sample(x, task, old_graph=old, public_context=context,
                              costs=EdgeCosts.constant(6, communication=0.04, add=0.2, delete=0.1),
                              allowed_edges=allowed, limits=EditLimits(max_edges=30),
                              generator=torch.Generator().manual_seed(2701))
        self.assertFalse(sample.adjacency.diagonal().any())
        self.assertLessEqual(len(sample.refinement.steps), 12)
        loss, _ = trajectory_loss([[sample]], [[-1.0]])
        loss.backward()
        for module in (model.encoder, model.sketch_decoder, model.refiner):
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
            self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0)
        with self.assertRaisesRegex(ValueError, 'on-policy'):
            trajectory_loss([[replace(sample, refinement=replace(sample.refinement, mode='greedy'))]], [[-1.0]])

    def test_temporary_reverse_is_not_a_deployed_change(self):
        result = self.replay([EditAction('ADD', 0, 1), EditAction('DELETE', 0, 1), EditAction('STOP')])
        self.assertFalse(result.adjacency.any())
        self.assertEqual(result.deployment_edit_cost, 0)
        self.assertEqual(result.communication_cost, 0)
        self.assertEqual(result.diagnostics()['edit_count'], 2)

    def test_masks_and_stop(self):
        result = self.replay([EditAction('STOP')], limits=EditLimits(max_edges=0))
        self.assertEqual(result.steps[0].legal_actions, 1)
        for action, limits in [(EditAction('ADD', 0, 0), EditLimits()),
                               (EditAction('DELETE', 0, 1), EditLimits()),
                               (EditAction('ADD', 0, 1), EditLimits(max_edges=0)),
                               (EditAction('ADD', 0, 1), EditLimits(max_communication_cost=0.03))]:
            with self.subTest(action=action, limits=limits):
                with self.assertRaisesRegex(ValueError, 'illegal edit'):
                    self.replay([action, EditAction('STOP')], limits=limits)
        allowed = ~torch.eye(3, dtype=torch.bool)
        allowed[0, 1] = False
        with self.assertRaisesRegex(ValueError, 'illegal edit'):
            self.replay([EditAction('ADD', 0, 1), EditAction('STOP')], allowed_edges=allowed)

    def test_edit_limit_does_not_invent_stop(self):
        self.editor = ConditionalEditRefiner(4, EditorConfig(context_dim=2, hidden_dim=8, max_edits=1))
        result = self.replay([EditAction('ADD', 0, 1)])
        self.assertFalse(result.stopped)
        self.assertEqual(result.termination_reason, 'edit_limit')
        self.assertEqual(len(result.steps), 1)
        self.assertAlmostEqual(result.deployment_edit_cost, 0.2)

    def test_invalid_old_graph_is_rejected(self):
        self.old[0, 0] = True
        with self.assertRaisesRegex(ValueError, 'infeasible'):
            self.replay([EditAction('STOP')])

    def test_physical_channel_accounting_across_rounds_and_days(self):
        ledger = ChannelLedger(SimpleNamespace(**load_cases()['FORMAL-X1-0']))
        ledger.deploy([('D1', 'C')], 'round1')
        ledger.deploy([('D1', 'C')], 'round2')
        self.assertAlmostEqual(ledger.report()['communication'], 0.04)
        self.assertAlmostEqual(ledger.report()['editing'], 0.2)
        ledger.begin_day()
        ledger.deploy([('D1', 'C')], 'next_day')
        self.assertAlmostEqual(ledger.report()['editing'], 0)
        ledger.deploy([('S1', 'C')], 'changed_deployment')
        self.assertAlmostEqual(ledger.report()['communication'], 0.08)
        self.assertAlmostEqual(ledger.report()['editing'], 0.3)

    def test_private_and_future_truth_do_not_enter_policy_state(self):
        cases = load_cases()
        self.assertEqual(set(cases), {'FORMAL-X1-0', 'FORMAL-X4-0'})
        for case in cases.values():
            altered = copy.deepcopy(case)
            for field in ('history', 'demand', 'purchase', 'delays'):
                altered[field] = [9999] * len(altered[field])
            altered['notices'] = [{'text': 'withheld private notice'}]
            altered['prices'][1:] = [9999] * 10
            old = [[False]*6 for _ in range(6)]
            self.assertEqual(public_view(case, 0, [], old), public_view(altered, 0, [], old))


if __name__ == '__main__':
    unittest.main()
