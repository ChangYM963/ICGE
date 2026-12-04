# ICGE

Preview implementation for **Cost-Aware Incremental Communication Graph Editing
for Continuously Operated Multi-Agent Systems**.

ICGE maintains a directed communication graph across decision periods. A
task-role encoder and continuous link proposer condition an autoregressive
ADD / DELETE / STOP editor, which starts from the previous deployed graph.
The policy is trained with trajectory returns that include communication and
graph adjustment costs.

## Release scope

This preview contains the core graph policy, public-state feature construction,
physical-channel accounting, the trajectory policy-gradient loss, and two
semi-synthetic case records (1A and 4A). The formal architecture has 10,988
parameters, including 2,216 in the encoder; weights are randomly initialized.

The complete training/evaluation pipeline, frozen-LLM executor, external baseline
adapters, remaining cases, and trained checkpoints are not included in this
preview. **The complete experimental code and dataset will be released upon
acceptance.** This preview does not reproduce the paper's performance tables.

## Run locally

Use Python 3.10 or 3.11 in a fresh virtual environment, then run from this folder:

```bash
python -m pip install -r requirements.txt
python demo.py
python demo.py --case FORMAL-X4-0
python -m unittest discover -s tests -v
```

The example runs on CPU, without API credentials or model downloads. It samples
one first-day graph from an untrained policy, reports its communication and
deployment adjustment charges, and performs one gradient step using a cost-only
diagnostic reward. It does not simulate business decisions or estimate net
returns. The case records are real inputs to our semi-synthetic experimental
suite; see [the data description](data/README.md).

## Source layout

| File | Content |
| --- | --- |
| `icge/backbone.py` | Task-augmented variational GCN and continuous link proposer |
| `icge/editor.py` | Conditional edit policy, masks, GRU history, and stopping |
| `icge/model.py` | Formal ICGE architecture and initialization |
| `icge/incremental.py` | Graph sampling interface and trajectory loss |
| `icge/features.py` | Public-state feature packing for six roles |
| `icge/accounting.py` | Daily channel activation and deployed-graph switching costs |
| `icge/data.py` | Preview case loading, checksums, and public observations |

Edges use the `(source, target)` convention. A virtual task node is used only by
the encoder/proposer. It is not an execution channel or a free aggregation node.
Communication is charged once per active directed channel per day, covering
both communication rounds. Edit costs are charged on deployed graph changes;
temporary ADD/DELETE reversals inside the editor are not billed as deployments.
The loss accepts on-policy sampled trajectories and rejects greedy/replayed
edit sequences.

The backbone retains the shared configuration structure of the experiment's
G-Designer reconstruction. Its legacy low-rank fields are unused by ICGE; the
incremental editor replaces that refinement stage. `build_icge` constructs the stochastic-latent policy used in the formal
experiments. Role indicators enter through the public node features.

## Data and attribution

Demand windows are derived from [MABIM / ReplenishmentEnv](https://github.com/VictorYXL/ReplenishmentEnv).
Business notices and supply-event schedules are constructed experimental inputs.
Upstream provenance and its license are preserved in `data/cases_preview.json`
and `third_party/MABIM_LICENSE`. The backbone was locally implemented from the
G-Designer formulation; this repository is the ICGE preview, not a distribution
of the external authors' baseline implementation. See [NOTICE](NOTICE).
