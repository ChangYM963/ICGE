# ICGE

Preview implementation for **Cost-Aware Incremental Communication Graph Editing
for Continuously Operated Multi-Agent Systems**.

ICGE maintains a directed communication graph across decision periods. A
task-role encoder and continuous link proposer condition an autoregressive
ADD / DELETE / STOP editor, which starts from the previous deployed graph.
The policy is trained with trajectory returns that include communication and
graph adjustment costs.

[Method](#method) · [Main results](#main-results) · [Experiments](docs/experiments.md) · [Run locally](#run-locally)

## Method

![Three communication-graph maintenance paradigms](docs/figures/maintenance_paradigms.png)

*Figure 1.* Daily full-graph deployment, periodic updates, and state-dependent
local editing differ in both switching frequency and daily communication scale.

![ICGE encoder, link proposer, bounded editor, and trajectory learning](docs/figures/icge_architecture.png)

*Figure 2.* ICGE encodes the previous graph, proposes link affinities, and performs
up to 12 valid ADD / DELETE / STOP actions. Business LLMs remain frozen while
trajectory net returns train the graph policy.

## Main results

The figures and tables below report the manuscript's full experiments; the
runnable preview contains the core policy and two example cases.

Selected metrics from Table 2: 12 replenishment scenarios, two seeds, 24 episodes
and 2,496 frozen-LLM calls per method. Returns are mean simulation currency per
episode; tokens count cross-role deliveries in thousands per decision day;
edits count deployed edge additions and removals per episode. Score is the
paper's scenario-normalized net-return measure.

| Method | Score ↑ | Net return ↑ | Fill rate (%) ↑ | Tokens (k/day) ↓ | Deployed edits ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| **ICGE** | 0.587 | **60.59** | 99.65 | 5.72 | **58.3** |
| No-Editor | 0.473 | 51.44 | 99.54 | 7.47 | 119.8 |
| 2-Day Inertia | **0.593** | 60.01 | 98.70 | 7.36 | 61.3 |
| GPTSwarm | 0.489 | 54.13 | 99.54 | **4.20** | 113.3 |
| AgentPrune | 0.205 | 31.02 | 99.62 | 5.29 | 277.8 |
| G-Designer | 0.222 | 31.99 | **100.00** | 7.69 | 269.8 |

The first three methods share a proposer architecture and two-round executor;
the external baselines retain their adapted multi-stage or aggregation flows.

- Relative to No-Editor, ICGE raises mean net return by **17.80%** and reduces
  deployed edits by **51.30%**.
- Relative to 2-Day Inertia, net returns are comparable (**60.59 vs. 60.01**),
  while ICGE reduces delivered tokens by **22.37%** and active edges by **21.15%**.

![Net return, deployed edits, delivered tokens, and active edges](docs/figures/frequency_and_sparsity.png)

*Figure 4(a).* Reducing update frequency retains dense daily traffic; incremental
editing also reduces the number of active communication channels.

See the [experiment gallery](docs/experiments.md) for cost attribution,
parameter-matched encoder ablation, scenario robustness, fee sensitivity,
and the two case comparisons shown in the manuscript.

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
incremental editor replaces that refinement stage. `build_icge` constructs the
stochastic-latent policy used in the formal experiments. Role indicators enter through the public node features.

## Data and attribution

Demand windows are derived from [MABIM / ReplenishmentEnv](https://github.com/VictorYXL/ReplenishmentEnv).
Business notices and supply-event schedules are constructed experimental inputs.
Upstream provenance and its license are preserved in `data/cases_preview.json`
and `third_party/MABIM_LICENSE`. The backbone was locally implemented from the
G-Designer formulation; this repository is the ICGE preview, not a distribution
of the external authors' baseline implementation. See [NOTICE](NOTICE).
