# ICGE

Preview implementation for **Cost-Aware Incremental Communication Graph Editing
for Continuously Operated Multi-Agent Systems**.

ICGE maintains a directed communication graph across decision periods. A
task-role encoder and continuous link proposer condition an autoregressive
ADD / DELETE / STOP editor, which starts from the previous deployed graph.
The policy is trained with trajectory returns that include communication and
graph adjustment costs.

[Method](#method) · [Main results](#main-results) · [Experiments](#experiments) · [Encoder ablation](#parameter-matched-encoder-ablation) · [Run locally](#run-locally)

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

**Table 2.** Main benchmark: 12 replenishment scenarios, two seeds, 24 episodes
and 2,496 frozen-LLM calls per method. Operating return, communication cost,
adjustment cost, and net return are means in simulation currency per episode;
tokens count cross-role deliveries in thousands per decision day;
edits count deployed edge additions and removals per episode. Score is the
paper's scenario-normalized net-return measure.

| Method | Score ↑ | Operating return Π | Comm. cost | Adj. cost | Net return ↑ | Fill (%) ↑ | Tokens (k/day) ↓ | Edits ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ICGE** | 0.587 | 72.78 | 3.94 | 8.25 | **60.59** | 99.65 | 5.72 | **58.3** |
| No-Editor | 0.473 | 72.86 | 4.99 | 16.43 | 51.44 | 99.54 | 7.47 | 119.8 |
| 2-Day Inertia | **0.593** | 73.68 | 4.99 | 8.68 | 60.01 | 98.70 | 7.36 | 61.3 |
| GPTSwarm | 0.489 | 73.65 | 4.15 | 15.37 | 54.13 | 99.54 | **4.20** | 113.3 |
| AgentPrune | 0.205 | 75.35 | 7.01 | 37.32 | 31.02 | 99.62 | 5.29 | 277.8 |
| G-Designer | 0.222 | 76.03 | 7.64 | 36.40 | 31.99 | **100.00** | 7.69 | 269.8 |

The first three methods share a proposer architecture and two-round executor;
the external baselines retain their adapted multi-stage or aggregation flows.

- Relative to No-Editor, ICGE raises mean net return by **17.80%** and reduces
  deployed edits by **51.30%**.
- Relative to 2-Day Inertia, net returns are comparable (**60.59 vs. 60.01**),
  while ICGE reduces delivered tokens by **22.37%** and active edges by **21.15%**.

## Experiments

### Where the net-return gain comes from

**Table 3.** Collaboration cost breakdown, in mean simulation currency per
episode. Slash-separated entries follow the paired components in each row.

*Panel A: connection purpose.*

| Cost component | ICGE | No-Editor | GPTSwarm | AgentPrune | G-Designer |
| --- | ---: | ---: | ---: | ---: | ---: |
| Business / final aggregation: communication | 3.9400 / 0 | 4.9942 / 0 | 3.1583 / 0.9875 | 5.1733 / 1.8400 | 5.7983 / 1.8400 |
| Business / final aggregation: adjustment | 8.2458 / 0 | 16.4333 / 0 | 12.0896 / 3.2833 | 25.2458 / 12.0750 | 24.3250 / 12.0750 |
| **Total collaboration cost** | 12.1858 | 21.4275 | 19.5187 | 44.3342 | 44.0383 |

*Panel B: adjustment timing.*

| Cost component | ICGE | No-Editor | GPTSwarm | AgentPrune | G-Designer |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial build / intra-day switching | 1.0500 / 0 | 2.9458 / 0 | 2.3583 / 0 | 1.1500 / 23.6375 | 1.8583 / 22.4104 |
| Cross-day modification | 7.1958 | 13.4875 | 13.0146 | 12.5333 | 12.1312 |

![Accounting bridge and timing of graph adjustment costs](docs/figures/cost_attribution.png)

**Figure 3.** Relative to No-Editor, collaboration savings of 9.242 account for a
net-return gain of 9.158. Cross-day adjustment contributes 68.08% of those savings.
AgentPrune and G-Designer incur intra-day switching costs of 23.64 and 22.41,
respectively, in their adapted execution flows.

In the paper's fixed-trajectory fee-waiver analysis, removing both final
aggregation fees and business intra-day switching fees gives mean returns of
58.40 for GPTSwarm, 60.17 for AgentPrune, and 59.91 for G-Designer, versus 60.59
for ICGE. These are recalculations of recorded trajectories.

### Update frequency and daily communication

![Internal strategies compared on return, edits, tokens, and active edges](docs/figures/frequency_and_sparsity.png)

**Figure 4(a).** Two-day updates recover approximately 93.7% of ICGE's net-return
gain over No-Editor. ICGE and two-day inertia have similar returns and scores;
their main difference is daily traffic. ICGE uses 12.85 active edges per day,
compared with 16.30 under two-day inertia, and delivers 5.72k versus 7.36k tokens.

![Two-dimensional fixed-trajectory repricing frontier](docs/figures/repricing_frontier.png)

**Figure 4(b).** Communication and adjustment fee multipliers are denoted by
α and β. On the recorded trajectories, ICGE's mean return minus that of two-day
inertia is approximately −0.90 + 1.05α + 0.43β. The zero boundary marks equal
returns; the default rates (1, 1) give a difference of approximately +0.58.

### Parameter-matched encoder ablation

**Table 4.** Both encoders have 2,216 parameters within a 10,988-parameter policy.
The ablation uses 48 episodes and 4,992 LLM calls per encoder, a separate
evaluation from the 24-episode main benchmark.

| Encoder | Score ↑ | Net return ↑ | Fill rate (%) ↑ | Communication cost | Adjustment cost | Tokens (k/day) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GNN (2-layer GCN) | **0.545** | **58.99** | **98.31** | 3.92 | 8.27 | 5.61 |
| Node-wise MLP | 0.413 | 50.77 | 96.01 | 3.89 | 8.30 | **5.52** |

GNN raises mean net return by 8.22 and fill rate by 2.30 percentage points at
similar collaboration cost. The 12 scenarios split 6–6 in wins, with larger
GNN gains in outages and composite events. Return and cost columns are means
in simulation currency per episode.

### Scenario robustness and fee sensitivity

![Case win counts and leave-one-case-out return differences](docs/figures/scenario_robustness.png)

**Figure 5(a).** ICGE wins 11 of 12 scenarios against each external baseline and
10 of 12 against No-Editor. Mean net-return gains remain positive after leaving
out any one scenario. Against No-Editor, the leave-one-out mean difference
ranges from 8.00 to 10.57.

![Net returns under fixed-trajectory adjustment-fee repricing](docs/figures/fee_sensitivity.png)

**Figure 5(b).** With recorded trajectories held fixed, ICGE has the flattest
response to adjustment fees. Its repriced mean return exceeds the external
baselines above approximately 9.34% of the default adjustment fee.

### Information delivery and inventory outcomes

![Observed case comparisons for advance planning and sparse demand history](docs/figures/case_evidence.png)

**Figure 6.** In Case 4A (seed 2027), both methods sell 11 units without stockouts.
ICGE orders 12 units versus 22 for No-Editor, ends with 4 versus 14 units in stock,
and obtains net returns of 146.773 versus 124.510.

In Case 1A (seed 1701), the sparse demand record does not reach the decision role
on Day 1 of the ICGE trace. That trace orders 100 units and ends with 101, while
the No-Editor trace orders one unit in total and ends with two. Net returns are
−34.684 and −10.466. The comparison describes observed runs; it does not isolate
the causal effect of a single message.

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
