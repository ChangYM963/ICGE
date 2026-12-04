# Experiments shown in the manuscript

[Back to the project overview](../README.md)

This page collects the manuscript's result figures, cost breakdown, and encoder ablation.
Figure and table numbers follow the paper. Main benchmark results are listed
in the [project overview](../README.md#main-results).

## Where the net-return gain comes from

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

![Accounting bridge and timing of graph adjustment costs](figures/cost_attribution.png)

**Figure 3.** Relative to No-Editor, collaboration savings of 9.242 account for a
net-return gain of 9.158. Cross-day adjustment contributes 68.08% of those savings.
AgentPrune and G-Designer incur intra-day switching costs of 23.64 and 22.41,
respectively, in their adapted execution flows.

In the paper's fixed-trajectory fee-waiver analysis, removing both final
aggregation fees and business intra-day switching fees gives mean returns of
58.40 for GPTSwarm, 60.17 for AgentPrune, and 59.91 for G-Designer, versus 60.59
for ICGE. These are recalculations of recorded trajectories.

## Update frequency and daily communication

![Internal strategies compared on return, edits, tokens, and active edges](figures/frequency_and_sparsity.png)

**Figure 4(a).** Two-day updates recover approximately 93.7% of ICGE's net-return
gain over No-Editor. ICGE and two-day inertia have similar returns and scores;
their main difference is daily traffic. ICGE uses 12.85 active edges per day,
compared with 16.30 under two-day inertia, and delivers 5.72k versus 7.36k tokens.

![Two-dimensional fixed-trajectory repricing frontier](figures/repricing_frontier.png)

**Figure 4(b).** Communication and adjustment fee multipliers are denoted by
α and β. On the recorded trajectories, ICGE's mean return minus that of two-day
inertia is approximately −0.90 + 1.05α + 0.43β. The zero boundary marks equal
returns; the default rates (1, 1) give a difference of approximately +0.58.

## Parameter-matched encoder ablation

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

## Scenario robustness and fee sensitivity

![Case win counts and leave-one-case-out return differences](figures/scenario_robustness.png)

**Figure 5(a).** ICGE wins 11 of 12 scenarios against each external baseline and
10 of 12 against No-Editor. Mean net-return gains remain positive after leaving
out any one scenario. Against No-Editor, the leave-one-out mean difference
ranges from 8.00 to 10.57.

![Net returns under fixed-trajectory adjustment-fee repricing](figures/fee_sensitivity.png)

**Figure 5(b).** With recorded trajectories held fixed, ICGE has the flattest
response to adjustment fees. Its repriced mean return exceeds the external
baselines above approximately 9.34% of the default adjustment fee.

## Information delivery and inventory outcomes

![Observed case comparisons for advance planning and sparse demand history](figures/case_evidence.png)

**Figure 6.** In Case 4A (seed 2027), both methods sell 11 units without stockouts.
ICGE orders 12 units versus 22 for No-Editor, ends with 4 versus 14 units in stock,
and obtains net returns of 146.773 versus 124.510.

In Case 1A (seed 1701), the sparse demand record does not reach the decision role
on Day 1 of the ICGE trace. That trace orders 100 units and ends with 101, while
the No-Editor trace orders one unit in total and ends with two. Net returns are
−34.684 and −10.466. The comparison describes observed runs; it does not isolate
the causal effect of a single message.
