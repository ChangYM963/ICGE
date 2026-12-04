# Preview data

`cases_preview.json` contains two of the twelve formal test scenarios:

| Case ID | Paper label | Role in the suite |
| --- | --- | --- |
| `FORMAL-X1-0` | 1A | Baseline operation and graph reuse |
| `FORMAL-X4-0` | 4A | Advance information and supply planning |

The case records are copied without changing their field values. Each includes
28 historical demand days, 8 decision days and 3 settlement days. The complete
development and test collections are withheld from this preview. The subset is
for inspecting the data format and running the core example, not a replacement
evaluation benchmark. It was selected for inspection, not by performance.

## Provenance

Demand source: MABIM / ReplenishmentEnv, commit
`e667565615461ecd4102a60ad1ecd6b772e357d6`, file
`ReplenishmentEnv/data/sku2778/sku2778.demand.csv`. Its SHA-256 is recorded in the
JSON metadata. The upstream repository carries Apache-2.0; a copy is provided
in `third_party/MABIM_LICENSE`. This derived dataset selects short demand windows
and combines them with constructed prices, supply events, observations and
private notices. It is semi-synthetic, not an enterprise field dataset.

Each record's `source_sha256` hashes all its other fields using UTF-8 JSON with
sorted keys, no ASCII escaping, and separators `(',', ':')`. The loader checks
this checksum. Original Chinese case descriptions and notices are retained.

## Field groups and information boundaries

- `history`, `original_demand`, `demand`, `sku`, `start`: demand window and origin.
- `prices`, `purchase`, `leads`, `delays`, `initial_stock`, `initial_pipeline`:
  business simulator inputs. Future values are simulator truth.
- `cost`, `add`, `delete`, `allowed`, `max_edges`, `budget`: communication fees,
  adjustment fees and graph feasibility. `cost` covers both daily rounds.
- `notices`, `crm_cutoff`, `duplicate_days`, `repeat_days`: private information
  availability and event schedules, not graph-policy inputs.
- `public_health`: the six roles' public availability indicators by decision day.
- `reward_scale`, `primary_scale`: stored experiment normalization constants;
  the smoke example does not use these to compute benchmark scores.

`icge.data.public_view` exposes only public state to the graph policy. Private
demand, notices and future realizations must be routed through the business
executor in a full experiment. The included example uses day 0, before any
business action, and does not substitute demand truth for observed sales.
