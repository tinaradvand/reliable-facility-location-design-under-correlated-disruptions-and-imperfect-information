# Reliable Facility Location Design under Correlated Disruptions and Imperfect Information

This code implements a reliable facility-location problem with imperfect
information and mixed correlated facility disruptions. Customers visit open
facilities sequentially, learn a facility's status upon arrival, and may stop
with an unserved-demand penalty.

## Components

- `instances.py`: reproducible spatial instances with mixed positive and
  negative correlations, metric travel costs, heterogeneous marginal failure
  probabilities, and customer-specific fifth-nearest-facility penalties.
- `model.py`: compact Formulation II and exact Gurobi solution, with station
  completion and optional station ordering.
- `heuristic.py`: Christofides facility ordering, complete facility blocks,
  and feasible-prefix repair for valid upper bounds.
- `lagrangian.py`: LP-customer Lagrangian relaxation with
  disaggregated pair cuts and 0.7 deflected subgradient updates.
- `branch_and_bound.py`: best-bound Lagrangian branch-and-bound on facility
  openings, with inherited multipliers and exact fixed-opening leaves.
- `perfect_information.py`: full-information station-product reformulation and
  fixed-design cost evaluation based on Xie, An, and Ouyang (2019).
- `studies.py`: matched dependence levels and fixed-policy evaluation for the
  cost of ignoring correlations.

## Benchmark data

The 19 main benchmark instances reported in Table 2 are available as numerical
JSON inputs in [instances/table2/](instances/table2/). See the
[data documentation](instances/README.md) for units, field definitions, and
loading instructions, and the [instance index](instances/index.csv) for seeds,
station counts, and checksums.

## Installation

Python 3.10 or later and a working Gurobi license are required.

```text
pip install -e .
```

The code was tested with Python 3.12, Gurobi 12.0.2,
NumPy 1.26.4, and NetworkX 3.2.1.

## Public functions

The package exports:

| Function | Purpose |
|---|---|
| `build_mixed_grid_data(...)` | Generate and validate a mixed-correlation instance. |
| `dependence_level(data, alpha)` | Preserve facility marginals while moving from independence (`alpha=0`) to the generated mixed distribution (`alpha=1`). |
| `run_exact(...)` | Solve compact Formulation II with optional station ordering. |
| `run_lr(...)` | Run LP pair-cut, deflected LR with optional station ordering. |
| `run_lagrangian_bb(...)` | Run Lagrangian branch-and-bound with optional station ordering. |
| `evaluate_paths(data, y, paths)` | Validate a policy and independently reconstruct its objective. |
| `solve_perfect_information(...)` | Optimize the full-information station-product reformulation. |
| `evaluate_perfect_information(data, y)` | Evaluate a fixed design under full information. |
| `evaluate_fixed_policy(data, policy)` | Re-evaluate one complete imperfect-information policy at a selected dependence level. |
| `ordered_policy(data, policy)` | Reorder within-facility station blocks for a target dependence level without changing the physical route. |
| `regret_bounds(...)` | Bound the cost of ignoring correlations when the correlation-aware solve has a gap. |

## Model and instance generation

- The default visit limit is `R=10`; `R` counts real supporting-station visits.
- Every singleton, pair, and triple of facilities in the same grid cell defines
  a supporting station.
- Facility marginal failure probabilities are heterogeneous, defaulting to
  `[0.05, 0.20]`.
- Physical travel uses a single Euclidean metric and one travel-cost rate.
- Each customer's stopping penalty is its direct cost to the fifth-nearest
  candidate facility by default.
- Station completion requires all supporting stations of a facility to appear
  before a customer leaves that facility.
- Station ordering can be included or omitted in exact, LR, and branch-and-bound
  calls. When included, stations are ordered by increasing quasi-probability,
  with station ID as the tie breaker.

The perfect-information component is an exact station-product reformulation of
the full-information expected-cost problem in Xie, An, and Ouyang (2019), rather
than a literal transcription of their level-indexed MILP. Informed customers
travel directly to the least-cost functioning open facility or take the outside
option.

## Reference

Xie, S., An, K., and Ouyang, Y. (2019). Planning facility location under
generally correlated facility disruptions: Use of supporting stations and
quasi-probabilities. *Transportation Research Part B: Methodological*, 122,
115–139. https://doi.org/10.1016/j.trb.2019.02.001

## License

The code is released under the MIT License.
