# Table 2 benchmark instances

This folder contains the 19 distinct input instances used in Table 2 of
*Reliable Facility Location Design under Correlated Disruptions and Imperfect
Information*. The rows with and without station ordering use the same input
file. Solver choices and station ordering are algorithm settings, not new
instances. All files have R = 10.

| Customers | Facilities | Seeds |
|---|---|---|
| 50 | 20 | 101, 202, 303 |
| 100 | 20 | 101, 202, 303 |
| 200 | 40, 60, 80 | 101, 202, 303 for each size |
| 200 | 100, 120 | 101, 202 for each size |

See [index.csv](index.csv) for each filename, station count, seed, and SHA-256
checksum. Files are named `I{customers}_J{facilities}_R10_S{seed}.json` in
[table2/](table2/).

## Read the saved inputs

The JSON files contain actual numerical inputs copied from the archived
experiment snapshots. Reading them requires only Python's standard library;
no random generation or Gurobi license is needed.

Run from the repository root:

```python
import json
from pathlib import Path

path = Path('instances/table2/I50_J20_R10_S101.json')
instance = json.loads(path.read_text())
print(instance['demand']['i1'])
print(instance['station_facility_pairs'])
```

## Fields and units

| Field | Meaning |
|---|---|
| `schema_version` | File schema version, currently 1. |
| `instance_id` | Instance name. |
| `I`, `J`, `K` | Ordered real customer, facility, and supporting-station IDs. |
| `R` | Maximum number of real station–facility pair visits. |
| `demand` | Customer demand in thousands of visits per year. |
| `opening_cost` | Annual facility opening costs in thousand dollars. |
| `penalty` | Customer-specific unserved-demand penalties in dollars per visit. |
| `loc_I`, `loc_J` | Customer and facility coordinates in miles. |
| `station_facility_pairs` | `[station, facility]` pairs defining all nonzero entries of the incidence matrix. |
| `q` | Supporting-station failure quasi-probabilities; values can exceed one. |
| `eligibility` | Every listed real pair is eligible for every customer. |
| `generator_config` | Archived generation settings, seed, units, and diagnostics. |
| `source_snapshot_sha256` | SHA-256 of the original archived experiment snapshot. |

The unit travel cost between any two physical locations is 1.25 times their
Euclidean distance, in dollars per visit. Both initial customer-to-facility
and subsequent facility-to-facility costs use this rule. The cost of remaining
at the same facility is zero. These costs are determined fully by the saved
coordinates and `generator_config.travel_rate`; large repeated cost arrays
are not stored.

For the model's dummy pair, add `j0` and `k0`, with `q[k0] = 0` and incidence
`(k0, j0)`. The cost of traveling from the customer or any real facility to
`j0` is that customer's saved penalty; dummy-to-dummy cost is zero. Dummy-to-real
transitions are infeasible. The marginal failure probability of a real facility
is the product of `q[k]` over its connected stations. Supporting stations are
virtual and do not determine travel distances.

All original eligible-pair lists were verified to equal the complete real
pair list for every customer, so they are represented by the single
`eligibility` field. Archived station plotting coordinates, solver outputs,
and redundant diagnostics are not part of the numerical input schema.

## Reproduce with the existing generator

The files were checked against `build_mixed_grid_data` from repository commit
`5cb89db5870f7247a9ee2bb49b6e3d5b375e46e3` using Python 3.12 and NumPy 1.26.4.
Customer demand, opening costs, penalties, customer and facility coordinates,
station incidence, and station quasi-probabilities agree with the saved
snapshots (numerical tolerance 1e-12). Station counts agree with Table 2.

To obtain the solver-ready dictionary with the existing generator:

```python
from facility_location import build_mixed_grid_data

data = build_mixed_grid_data(
    num_customers=50,
    num_facilities=20,
    R=10,
    seed=101,
    marginal_range=(0.05, 0.20),
    penalty_m=5,
    initial_log_width=0.25,
    travel_rate=1.25,
    facility_density=0.5,
    expected_facilities_per_grid_cell=3,
    demand_range=(40, 100),
    opening_range=(180, 260),
)
```

This archive is limited to Table 2. Other study variants can be constructed
using the existing generation and dependence-level functions; their data
files are not included here.
