"""Reproducible mixed-correlation grid instances with metric travel costs."""

from collections.abc import Mapping
import itertools
import math
import random
import numpy as np


class FirstLegCosts(Mapping):
    """Read-only (customer, facility) costs with customer-specific penalties."""

    def __init__(self, customers, facilities, physical, penalties, dummy="j0"):
        self.customers = tuple(customers)
        self.facilities = tuple(facilities)
        self.customer_index = {i: p for p, i in enumerate(self.customers)}
        self.facility_index = {j: p for p, j in enumerate(self.facilities)}
        self.physical = physical
        self.penalties = penalties
        self.dummy = dummy

    def __getitem__(self, key):
        if not isinstance(key, tuple) or len(key) != 2:
            raise KeyError(key)
        i, j = key
        try:
            row = self.customer_index[i]
            if j == self.dummy:
                return float(self.penalties[i])
            return float(self.physical[row, self.facility_index[j]])
        except (KeyError, TypeError):
            raise KeyError(key) from None

    def __iter__(self):
        for i in self.customers:
            for j in (*self.facilities, self.dummy):
                yield i, j

    def __len__(self):
        return len(self.customers) * (len(self.facilities) + 1)

    def validate_nonnegative(self):
        if not np.all(np.isfinite(self.physical)) or np.any(self.physical < 0):
            raise ValueError("Physical first-leg costs must be finite and nonnegative.")
        if any(not math.isfinite(v) or v < 0 for v in self.penalties.values()):
            raise ValueError("Penalties must be finite and nonnegative.")
        return True


class MovementCosts(Mapping):
    """Virtual four-index costs backed by a single shared physical matrix.

    The dummy-to-real lookup remains finite for legacy model compatibility,
    although that transition is infeasible. Only dummy-to-dummy is zero.
    """

    def __init__(self, customers, facilities, physical, penalties, R, dummy="j0"):
        self.customers = tuple(customers)
        self.customer_set = frozenset(customers)
        self.facilities = tuple(facilities)
        self.facility_index = {j: p for p, j in enumerate(self.facilities)}
        self.physical = physical
        self.penalties = penalties
        self.R = int(R)
        self.dummy = dummy

    def __getitem__(self, key):
        if not isinstance(key, tuple) or len(key) != 4:
            raise KeyError(key)
        i, j, jp, r = key
        try:
            if i not in self.customer_set or not isinstance(r, (int, np.integer)):
                raise KeyError(key)
            if not 2 <= r <= self.R + 1:
                raise KeyError(key)
            if j != self.dummy and j not in self.facility_index:
                raise KeyError(key)
            if jp != self.dummy and jp not in self.facility_index:
                raise KeyError(key)
            if j == jp == self.dummy:
                return 0.0
            if j == self.dummy or jp == self.dummy:
                return float(self.penalties[i])
            return float(self.physical[self.facility_index[j], self.facility_index[jp]])
        except (KeyError, TypeError):
            raise KeyError(key) from None

    def __iter__(self):
        for i in self.customers:
            for j in (*self.facilities, self.dummy):
                for jp in (*self.facilities, self.dummy):
                    for r in range(2, self.R + 2):
                        yield i, j, jp, r

    def __len__(self):
        return len(self.customers) * (len(self.facilities) + 1) ** 2 * self.R

    def validate_nonnegative(self):
        """Validate stored values without enumerating virtual four-index costs."""
        if not np.all(np.isfinite(self.physical)) or np.any(self.physical < 0):
            raise ValueError("Physical movement costs must be finite and nonnegative.")
        if any(not math.isfinite(v) or v < 0 for v in self.penalties.values()):
            raise ValueError("Penalties must be finite and nonnegative.")
        return True


def cell_distribution(facilities, stations, q):
    """Joint all-failure products and exact outcome masses via Möbius inversion."""
    index = {j: n for n, j in enumerate(facilities)}
    masks = np.arange(1 << len(facilities), dtype=np.int64)
    logs = np.zeros(len(masks))
    for k, members in stations.items():
        mask = sum(1 << index[j] for j in members)
        logs[(masks & mask) != 0] += math.log(q[k])
    joint = np.exp(logs)
    mass = joint.copy()
    for bit in range(len(facilities)):
        lower = masks[(masks & (1 << bit)) == 0]
        mass[lower] -= mass[lower | (1 << bit)]
    return joint, mass


def build_mixed_grid_data(
    num_customers,
    num_facilities,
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
):
    """Generate the current mixed-grid design, preserving the original RNG streams.

    Stations cover all singleton/pair/triple subsets within a spatial grid cell.
    Full cell outcome probabilities certify each mixed distribution. Small grids
    without both correlation signs are rejected; try another seed or larger J.
    All facilities remain accessible. Each customer's penalty is the direct cost
    to its penalty_m-th nearest facility. R counts real stations, not facilities.
    """
    for name, value in [
        ("num_customers", num_customers),
        ("num_facilities", num_facilities),
        ("R", R),
        ("expected_facilities_per_grid_cell", expected_facilities_per_grid_cell),
    ]:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if (
        isinstance(penalty_m, bool)
        or not isinstance(penalty_m, int)
        or not 1 <= penalty_m <= num_facilities
    ):
        raise ValueError("penalty_m must be between 1 and num_facilities.")
    lo, hi = marginal_range
    if not 0 < lo <= hi < 1:
        raise ValueError("Marginal failure probabilities must lie strictly inside (0,1).")
    for name, value in [
        ("travel_rate", travel_rate),
        ("facility_density", facility_density),
        ("initial_log_width", initial_log_width),
    ]:
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite.")
    for bounds in (demand_range, opening_range):
        if (
            len(bounds) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in bounds)
            or not 0 < bounds[0] <= bounds[1]
        ):
            raise ValueError(
                "Demand and opening ranges require positive ordered integer endpoints."
            )
    geometry = random.Random(f"formulation-II-v2:{int(seed)}:geometry")
    economic = random.Random(f"formulation-II-v2:{int(seed)}:economic")
    side = math.sqrt(num_facilities / facility_density)
    I = [f"i{x+1}" for x in range(num_customers)]
    J = [f"j{x+1}" for x in range(num_facilities)]
    locJ = {j: (side * geometry.random(), side * geometry.random()) for j in J}
    locI = {i: (side * geometry.random(), side * geometry.random()) for i in I}
    demand = {i: float(economic.randint(*demand_range)) for i in I}
    opening = {j: float(economic.randint(*opening_range)) for j in J}
    grid_size = max(2, math.ceil(math.sqrt(num_facilities / expected_facilities_per_grid_cell)))
    cell_size = side / grid_size
    grouped = {}
    for j, (x, y) in locJ.items():
        cell = (min(grid_size - 1, int(x / cell_size)), min(grid_size - 1, int(y / cell_size)))
        grouped.setdefault(cell, []).append(j)
    members, station_cells = {}, {}
    index = {j: n + 1 for n, j in enumerate(J)}
    for cell, facilities in sorted(grouped.items()):
        for length in range(1, min(len(facilities), 3) + 1):
            for subset in itertools.combinations(facilities, length):
                k = "k_" + "_".join(str(index[j]) for j in subset)
                members[k] = list(subset)
                station_cells[k] = cell
    K = list(members)
    pairs = [(k, j) for k in K for j in members[k]]
    arrI, arrJ = np.array(list(locI.values())), np.array(list(locJ.values()))
    first = travel_rate * np.linalg.norm(arrI[:, None, :] - arrJ[None, :, :], axis=2)
    move = travel_rate * np.linalg.norm(arrJ[:, None, :] - arrJ[None, :, :], axis=2)
    first.setflags(write=False)
    move.setflags(write=False)
    penalties = {
        i: float(np.partition(first[n], penalty_m - 1)[penalty_m - 1]) for n, i in enumerate(I)
    }
    data = dict(
        I=I,
        J=J,
        K=K,
        J_bar=J + ["j0"],
        K_bar=K + ["k0"],
        j0="j0",
        k0="k0",
        R=R,
        d=demand,
        f=opening,
        real_valid_pairs=pairs,
        l={p: 1 for p in pairs + [("k0", "j0")]},
        station_facilities=members,
        station_cells=station_cells,
        loc_I=locI,
        loc_J=locJ,
        penalties=penalties,
        physical_first_costs=first,
        physical_move_costs=move,
        c=FirstLegCosts(I, J, first, penalties),
        c_move=MovementCosts(I, J, move, penalties, R),
        generator_config=dict(
            generator_version="mixed-grid-v1",
            seed=seed,
            R=R,
            travel_rate=travel_rate,
            facility_density=facility_density,
            expected_facilities_per_grid_cell=expected_facilities_per_grid_cell,
            marginal_range=list(marginal_range),
            penalty_m=penalty_m,
            initial_log_width=initial_log_width,
            demand_range=list(demand_range),
            opening_range=list(opening_range),
        ),
    )
    rng = random.Random(f"mixed-grid-v1:{seed}:{num_facilities}")
    targets = {j: rng.uniform(lo, hi) for j in data["J"]}
    cells = {}
    for k in data["K"]:
        cells.setdefault(data["station_cells"][k], {})[k] = data["station_facilities"][k]
    q, records, correlations = {}, [], []
    for cell, stations in sorted(cells.items()):
        facilities = [j for j in data["J"] if any(j in members for members in stations.values())]
        n = len(facilities)
        if n > 16:
            raise ValueError(
                "Cell exceeds 16 facilities; reduce grid occupancy for exhaustive validity checks."
            )
        shared = [k for k, members in stations.items() if len(members) > 1]
        if not shared:
            local = {k: targets[members[0]] for k, members in stations.items()}
            joint, mass = cell_distribution(facilities, stations, local)
            rows, width, attempt = [], 0.0, 0
        else:
            accepted = False
            for attempt in range(1, 101):
                direction = {k: rng.uniform(-1, 1) for k in shared}
                for reduction in range(24):
                    width = initial_log_width * 0.5**reduction
                    local = {k: math.exp(width * direction[k]) for k in shared}
                    for k, members in stations.items():
                        if len(members) == 1:
                            j = members[0]
                            local[k] = targets[j] / math.prod(
                                local[s] for s in shared if j in stations[s]
                            )
                    joint, mass = cell_distribution(facilities, stations, local)
                    if min(mass) < 0 or not np.isclose(sum(mass), 1.0, atol=1e-12, rtol=0):
                        continue
                    rows = []
                    for a, b in itertools.combinations(range(n), 2):
                        ja, jb = facilities[a], facilities[b]
                        pa, pb = targets[ja], targets[jb]
                        rho = (joint[(1 << a) | (1 << b)] - pa * pb) / math.sqrt(
                            pa * (1 - pa) * pb * (1 - pb)
                        )
                        rows.append(dict(a=ja, b=jb, rho=float(rho), cell=list(cell)))
                    if n >= 3 and not (
                        min(r["rho"] for r in rows) < -1e-8 and max(r["rho"] for r in rows) > 1e-8
                    ):
                        break  # Scaling preserves signs; try another direction.
                    accepted = True
                    break
                if accepted:
                    break
            if not accepted:
                raise ValueError(f"Could not construct a valid mixed cell {cell}.")
        q.update(local)
        correlations.extend(rows)
        for a, j in enumerate(facilities):
            assert math.isclose(joint[1 << a], targets[j], rel_tol=1e-10, abs_tol=1e-12)
        records.append(
            dict(
                cell=list(cell),
                facilities=facilities,
                station_count=len(stations),
                outcome_count=len(mass),
                min_outcome_probability=float(min(mass)),
                outcome_probability_sum=float(sum(mass)),
                accepted_log_width=width,
                attempts=attempt,
                positive_pairs=sum(r["rho"] > 1e-8 for r in rows),
                negative_pairs=sum(r["rho"] < -1e-8 for r in rows),
                outcome_probabilities=mass.tolist(),
            )
        )
    if not (
        any(r["rho"] > 1e-8 for r in correlations) and any(r["rho"] < -1e-8 for r in correlations)
    ):
        raise ValueError(
            "This grid has no valid mix of both correlation signs; choose another seed/grouping."
        )
    q[data["k0"]] = 0.0
    data["q"] = q
    data["facility_failure_prob"] = targets
    data["marginals"] = dict(targets)
    data["mixed_validation"] = dict(
        cells=records, within_cell_correlations=correlations, cross_cell_dependence="independent"
    )
    validate_instance(data)
    return data


def validate_instance(data):
    """Check metric geometry and certify the joint physical failure distribution."""
    from .model import _validate_data
    from .perfect_information import structure, validate_distribution

    _validate_data(data)
    rate = data["generator_config"]["travel_rate"]
    customers = np.array([data["loc_I"][i] for i in data["I"]])
    facilities = np.array([data["loc_J"][j] for j in data["J"]])
    np.testing.assert_allclose(
        data["physical_first_costs"],
        rate * np.linalg.norm(customers[:, None] - facilities[None, :], axis=2),
    )
    np.testing.assert_allclose(
        data["physical_move_costs"],
        rate * np.linalg.norm(facilities[:, None] - facilities[None, :], axis=2),
    )
    for j in data["J"]:
        actual = math.prod(data["q"][k] for k in data["K"] if data["l"].get((k, j), 0))
        if not math.isclose(actual, data["facility_failure_prob"][j], rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError("Facility marginal does not match its supporting-station product.")
    return validate_distribution(data, structure(data)[0])
