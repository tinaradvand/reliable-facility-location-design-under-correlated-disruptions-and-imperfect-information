"""Matched dependence levels and fixed-policy evaluation; no optimization here."""

import copy
import itertools
import math

from .instances import validate_instance
from .instances import cell_distribution
from .model import evaluate_paths


def dependence_level(base, alpha):
    """Scale shared log(q) toward independence, preserving marginals and topology.

    alpha=1 reproduces the supplied mixed instance; alpha=0 sets shared q=1.
    Every level passes full cell-distribution checks, and the station topology
    remains unchanged across dependence levels.
    """
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("Dependence level must lie in [0,1].")
    data = copy.deepcopy(base)
    members = data["station_facilities"]
    shared = [k for k in data["K"] if len(members[k]) > 1]
    q = {k: float(base["q"][k]) ** alpha for k in shared}
    targets = base["facility_failure_prob"]
    for j in data["J"]:
        private = [k for k in data["K"] if members[k] == [j]]
        if len(private) != 1:
            raise ValueError(f"Expected one private station for {j}.")
        q[private[0]] = targets[j] / math.prod(q[k] for k in shared if j in members[k])
    if alpha == 1:
        q = {k: float(base["q"][k]) for k in data["K"]}
    q[data["k0"]] = 0.0
    data["q"] = q
    cells = {}
    for k in data["K"]:
        cells.setdefault(tuple(data["station_cells"][k]), {})[k] = members[k]
    records, correlations = [], []
    for cell, stations in sorted(cells.items()):
        facilities = [j for j in data["J"] if any(j in s for s in stations.values())]
        joint, mass = cell_distribution(facilities, stations, q)
        if min(mass) < -1e-12 or not math.isclose(sum(mass), 1.0, abs_tol=1e-10):
            raise ValueError(
                f"Invalid joint distribution at alpha={alpha}, cell={cell}; "
                "do not solve or silently change this level."
            )
        for n, j in enumerate(facilities):
            if not math.isclose(joint[1 << n], targets[j], rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError("Marginal preservation failed.")
        for a, b in itertools.combinations(range(len(facilities)), 2):
            ja, jb = facilities[a], facilities[b]
            pa, pb = targets[ja], targets[jb]
            rho = (joint[(1 << a) | (1 << b)] - pa * pb) / math.sqrt(pa * (1 - pa) * pb * (1 - pb))
            correlations.append(dict(a=ja, b=jb, rho=float(rho), cell=list(cell)))
        records.append(
            dict(
                cell=list(cell),
                facilities=facilities,
                min_outcome_probability=float(min(mass)),
                outcome_probability_sum=float(sum(mass)),
                outcome_probabilities=mass.tolist(),
            )
        )
    data["mixed_validation"] = dict(
        cells=records, within_cell_correlations=correlations, cross_cell_dependence="independent"
    )
    data["generator_config"].update(
        q_method="matched_log_factor_dependence",
        dependence_level=alpha,
        q_generated_range=[min(q[k] for k in data["K"]), max(q[k] for k in data["K"])],
    )
    validate_instance(data)
    return data


def evaluate_fixed_policy(data, policy):
    """Freeze y and the entire path. Cross-check against facility-prefix failures.

    The extra calculation uses the UNION of all supporting stations of facilities
    in each physical prefix, counting shared stations once. It does not solve a
    fixed-policy optimization or use private stations alone.
    """
    value, costs = evaluate_paths(data, policy["y"], policy["paths"])
    supports = {j: {k for k in data["K"] if data["l"].get((k, j), 0)} for j in data["J"]}
    details = []
    for i in data["I"]:
        path = policy["paths"][i]
        cost = float(data["c"][i, path[0][1]])
        union, facilities, transitions = set(), [], []
        for r, ((k, j), (_, jp)) in enumerate(zip(path, path[1:]), 2):
            if j == jp:
                if abs(data["c_move"][i, j, jp, r]) > 1e-12:
                    raise ValueError("This experiment requires zero within-facility travel costs.")
                continue
            facilities.append(j)
            union.update(supports[j])
            probability = math.prod(data["q"][s] for s in union)
            if not -1e-10 <= probability <= 1 + 1e-10:
                raise ValueError("Physical prefix failure probability outside [0,1].")
            leg_cost = float(data["c_move"][i, j, jp, r])
            cost += probability * leg_cost
            transitions.append(
                dict(
                    facility=j,
                    next_facility=jp,
                    prefix_failure_probability=probability,
                    transition_cost=leg_cost,
                )
            )
        if not math.isclose(cost, costs[i], rel_tol=1e-10, abs_tol=1e-9):
            raise ValueError("Station-path and facility-prefix evaluations disagree.")
        details.append(
            dict(
                customer=i,
                facility_sequence=facilities,
                station_visits=len(path) - 1,
                per_unit_cost=cost,
                demand_weighted_cost=data["d"][i] * cost,
                transitions=transitions,
            )
        )
    opening = sum(data["f"][j] * policy["y"][j] for j in data["J"])
    return dict(
        total_cost=value, opening_cost=opening, service_cost=value - opening, customers=details
    )


def ordered_policy(data, policy):
    """Keep openings/physical routes; normalize station order for the target q.

    The independent solution may use a different internal order. Rearrangement
    is restricted to consecutive visits at the same facility, and both the
    resulting ordering constraints and cost preservation are checked.
    """
    before, _ = evaluate_paths(data, policy["y"], policy["paths"])
    paths = {}
    supports = {j: {k for k in data["K"] if data["l"].get((k, j), 0)} for j in data["J"]}
    key = lambda k: (data["q"][k], str(k))
    for i in data["I"]:
        path = []
        for j, block in itertools.groupby(policy["paths"][i][:-1], key=lambda pair: pair[1]):
            path.extend(sorted(block, key=lambda pair: key(pair[0])))
        path.append((data["k0"], data["j0"]))
        seen = set()
        for k, j in path[:-1]:
            if any(key(s) < key(k) and s not in seen for s in supports[j]):
                raise ValueError("Fixed facility route cannot satisfy target station ordering.")
            seen.add(k)
        paths[i] = path
    result = dict(policy, paths=paths)
    after, _ = evaluate_paths(data, result["y"], result["paths"])
    if not math.isclose(before, after, rel_tol=1e-10, abs_tol=1e-9):
        raise ValueError("Station reordering changed the frozen physical policy cost.")
    return result


def regret_bounds(policy_cost, aware_lower, aware_upper):
    """Percent loss relative to the true optimum, bounded using solver bounds.

    The evaluated independence policy is itself a feasible correlated incumbent.
    Reject contradictory bounds instead of hiding them with a zero gap.
    """
    upper = min(policy_cost, aware_upper)
    if aware_lower is not None and aware_lower > upper + 1e-7 * max(1.0, abs(upper)):
        raise ValueError("Reported lower bound exceeds a verified feasible cost.")
    if upper <= 0:
        raise ValueError("Percentage regret requires a positive cost.")
    low = max(0.0, 100 * (policy_cost / upper - 1))
    high = (
        None
        if aware_lower is None or aware_lower <= 0
        else max(0.0, 100 * (policy_cost / aware_lower - 1))
    )
    return dict(comparison_upper_bound=upper, regret_lower_percent=low, regret_upper_percent=high)
