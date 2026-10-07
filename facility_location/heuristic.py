"""Christofides facility order, complete-block DAG, and feasible-prefix repair.

Only the repaired path's independently recalculated cost is an upper bound.
The unrestricted DAG score can repeat shared stations and exceed R.
"""

import math
import networkx as nx
from networkx.algorithms.approximation.traveling_salesman import christofides
from .model import _check_deadline, _DeadlineExceeded, _eligible_pair, evaluate_paths


def _repair_facility_blocks(data, i, blocks, deadline=None):
    """Deduplicate complete blocks and choose the cheapest feasible prefix.

    Raw blocks may contain repeated shared stations and exceed R. Only repaired
    paths are costed here, using their actual levels and movement endpoints.
    """
    sink = (data["k0"], data["j0"])
    best, best_path = float(data["c"][i, sink[1]]), [sink]
    seen, path = set(), []
    for block in blocks:
        _check_deadline(deadline)
        remaining = [(k, j) for k, j in block if k not in seen]
        if not remaining:
            continue
        if len(path) + len(remaining) > data["R"]:
            break  # Never end partway through a facility block.
        path.extend(remaining)
        seen.update(k for k, _ in remaining)
        candidate = path + [sink]
        cost, reach = float(data["c"][i, candidate[0][1]]), 1.0
        for r, (current, following) in enumerate(zip(candidate, candidate[1:]), 2):
            reach *= data["q"][current[0]]
            cost += reach * data["c_move"][i, current[1], following[1], r]
        if cost < best - 1e-12:
            best, best_path = float(cost), list(candidate)
    return best, best_path


def _christofides_facility_order(data, i, facilities):
    """Return a customer-started facility order from a metric TSP tour."""
    facilities = list(facilities)
    if len(facilities) <= 1:
        return facilities
    depot = ("customer", i)
    graph = nx.Graph()
    nodes = [depot] + facilities
    graph.add_nodes_from(nodes)
    for a, left in enumerate(nodes):
        for right in nodes[a + 1 :]:
            if left == depot:
                weight = data["c"][i, right]
            elif right == depot:
                weight = data["c"][i, left]
            else:
                weight = min(
                    data["c_move"][i, left, right, 2],
                    data["c_move"][i, right, left, 2],
                )
            graph.add_edge(left, right, weight=float(weight))
    tour = christofides(graph, weight="weight")
    if tour and tour[0] == tour[-1]:
        tour = tour[:-1]
    start = tour.index(depot)
    forward = tour[start + 1 :] + tour[:start]
    backward = list(reversed(tour[:start])) + list(reversed(tour[start + 1 :]))

    def path_length(order):
        if not order:
            return data["c"][i, data["j0"]]
        total = data["c"][i, order[0]]
        for left, right in zip(order, order[1:]):
            total += data["c_move"][i, left, right, 2]
        return total

    key = lambda order: (path_length(order), [str(j) for j in order])
    return list(min((forward, backward), key=key))


def _facility_block_candidate(data, i, y, max_successor_stations=None, deadline=None):
    """Unrestricted-length DAG candidate; its score is NOT an upper bound.

    Internal station arcs form a mandatory chain per facility. We collapse each
    zero-travel-cost chain to its product q for the backward DP. Shared stations
    retain a copy in every block. Boundary arcs allow any later facility or the
    dummy; source arcs allow any first facility or immediate termination.

    Candidate scores use level-2 movement costs (the experiment's metric is
    level independent), so raw paths never access nonexistent levels above R.
    Repair recalculates the true cost at the actual retained levels.
    """
    _check_deadline(deadline)
    blocks, failure = {}, {}
    for j in data["J"]:
        _check_deadline(deadline)
        if not y[j]:
            continue
        stations = [k for k in data["K"] if data["l"].get((k, j), 0) == 1]
        if not stations or any(not _eligible_pair(data, i, (k, j)) for k in stations):
            continue
        stations.sort(key=lambda k: (data["q"][k], str(k)))
        blocks[j] = [(k, j) for k in stations]
        failure[j] = math.prod(data["q"][k] for k in stations)
    order = _christofides_facility_order(data, i, blocks)
    values, policy = {}, {}
    j0 = data["j0"]
    for position in range(len(order) - 1, -1, -1):
        _check_deadline(deadline)
        j = order[position]
        best, nxt = data["c_move"][i, j, j0, 2], None
        successors = order[position + 1 :]
        if max_successor_stations is not None:
            # Legacy option name: now limits successor facility blocks.
            successors = successors[:max_successor_stations]
        for jp in successors:
            candidate = data["c_move"][i, j, jp, 2] + values[jp]
            if candidate < best - 1e-12:
                best, nxt = candidate, jp
        values[j], policy[j] = failure[j] * best, nxt
    best, first = data["c"][i, j0], None
    for j in order:
        candidate = data["c"][i, j] + values[j]
        if candidate < best - 1e-12:
            best, first = candidate, j
    selected = []
    while first is not None:
        _check_deadline(deadline)
        selected.append(blocks[first])
        first = policy[first]
    return float(best), selected


def _customer_dp(data, i, y, max_successor_stations=None, deadline=None):
    """Generate a complete-block DAG path, repair it, and return its true cost."""
    _, blocks = _facility_block_candidate(data, i, y, max_successor_stations, deadline)
    return _repair_facility_blocks(data, i, blocks, deadline)


def construct_upper_bound_heuristic(data, y_opt, max_successor_stations=None, deadline=None):
    """Repaired facility-block DAG solution; unfinished customers pay penalty.

    No global caches are used. Returns (objective, customer_costs, paths).
    An expired deadline leaves the remaining paths at the feasible dummy.
    """
    if max_successor_stations is not None and (
        not isinstance(max_successor_stations, int) or max_successor_stations < 1
    ):
        raise ValueError("max_successor_stations must be a positive integer or None.")
    y = {j: int(y_opt.get(j, 0) >= 0.5) for j in data["J"]}
    sink = (data["k0"], data["j0"])
    paths = {i: [sink] for i in data["I"]}
    dp_costs = {}
    for i in data["I"]:
        try:
            dp_costs[i], paths[i] = _customer_dp(data, i, y, max_successor_stations, deadline)
        except _DeadlineExceeded:
            break
    total, costs = evaluate_paths(data, y, paths)
    for i, expected in dp_costs.items():
        if not math.isclose(costs[i], expected, rel_tol=1e-8, abs_tol=1e-8):
            raise RuntimeError(f"DP path cost mismatch for customer {i}.")
    return total, costs, paths
