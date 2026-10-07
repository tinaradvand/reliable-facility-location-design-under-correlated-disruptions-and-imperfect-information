"""Compact Formulation II, station completion, and independent path validation."""

import math
import time

try:
    import gurobipy as gp
    from gurobipy import GRB
except ImportError:
    gp = GRB = None


class _DeadlineExceeded(Exception):
    pass


class IncompleteStationSequence(ValueError):
    """A path leaves a facility before accounting for all its supports."""


def _require_gurobi():
    if gp is None:
        raise ImportError(
            "Solving requires gurobipy and a working Gurobi license. "
            "Instance generation and validation do not require Gurobi."
        )


def _check_deadline(deadline):
    if deadline is not None and time.perf_counter() >= deadline:
        raise _DeadlineExceeded


def _remaining(deadline, cap=None):
    _check_deadline(deadline)
    value = None if deadline is None else deadline - time.perf_counter()
    if cap is not None:
        value = float(cap) if value is None else min(value, float(cap))
    return value


def _validate_options(time_limit, threads, gap_tolerance):
    if time_limit is not None and (not math.isfinite(time_limit) or time_limit <= 0):
        raise ValueError("time_limit must be positive and finite, or None.")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("threads must be a positive integer.")
    if not math.isfinite(gap_tolerance) or gap_tolerance < 0:
        raise ValueError("gap_tolerance must be finite and nonnegative.")


def _validate_data(data, deadline=None):
    """Check assumptions needed for the zero-cost fallback lower bound.

    Supporting-station quasi-probabilities may exceed one. The caller must
    supply a station representation of a valid joint facility distribution;
    these numerical checks do not certify that distribution.

    A lazy movement mapping may provide validate_nonnegative(), which must
    establish this property without enumerating all customer/level copies.
    Ordinary mappings are checked directly.
    """
    if not data["I"] or not data["J"] or not data["K"]:
        raise ValueError("Customer, facility, and station sets must be nonempty.")
    if int(data["R"]) != data["R"] or data["R"] < 1:
        raise ValueError("R must be a positive integer.")
    if set(data["J_bar"]) != set(data["J"]) | {data["j0"]}:
        raise ValueError("J_bar must contain the real facilities and dummy only.")
    if set(data["K_bar"]) != set(data["K"]) | {data["k0"]}:
        raise ValueError("K_bar must contain the real stations and dummy only.")
    for name in ("d", "f", "c"):
        for value in data[name].values():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} values must be finite and nonnegative.")
        _check_deadline(deadline)
    if any(not math.isfinite(q) or q < 0 for q in data["q"].values()):
        raise ValueError("Station quasi-probabilities must be finite and nonnegative.")
    if data["q"][data["k0"]] != 0:
        raise ValueError("The absorbing dummy station must have q[k0] = 0.")
    movement = data["c_move"]
    if hasattr(movement, "validate_nonnegative"):
        if movement.validate_nonnegative() is False:
            raise ValueError("Movement costs must be finite and nonnegative.")
    else:
        for index, value in enumerate(movement.values()):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Movement costs must be finite and nonnegative.")
            if index % 2048 == 0:
                _check_deadline(deadline)
    _check_deadline(deadline)


def _product_largest(values, count):
    if count == 0:
        return 1.0
    return math.prod(sorted(values, reverse=True)[:count]) if count <= len(values) else 0.0


def _structure(data):
    J, K, R = list(data["J"]), list(data["K"]), int(data["R"])
    Jb, Kb = list(data["J_bar"]), list(data["K_bar"])
    j0, k0, q = data["j0"], data["k0"], data["q"]
    if "real_valid_pairs" in data:
        pairs = list(data["real_valid_pairs"])
    else:
        pairs = [(k, j) for k in K for j in J if data["l"].get((k, j), 0) == 1]
    pairs.append((k0, j0))
    by_j, by_k = {j: [] for j in Jb}, {k: [] for k in Kb}
    for k, j in pairs:
        by_j[j].append(k)
        by_k[k].append(j)
    if any(not by_j[j] for j in J):
        raise ValueError("Every facility must have at least one supporting station.")
    top = sorted(K, key=lambda k: q[k], reverse=True)[: R + 1]
    U = {
        (k, r): _product_largest([q[kk] for kk in top if kk != k], r - 1)
        for k in Kb
        for r in range(1, R + 2)
    }
    M = {
        (j, r): (0.0 if j == j0 else max(q[k] * U[k, r - 1] for k in by_j[j]))
        for j in Jb
        for r in range(2, R + 2)
    }
    if any(not math.isfinite(value) for bounds in (U, M) for value in bounds.values()):
        raise ValueError("Station-product bounds overflow; check the quasi-probabilities.")
    return pairs, by_j, by_k, U, M


def _eligible_pair(data, customer, pair):
    """The dummy is always available; real pairs may be radius-restricted."""
    if pair == (data["k0"], data["j0"]):
        return True
    eligible = data.get(
        "eligible_pair_sets_by_customer", data.get("eligible_real_pairs_by_customer")
    )
    return eligible is None or pair in eligible[customer]


def _build_compact(
    data,
    customers,
    with_opening,
    relax_integrality,
    threads,
    output_flag,
    deadline=None,
    station_pair_cuts=False,
    environment=None,
    relax_opening=False,
    station_ordering=True,
):
    """One shared implementation of all compact Formulation II constraints."""
    _require_gurobi()
    _check_deadline(deadline)
    model = gp.Model("Formulation_II" if with_opening else "LR_II_customer", env=environment)
    try:
        model.Params.OutputFlag = int(bool(output_flag))
        model.Params.Threads = threads
        model.Params.Seed = 0
        model.Params.FeasibilityTol = 1e-8
        model.Params.OptimalityTol = 1e-8
        # An OPTIMAL customer result must actually minimize the subproblem.
        model.Params.MIPGap = 0.0
        model.Params.MIPGapAbs = 0.0
        I, J, K = list(customers), list(data["J"]), list(data["K"])
        Jb, R, j0, k0 = list(data["J_bar"]), int(data["R"]), data["j0"], data["k0"]
        pairs, by_j, by_k, U, M = _structure(data)
        # The same total order is used by the facility-block heuristic.
        station_order = (
            {j: sorted(by_j[j], key=lambda k: (data["q"][k], str(k))) for j in J}
            if station_ordering
            else {}
        )
        ordering_count = 0
        levels, transitions = range(1, R + 2), range(2, R + 2)
        a_keys = [(i, k, j, r) for i in I for k, j in pairs for r in levels]
        t_keys = [(i, j, jp, r) for i in I for j in Jb for jp in Jb for r in transitions]
        _check_deadline(deadline)
        y = (
            model.addVars(
                J,
                lb=0,
                ub=1,
                vtype=GRB.CONTINUOUS if relax_opening else GRB.BINARY,
                name="y",
            )
            if with_opening
            else {}
        )
        a = model.addVars(
            a_keys, lb=0, ub=1, vtype=GRB.CONTINUOUS if relax_integrality else GRB.BINARY, name="a"
        )
        for i, k, j, r in a_keys:
            if not _eligible_pair(data, i, (k, j)):
                a[i, k, j, r].UB = 0.0
        _check_deadline(deadline)
        u = model.addVars(t_keys, lb=0, ub=1, name="u")
        _check_deadline(deadline)
        rho = model.addVars(a_keys, lb=0, name="rho")
        _check_deadline(deadline)
        v = model.addVars(t_keys, lb=0, name="v")
        _check_deadline(deadline)
        objective = gp.quicksum(data["f"][j] * y[j] for j in y)
        objective += gp.quicksum(
            data["d"][i] * data["c"][i, j] * a[i, k, j, 1] for i in I for k, j in pairs
        )
        for i in I:
            _check_deadline(deadline)
            objective += gp.quicksum(
                data["d"][i] * data["c_move"][i, j, jp, r] * v[i, j, jp, r]
                for j in Jb
                for jp in Jb
                for r in transitions
            )
        model.setObjective(objective, GRB.MINIMIZE)
        for i in I:
            _check_deadline(deadline)
            for r in levels:
                model.addConstr(
                    gp.quicksum(a[i, k, j, r] for k, j in pairs) == 1, name=f"OnePair[{i},{r}]"
                )
            model.addConstr(a[i, k0, j0, R + 1] == 1, name=f"EndDummy[{i}]")
            for r in range(1, R + 1):
                model.addConstr(a[i, k0, j0, r] <= a[i, k0, j0, r + 1])
            if with_opening:
                for j in J:
                    for r in range(1, R + 1):
                        model.addConstr(
                            gp.quicksum(a[i, k, j, r] for k in by_j[j]) <= y[j],
                            name=f"OpenFacility[{i},{j},{r}]",
                        )
                if station_pair_cuts:
                    for k, j in pairs:
                        if j != j0:
                            model.addConstr(
                                gp.quicksum(a[i, k, j, r] for r in range(1, R + 1)) <= y[j],
                                name=f"PairOpen[{i},{k},{j}]",
                            )
            for k in K:
                model.addConstr(
                    gp.quicksum(a[i, k, j, r] for j in by_k[k] for r in range(1, R + 1)) <= 1
                )
            for j, ordered in station_order.items():
                _check_deadline(deadline)
                for position, k in enumerate(ordered):
                    # Every predecessor is needed: a shared predecessor may
                    # have appeared elsewhere without its own predecessors at j.
                    for predecessor in ordered[:position]:
                        for r in range(1, R + 1):
                            prior = gp.quicksum(
                                a[i, predecessor, h, t]
                                for h in by_k[predecessor]
                                for t in range(1, r)
                            )
                            model.addConstr(
                                a[i, k, j, r] <= prior,
                                name=f"StationOrder[{i},{j},{predecessor},{k},{r}]",
                            )
                            ordering_count += 1
            for k, j in pairs:
                model.addConstr(rho[i, k, j, 1] == a[i, k, j, 1])
            for r in transitions:
                _check_deadline(deadline)
                for j in Jb:
                    model.addConstr(
                        gp.quicksum(u[i, j, jp, r] for jp in Jb)
                        == gp.quicksum(a[i, k, j, r - 1] for k in by_j[j])
                    )
                    model.addConstr(
                        gp.quicksum(v[i, j, jp, r] for jp in Jb)
                        == gp.quicksum(data["q"][k] * rho[i, k, j, r - 1] for k in by_j[j])
                    )
                for jp in Jb:
                    model.addConstr(
                        gp.quicksum(u[i, j, jp, r] for j in Jb)
                        == gp.quicksum(a[i, kp, jp, r] for kp in by_j[jp])
                    )
                    model.addConstr(
                        gp.quicksum(rho[i, kp, jp, r] for kp in by_j[jp])
                        == gp.quicksum(v[i, j, jp, r] for j in Jb)
                    )
                for j in J:
                    # By outgoing assignment conservation, this equals
                    # sum_{jp != j} u[i,j,jp,r], including departure to dummy.
                    departure = gp.quicksum(a[i, k, j, r - 1] for k in by_j[j]) - u[i, j, j, r]
                    for k in by_j[j]:
                        prior = gp.quicksum(a[i, k, h, t] for h in by_k[k] for t in range(1, r))
                        model.addConstr(
                            departure <= prior, name=f"StationCompletion[{i},{k},{j},{r}]"
                        )
                for j in Jb:
                    for jp in Jb:
                        model.addConstr(v[i, j, jp, r] <= M[j, r] * u[i, j, jp, r])
            for r in levels:
                _check_deadline(deadline)
                for k, j in pairs:
                    model.addConstr(rho[i, k, j, r] <= U[k, r] * a[i, k, j, r])
        model.update()
        _check_deadline(deadline)
        variables = dict(y=y, a=a, u=u, rho=rho, v=v)
        info = dict(
            num_variables=model.NumVars,
            num_constraints=model.NumConstrs,
            num_binary_variables=model.NumBinVars,
            num_valid_pairs=len(pairs),
            station_pair_cuts=bool(station_pair_cuts),
            opening_variables_relaxed=bool(relax_opening),
            num_station_pair_cuts=(len(I) * (len(pairs) - 1) if station_pair_cuts else 0),
            station_ordering=bool(station_ordering),
            station_ordering_rule=("increasing_q_then_station_id" if station_ordering else None),
            num_station_ordering_constraints=ordering_count,
            station_completion=True,
            num_station_completion_constraints=len(I) * (len(pairs) - 1) * R,
            num_a_variables=len(a),
            num_u_variables=len(u),
            num_rho_variables=len(rho),
            num_v_variables=len(v),
        )
        return model, variables, info
    except BaseException:
        model.dispose()
        raise


def _finite_bound(model):
    try:
        value = float(model.ObjBound)
        return value if math.isfinite(value) and abs(value) < GRB.INFINITY else None
    except (AttributeError, gp.GurobiError):
        return None


def _status_name(model):
    names = {
        GRB.OPTIMAL: "optimal",
        GRB.TIME_LIMIT: "time_limit",
        GRB.INFEASIBLE: "infeasible",
        GRB.INF_OR_UNBD: "inf_or_unbd",
        GRB.UNBOUNDED: "unbounded",
        GRB.INTERRUPTED: "interrupted",
        GRB.NUMERIC: "numeric",
        GRB.SUBOPTIMAL: "suboptimal",
    }
    return names.get(model.Status, f"status_{model.Status}")


def evaluate_paths(data, y, paths):
    """Independently validate integral paths and reconstruct their true objective."""
    sink = (data["k0"], data["j0"])
    if set(y) != set(data["J"]) or any(value not in (0, 1) for value in y.values()):
        raise ValueError("y must supply one binary value for each real facility.")
    total = sum(float(data["f"][j]) * y[j] for j in data["J"])
    supports = {j: {k for k in data["K"] if data["l"].get((k, j), 0) == 1} for j in data["J"]}
    customer_costs = {}
    for i in data["I"]:
        path = paths[i]
        if not path or tuple(path[-1]) != sink or len(path) - 1 > data["R"]:
            raise ValueError(f"Invalid termination or visit count for customer {i}.")
        seen = set()
        for position, (k, j) in enumerate(path[:-1]):
            if (
                k not in data["K"]
                or k in seen
                or data["l"].get((k, j), 0) != 1
                or y.get(j) != 1
                or not _eligible_pair(data, i, (k, j))
            ):
                raise ValueError(f"Invalid pair or repeated station for customer {i}.")
            seen.add(k)
            if path[position + 1][1] != j and not supports[j].issubset(seen):
                raise IncompleteStationSequence(
                    f"Customer {i} leaves facility {j} before all supporting "
                    "stations have appeared in the sequence."
                )
        cost, probability = float(data["c"][i, path[0][1]]), 1.0
        for r, (current, following) in enumerate(zip(path, path[1:]), start=2):
            k, j = current
            probability *= data["q"][k]
            cost += probability * data["c_move"][i, j, following[1], r]
        customer_costs[i] = float(cost)
        total += data["d"][i] * cost
    return float(total), customer_costs


def _dummy_solution(data):
    y = {j: 0 for j in data["J"]}
    paths = {i: [(data["k0"], data["j0"])] for i in data["I"]}
    value, costs = evaluate_paths(data, y, paths)
    return dict(value=value, y=y, paths=paths, customer_costs=costs, source="immediate_penalty")


def _gap(lb, ub):
    if lb is None or ub is None:
        return None
    if lb > ub + 1e-7 * max(1.0, abs(lb), abs(ub)):
        raise RuntimeError(f"Lower bound {lb} exceeds feasible upper bound {ub}.")
    # Same definition for both methods, including zero incumbent objectives.
    return max(0.0, ub - lb) / max(1.0, abs(ub))


def _paths_from_a(data, a, customer, template_customer=None):
    template_customer = customer if template_customer is None else template_customer
    sink = (data["k0"], data["j0"])
    path = []
    for r in range(1, data["R"] + 2):
        chosen = [
            (k, j)
            for (ii, k, j, rr), var in a.items()
            if ii == template_customer and rr == r and var.X >= 0.5
        ]
        if len(chosen) != 1:
            raise RuntimeError("Integral customer solution has no unique pair at a level.")
        path.append(chosen[0])
        if path[-1] == sink:
            return path
    raise RuntimeError("Integral customer solution never reaches the dummy.")


def _all_paths_from_a(data, a):
    chosen = {i: {} for i in data["I"]}
    for (i, k, j, r), var in a.items():
        if var.X >= 0.5:
            if r in chosen[i]:
                raise RuntimeError("Incumbent contains multiple selected pairs at one level.")
            chosen[i][r] = (k, j)
    sink, result = (data["k0"], data["j0"]), {}
    for i in data["I"]:
        path = []
        for r in range(1, data["R"] + 2):
            path.append(chosen[i][r])
            if path[-1] == sink:
                break
        result[i] = path
    return result


def run_exact(
    data,
    time_limit=3600.0,
    threads=1,
    gap_tolerance=1e-6,
    output_flag=False,
    station_ordering=True,
    initial_solution=None,
):
    """Solve Formulation II, validating the incumbent independently of Gurobi.

    time_limit includes construction. A supplied feasible policy is retained even
    if the solver finds nothing better. Ordering is optional and enabled by default
    for the exact model; LR defaults to no ordering, as in the latest comparisons.
    """
    _require_gurobi()
    _validate_options(time_limit, threads, gap_tolerance)
    started = time.perf_counter()
    deadline = None if time_limit is None else started + time_limit
    _validate_data(data)
    best = _dummy_solution(data)
    if initial_solution is not None:
        value, costs = evaluate_paths(data, initial_solution["y"], initial_solution["paths"])
        if station_ordering:
            _, supports, _, _, _ = _structure(data)
            key = lambda k: (data["q"][k], str(k))
            for path in initial_solution["paths"].values():
                seen = set()
                for k, j in path[:-1]:
                    if any(key(s) < key(k) and s not in seen for s in supports[j]):
                        raise ValueError("Initial solution violates station ordering.")
                    seen.add(k)
        if value < best["value"]:
            best = dict(
                value=value,
                y=dict(initial_solution["y"]),
                paths=initial_solution["paths"],
                customer_costs=costs,
                source="provided_feasible_policy",
            )
    initial_cost = best["value"]
    model, lb, status, stats = None, 0.0, "time_limit", {}
    try:
        model, variables, stats = _build_compact(
            data,
            data["I"],
            True,
            False,
            threads,
            output_flag,
            deadline,
            station_pair_cuts=False,
            station_ordering=station_ordering,
        )
        for j, var in variables["y"].items():
            var.Start = best["y"][j]
        sink = (data["k0"], data["j0"])
        for (i, k, j, r), var in variables["a"].items():
            path = best["paths"][i]
            var.Start = float((k, j) == (tuple(path[r - 1]) if r <= len(path) else sink))
        model.Params.MIPGap = gap_tolerance
        remaining = _remaining(deadline)
        if remaining is not None:
            model.Params.TimeLimit = remaining
        model.optimize()
        status = _status_name(model)
        if model.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD, GRB.UNBOUNDED):
            raise RuntimeError(f"Unexpected {status}: immediate termination is feasible.")
        bound = _finite_bound(model)
        if bound is not None:
            lb = max(lb, bound)
        if model.SolCount:
            y = {j: int(var.X >= 0.5) for j, var in variables["y"].items()}
            paths = _all_paths_from_a(data, variables["a"])
            value, costs = evaluate_paths(data, y, paths)
            if not math.isclose(value, model.ObjVal, rel_tol=1e-6, abs_tol=1e-6):
                raise RuntimeError(
                    "Gurobi objective and independently evaluated path cost disagree."
                )
            if value < best["value"]:
                best = dict(
                    value=value, y=y, paths=paths, customer_costs=costs, source="gurobi_incumbent"
                )
    except _DeadlineExceeded:
        status = "time_limit"
    finally:
        if model is not None:
            model.dispose()
    gap = _gap(lb, best["value"])
    return dict(
        method="Exact-II",
        status=status,
        lower_bound=lb,
        upper_bound=best["value"],
        relative_gap=gap,
        gap_percent=100 * gap,
        runtime_seconds=time.perf_counter() - started,
        y=best["y"],
        paths=best["paths"],
        customer_costs=best["customer_costs"],
        incumbent_source=best["source"],
        initial_policy_cost=initial_cost,
        threads=threads,
        budget_seconds=time_limit,
        **stats,
    )
