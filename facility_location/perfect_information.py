"""Full perfect information, adapting Xie, An & Ouyang (2019), §2.4/C.1.

This is an exact station-product reformulation, NOT the paper's literal
level-indexed MILP. The README summarizes the derivation and mapping.
There is no search R, no physical inter-facility movement, and no sampled
station states. Quasi-probabilities above one are supported without clipping.
"""

import math
import time


def structure(data):
    for name in ("I", "J", "K"):
        if not data[name] or len(set(data[name])) != len(data[name]):
            raise ValueError(f"{name} must be nonempty and unique.")
    pairs = list(
        data.get(
            "real_valid_pairs",
            [(k, j) for k in data["K"] for j in data["J"] if data["l"].get((k, j), 0) == 1],
        )
    )
    if len(set(pairs)) != len(pairs):
        raise ValueError("Duplicate station-facility pairs.")
    supports = {j: set() for j in data["J"]}
    for k, j in pairs:
        if k not in data["K"] or j not in supports:
            raise ValueError("Unknown station or facility in pair.")
        supports[j].add(k)
    if any(not s for s in supports.values()):
        raise ValueError("Every facility must have supporting stations.")
    values = [data["q"][k] for k in data["K"]]
    values += [data["f"][j] for j in data["J"]]
    values += [data["d"][i] for i in data["I"]]
    values += [data["c"][i, j] for i in data["I"] for j in data["J"] + [data["j0"]]]
    if any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("Costs, demand and station factors must be finite and nonnegative.")
    # Access restrictions must refer to whole physical facilities. Dropping a
    # support of an accessible facility would change its disruption distribution.
    eligible = data.get(
        "eligible_pair_sets_by_customer", data.get("eligible_real_pairs_by_customer")
    )
    orders = {}
    for i in data["I"]:
        allowed = set(map(tuple, eligible[i])) if eligible is not None else set(pairs)
        if not allowed <= set(pairs):
            raise ValueError("Unknown eligible real pair.")
        facilities = []
        for j in data["J"]:
            active = {k for k in supports[j] if (k, j) in allowed}
            if active and active != supports[j]:
                raise ValueError(
                    "Partial-station eligibility is ambiguous for physical information."
                )
            if active and data["c"][i, j] < data["c"][i, data["j0"]]:
                facilities.append(j)
        orders[i] = sorted(facilities, key=lambda j: (data["c"][i, j], str(j)))
    return supports, orders


def joint_failure(data, supports, facilities):
    union = set().union(*(supports[j] for j in facilities)) if facilities else set()
    return math.prod(data["q"][k] for k in sorted(union, key=str))


def outcome_masses(data, supports, facilities):
    """Möbius inversion on PHYSICAL facility states; used only for validation."""
    mass = [
        joint_failure(data, supports, [j for b, j in enumerate(facilities) if mask & (1 << b)])
        for mask in range(1 << len(facilities))
    ]
    for b in range(len(facilities)):
        for mask in range(len(mass)):
            if not mask & (1 << b):
                mass[mask] -= mass[mask | (1 << b)]
    return mass


def validate_distribution(data, supports, max_component_size=16):
    """Certify independent physical components, not merely individual marginals.

    q=1 stations contribute nothing and do not connect components. All-q<=1
    components are valid by the ordinary independent-station construction.
    Mixed components are checked exhaustively and rejected when too large.
    """
    parent = {j: j for j in data["J"]}

    def root(j):
        while parent[j] != j:
            parent[j] = parent[parent[j]]
            j = parent[j]
        return j

    members = {k: [] for k in data["K"]}
    for j, ks in supports.items():
        for k in ks:
            members[k].append(j)
    for k, js in members.items():
        if data["q"][k] != 1 and js:
            for j in js[1:]:
                parent[root(j)] = root(js[0])
    groups = {}
    for j in data["J"]:
        groups.setdefault(root(j), []).append(j)
    checks = []
    for js in groups.values():
        ks = set().union(*(supports[j] for j in js))
        if all(data["q"][k] <= 1 for k in ks):
            checks.append(dict(facilities=js, method="ordinary_station_construction"))
            continue
        if len(js) > max_component_size:
            raise ValueError(
                f"Mixed component of {len(js)} facilities exceeds validation limit "
                f"{max_component_size}; supply a separately validated extension."
            )
        mass = outcome_masses(data, supports, js)
        if min(mass) < -1e-10 or not math.isclose(sum(mass), 1, abs_tol=1e-9):
            raise ValueError("Station factors do not define a valid joint facility distribution.")
        checks.append(
            dict(
                facilities=js,
                method="physical_outcome_inversion",
                min_mass=min(mass),
                mass_sum=sum(mass),
            )
        )
    return checks


def _opening(data, y):
    if set(y) != set(data["J"]) or any(v not in (0, 1) for v in y.values()):
        raise ValueError("y must specify a binary opening for every facility.")


def evaluate_perfect_information(data, y, validate=True):
    """Exact fixed-design expectation from all-failure station unions."""
    supports, orders = structure(data)
    _opening(data, y)
    if validate:
        validate_distribution(data, supports)
    rows = []
    travel = penalty = unserved = 0.0
    for i in data["I"]:
        prefix, previous, legs = [], 1.0, []
        per_travel = 0.0
        for j in orders[i]:
            if not y[j]:
                continue
            prefix.append(j)
            failure = joint_failure(data, supports, prefix)
            probability = previous - failure
            if probability < -1e-9 or failure < -1e-9 or failure > 1 + 1e-9:
                raise ValueError("Invalid physical assignment probability.")
            per_travel += data["c"][i, j] * probability
            legs.append(
                dict(
                    facility=j,
                    direct_cost=data["c"][i, j],
                    service_probability=probability,
                    prefix_failure_probability=failure,
                )
            )
            previous = failure
        per_penalty = data["c"][i, data["j0"]] * previous
        travel += data["d"][i] * per_travel
        penalty += data["d"][i] * per_penalty
        unserved += data["d"][i] * previous
        rows.append(
            dict(
                customer=i,
                direct_travel_per_unit=per_travel,
                penalty_per_unit=per_penalty,
                unserved_probability=previous,
                per_unit_cost=per_travel + per_penalty,
                assignments=legs,
            )
        )
    opening = sum(data["f"][j] * y[j] for j in data["J"])
    return dict(
        total_cost=opening + travel + penalty,
        opening_cost=opening,
        direct_travel_cost=travel,
        penalty_cost=penalty,
        operating_cost=travel + penalty,
        expected_unserved_demand=unserved,
        customers=rows,
    )


def solve_perfect_information(
    data, time_limit=300, threads=2, gap=1e-6, fixed_y=None, output_flag=False, log_path=None
):
    """Gurobi MILP over openings and station-product chains, without scenarios.

    Per customer, process all useful facilities in increasing direct cost.
    h activates station k only at its FIRST built supporting facility.
    t_new=t_old+(q[k]-1)*w, w=h*t_old. Thus each station is counted once.
    Full-facility boundary products are genuine physical probabilities;
    intermediate products may exceed one and receive safe local bounds.
    """
    import gurobipy as gp
    from gurobipy import GRB

    if not math.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("time_limit must be positive and finite.")
    if not isinstance(threads, int) or isinstance(threads, bool) or threads < 1:
        raise ValueError("threads must be a positive integer.")
    if not math.isfinite(gap) or gap < 0:
        raise ValueError("gap must be finite and nonnegative.")
    started = time.perf_counter()
    supports, orders = structure(data)
    checks = validate_distribution(data, supports)
    if fixed_y is not None:
        _opening(data, fixed_y)
    model = gp.Model("PI_Xie2019_station_prefix")
    try:
        model.Params.OutputFlag = int(output_flag)
        if log_path:
            model.Params.LogFile = str(log_path)
            model.Params.OutputFlag = 1
            model.Params.LogToConsole = int(output_flag)
        model.Params.Threads = threads
        model.Params.MIPGap = gap
        model.Params.IntFeasTol = 1e-9
        model.Params.FeasibilityTol = 1e-9
        model.Params.NumericFocus = 2
        # Aggregation of many near-neutral quasi-probability recurrences can
        # produce false pruning in Gurobi 12; preserve those rows explicitly.
        model.Params.Aggregate = 0
        y = model.addVars(data["J"], vtype=GRB.BINARY, name="y")
        for j in data["J"]:
            y[j].Start = 0 if fixed_y is None else fixed_y[j]
            if fixed_y is not None:
                y[j].LB = y[j].UB = fixed_y[j]
        objective = gp.quicksum(data["f"][j] * y[j] for j in data["J"])
        for n, i in enumerate(data["I"]):
            t = 1.0
            seen = {}
            order = orders[i]
            pi = data["c"][i, data["j0"]]
            # Telescoping expected min cost: c1 + sum_h (c[h+1]-c[h])*F[h].
            operating = gp.LinExpr(data["c"][i, order[0]] if order else pi)
            for pos, j in enumerate(order):
                boundary = t
                bound = 1.0
                for k in sorted(supports[j], key=lambda k: (data["q"][k], str(k))):
                    q = data["q"][k]
                    if q == 1:
                        continue  # Exact neutral factor, avoids q/(1-q) singularity.
                    label = f"{n}_{pos}_{k}"
                    if k not in seen:
                        h = y[j]
                        seen[k] = y[j]
                    else:
                        h = model.addVar(vtype=GRB.BINARY, name="h_" + label)
                        model.addConstr(h <= y[j])
                        model.addConstr(h <= 1 - seen[k])
                        model.addConstr(h >= y[j] - seen[k])
                        covered = model.addVar(ub=1, name="covered_" + label)
                        model.addConstr(covered == seen[k] + h)
                        seen[k] = covered
                    if isinstance(t, float):
                        w = t * h
                    else:
                        w = model.addVar(ub=bound, name="w_" + label)
                        model.addConstr(w <= t)
                        model.addConstr(w <= bound * h)
                        model.addConstr(w >= t - bound * (1 - h))
                    bound *= max(1.0, q)
                    if not math.isfinite(bound) or bound > 1e8:
                        raise ValueError(
                            "Station-product bound too large for reliable MILP numerics."
                        )
                    after = model.addVar(ub=bound, name="t_" + label)
                    model.addConstr(after == t + (q - 1) * w)
                    t = after
                # Completed physical event: all currently built prefix facilities fail.
                if not isinstance(t, float):
                    model.addConstr(t <= 1)
                    model.addConstr(t <= boundary)
                next_cost = data["c"][i, order[pos + 1]] if pos + 1 < len(order) else pi
                operating += (next_cost - data["c"][i, j]) * t
            objective += data["d"][i] * operating
        model.setObjective(objective, GRB.MINIMIZE)
        model.update()
        build_seconds = time.perf_counter() - started
        model.Params.TimeLimit = max(0.001, time_limit - build_seconds)
        model.optimize()
        status = {
            GRB.OPTIMAL: "optimal",
            GRB.TIME_LIMIT: "time_limit",
            GRB.INFEASIBLE: "infeasible",
            GRB.INTERRUPTED: "interrupted",
            GRB.NUMERIC: "numeric",
        }.get(model.Status, f"gurobi_{model.Status}")
        result = dict(
            model="PI_Xie2019_station_prefix",
            status=status,
            information="full_physical_facility_status",
            source_R=data.get("R"),
            pi_R=None,
            search_cap_applied=False,
            mip_gap_target=gap,
            runtime_seconds=time.perf_counter() - started,
            build_seconds=build_seconds,
            solver_seconds=model.Runtime,
            variables=model.NumVars,
            binary_variables=model.NumBinVars,
            constraints=model.NumConstrs,
            distribution_checks=checks,
            solution_count=model.SolCount,
            lower_bound=None,
            upper_bound=None,
            gap_percent=None,
            gurobi_version=list(gp.gurobi.version()),
        )
        if model.Status not in (GRB.INFEASIBLE, GRB.INF_OR_UNBD) and math.isfinite(model.ObjBound):
            result["lower_bound"] = model.ObjBound
        if model.SolCount:
            opened = {j: int(y[j].X > 0.5) for j in data["J"]}
            evaluation = evaluate_perfect_information(data, opened, validate=False)
            residual = abs(evaluation["total_cost"] - model.ObjVal)
            if not math.isclose(evaluation["total_cost"], model.ObjVal, rel_tol=1e-8, abs_tol=1e-6):
                raise ArithmeticError(f"MILP and physical reevaluation differ by {residual}.")
            result.update(
                y=opened,
                evaluation=evaluation,
                upper_bound=evaluation["total_cost"],
                solver_objective=model.ObjVal,
                objective_check_absolute_error=residual,
                gap_percent=100 * model.MIPGap,
                optimal_to_tolerance=model.Status == GRB.OPTIMAL,
            )
        return result
    finally:
        model.dispose()
