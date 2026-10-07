"""Pair-cut Lagrangian relaxation with deflected projected subgradients.

LP customer subproblems are used by the standalone method. B&B leaves use
binary assignments internally.
One private reusable Gurobi model per worker limits memory. A lower bound never
uses an unfinished subproblem incumbent. Updates require all solves optimal.
"""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import math
import time
from .model import (
    gp,
    GRB,
    _DeadlineExceeded,
    IncompleteStationSequence,
    _require_gurobi,
    _validate_options,
    _validate_data,
    _check_deadline,
    _remaining,
    _structure,
    _eligible_pair,
    _build_compact,
    _finite_bound,
    _status_name,
    _paths_from_a,
    _dummy_solution,
    evaluate_paths,
    _gap,
)
from .heuristic import construct_upper_bound_heuristic


def _facility_subproblem(
    data, multipliers, fixed_y=None, pair_cut_multipliers=None, pair_cut_keys_by_j=None
):
    fixed_y = {} if fixed_y is None else fixed_y
    pair_cut_multipliers = {} if pair_cut_multipliers is None else pair_cut_multipliers
    pair_cut_keys_by_j = {} if pair_cut_keys_by_j is None else pair_cut_keys_by_j
    y, value = ({}, 0.0)
    for j in data["J"]:
        coefficient = data["f"][j] - sum(
            (multipliers[i, j, r] for i in data["I"] for r in range(1, data["R"] + 1))
        )
        coefficient -= sum(
            (pair_cut_multipliers.get(key, 0.0) for key in pair_cut_keys_by_j.get(j, ()))
        )
        y[j] = int(fixed_y[j]) if j in fixed_y else int(coefficient < 0)
        value += coefficient * y[j]
    return (float(value), y)


def _customer_objective(
    model, variables, data, i, multipliers, deadline, fixed_y=None, pair_cut_multipliers=None
):
    _check_deadline(deadline)
    fixed_y = {} if fixed_y is None else fixed_y
    pair_cut_multipliers = {} if pair_cut_multipliers is None else pair_cut_multipliers
    a, v, R = (variables["a"], variables["v"], data["R"])
    a_bounds = [
        1.0 if _eligible_pair(data, i, (k, j)) and (not (j in fixed_y and fixed_y[j] == 0)) else 0.0
        for _, k, j, r in a
    ]
    model.setAttr("UB", list(a.values()), a_bounds)
    a_values = [
        (data["d"][i] * data["c"][i, j] if r == 1 else 0.0)
        + (multipliers[i, j, r] if j != data["j0"] and r <= R else 0.0)
        + (pair_cut_multipliers.get((i, k, j), 0.0) if j != data["j0"] and r <= R else 0.0)
        for _, k, j, r in a
    ]
    model.setAttr("Obj", list(a.values()), a_values)
    v_values = [data["d"][i] * data["c_move"][i, j, jp, r] for _, j, jp, r in v]
    model.setAttr("Obj", list(v.values()), v_values)
    model.update()
    _check_deadline(deadline)


def _run_lr(
    data,
    time_limit=3600.0,
    threads=1,
    gap_tolerance=1e-06,
    max_iterations=100000,
    subproblem_time_limit=None,
    relax_integrality=True,
    beta_initial=0.5,
    stagnation_window=6,
    beta_contraction=1.1,
    beta_min=0.001,
    max_successor_stations=None,
    output_flag=False,
    subgradient_tolerance=1e-08,
    lb_improvement_rtol=1e-10,
    fixed_y=None,
    initial_multipliers=None,
    return_multipliers=False,
    station_pair_cuts=True,
    initial_pair_cut_multipliers=None,
    deflected_updates=True,
    deflection_weight=0.7,
    station_ordering=False,
):
    """Run pair-cut LR with deflection and the established beta stagnation rule.

    Customer subproblems are split across ``threads`` independent workers. Each
    worker owns one reusable one-thread Gurobi model, so ``threads`` is the total
    LR core budget rather than the thread count inside every subproblem. LP
    subproblems retain a basis where Gurobi permits. The default solves LP
    customer relaxations; binary mode explicitly minimizes integer customer
    subproblems. Station completion and uniqueness are retained; fixed station
    ordering is omitted by default to reduce customer solve time. No multiplier update uses a nonoptimal or incomplete set of
    customer solves. Interrupted subproblem *bounds*, never incumbents,
    contribute to a valid lower bound; unsolved customers have nonnegative
    objective and contribute zero. The previous best bound remains.

    The DP gives feasible upper bounds on a score-restricted set of paths.
    A small per-run cache holds 8 completed opening-pattern evaluations; customer
    DAGs and full primal arrays are not cached. Histories contain scalar metrics.
    """
    _require_gurobi()
    _validate_options(time_limit, threads, gap_tolerance)
    if not isinstance(max_iterations, int) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer.")
    if subproblem_time_limit is not None and (
        not math.isfinite(subproblem_time_limit) or subproblem_time_limit <= 0
    ):
        raise ValueError("subproblem_time_limit must be positive and finite, or None.")
    if not 0 < beta_initial < 2 or not 0 < beta_min < beta_initial or beta_contraction <= 1:
        raise ValueError("Require 0 < beta_min < beta_initial < 2 and beta_contraction > 1.")
    if not isinstance(stagnation_window, int) or stagnation_window < 1:
        raise ValueError("stagnation_window must be a positive integer.")
    if max_successor_stations is not None and (
        not isinstance(max_successor_stations, int) or max_successor_stations < 1
    ):
        raise ValueError("max_successor_stations must be a positive integer or None.")
    if not isinstance(deflected_updates, bool):
        raise ValueError("deflected_updates must be Boolean.")
    if not math.isfinite(deflection_weight) or not 0.5 < deflection_weight <= 1.0:
        raise ValueError("deflection_weight must lie in (0.5, 1].")
    fixed_y = {} if fixed_y is None else dict(fixed_y)
    if not set(fixed_y) <= set(data["J"]) or any((v not in (0, 1) for v in fixed_y.values())):
        raise ValueError("fixed_y must contain only model facilities with binary values.")
    start = time.perf_counter()
    deadline = None if time_limit is None else start + time_limit
    model, variables, stats = (None, None, {})
    worker_models, worker_variables, worker_environments = ([], [], [])
    executor = None
    best = _dummy_solution(data)
    if fixed_y:
        node_y = {j: int(fixed_y.get(j, 0)) for j in data["J"]}
        node_paths = {i: [(data["k0"], data["j0"])] for i in data["I"]}
        node_value, node_costs = evaluate_paths(data, node_y, node_paths)
        best = dict(
            value=node_value,
            y=node_y,
            paths=node_paths,
            customer_costs=node_costs,
            source="fixed-y immediate-penalty solution",
        )
    lb_best = None
    multipliers, best_multipliers, best_branch_scores = ({}, {}, {})
    pair_cut_multipliers, best_pair_cut_multipliers = ({}, {})
    previous_direction = {}
    previous_pair_cut_direction = {}
    direction_initialized, deflection_restarts = (False, 0)
    history, cache = ([], OrderedDict())
    beta, stagnant, reductions = (float(beta_initial), 0, 0)
    status, build_seconds = ("maximum_iterations", None)
    best_lb_iteration, best_ub_iteration = (None, 0)
    time_to_best_lb, time_to_best_ub = (None, 0.0)
    try:
        _validate_data(data, deadline)
        lb_best = 0.0
        keys = [(i, j, r) for i in data["I"] for j in data["J"] for r in range(1, data["R"] + 1)]
        if initial_multipliers is None:
            multipliers = dict.fromkeys(keys, 0.0)
        else:
            if set(initial_multipliers) != set(keys):
                raise ValueError("initial_multipliers has incorrect keys.")
            multipliers = {key: float(initial_multipliers[key]) for key in keys}
            if any((not math.isfinite(v) or v < 0 for v in multipliers.values())):
                raise ValueError("initial_multipliers must be finite and nonnegative.")
        best_multipliers = dict(multipliers)
        _, by_j, _, _, _ = _structure(data)
        pair_cut_keys_by_j = {j: [(i, k, j) for i in data["I"] for k in by_j[j]] for j in data["J"]}
        pair_cut_keys = (
            [key for j in data["J"] for key in pair_cut_keys_by_j[j]] if station_pair_cuts else []
        )
        if station_pair_cuts:
            if initial_pair_cut_multipliers is None:
                pair_cut_multipliers = dict.fromkeys(pair_cut_keys, 0.0)
            else:
                if set(initial_pair_cut_multipliers) != set(pair_cut_keys):
                    raise ValueError("initial_pair_cut_multipliers has incorrect keys.")
                pair_cut_multipliers = {
                    key: float(initial_pair_cut_multipliers[key]) for key in pair_cut_keys
                }
                if any((not math.isfinite(v) or v < 0 for v in pair_cut_multipliers.values())):
                    raise ValueError("initial_pair_cut_multipliers must be finite and nonnegative.")
        elif initial_pair_cut_multipliers is not None:
            raise ValueError("initial_pair_cut_multipliers requires station_pair_cuts=True.")
        best_pair_cut_multipliers = dict(pair_cut_multipliers)
        template_i = data["I"][0]
        worker_count = min(int(threads), len(data["I"]))
        for _worker in range(worker_count):
            environment = None
            if worker_count > 1:
                environment = gp.Env(empty=True)
                environment.setParam("OutputFlag", 0)
                environment.start()
                worker_environments.append(environment)
            worker_model, worker_vars, worker_stats = _build_compact(
                data,
                [template_i],
                False,
                relax_integrality,
                1,
                output_flag,
                deadline,
                environment=environment,
                station_ordering=station_ordering,
            )
            worker_models.append(worker_model)
            worker_variables.append(worker_vars)
            if not stats:
                stats = worker_stats
        model, variables = (worker_models[0], worker_variables[0])
        stats["parallel_customer_workers"] = worker_count
        stats["threads_per_customer_model"] = 1
        executor = ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="lr_customer")
        build_seconds = time.perf_counter() - start
        customer_count = len(data["I"])
        customer_order = {i: position for position, i in enumerate(data["I"])}
        customer_batches = [list(data["I"])[worker::worker_count] for worker in range(worker_count)]

        def solve_customer_batch(worker, customers):
            """Solve one disjoint customer batch on one private Gurobi model."""
            local_model = worker_models[worker]
            local_variables = worker_variables[worker]
            records = []
            deadline_hit = False
            for i in customers:
                try:
                    _customer_objective(
                        local_model,
                        local_variables,
                        data,
                        i,
                        multipliers,
                        deadline,
                        fixed_y,
                        pair_cut_multipliers,
                    )
                    remaining = _remaining(deadline, subproblem_time_limit)
                    local_model.Params.TimeLimit = GRB.INFINITY if remaining is None else remaining
                    local_model.optimize()
                except _DeadlineExceeded:
                    deadline_hit = True
                    break
                if local_model.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD, GRB.UNBOUNDED):
                    raise RuntimeError(f"Customer {i} subproblem is {_status_name(local_model)}.")
                optimal = local_model.Status == GRB.OPTIMAL
                bound = float(local_model.ObjVal) if optimal else _finite_bound(local_model)
                record = dict(i=i, optimal=optimal, bound=bound)
                if optimal:
                    usage = {(j, r): 0.0 for j in data["J"] for r in range(1, data["R"] + 1)}
                    pair_usage = (
                        {(k, j): 0.0 for j in data["J"] for k in by_j[j]}
                        if station_pair_cuts
                        else {}
                    )
                    is_integral = True
                    for (_, k, j, r), var in local_variables["a"].items():
                        value = var.X
                        is_integral &= min(abs(value), abs(value - 1)) <= 1e-06
                        if j != data["j0"] and r <= data["R"]:
                            usage[j, r] += value
                            if station_pair_cuts:
                                pair_usage[k, j] += value
                    record["usage"] = usage
                    record["pair_usage"] = pair_usage
                    if is_integral:
                        record["path"] = _paths_from_a(data, local_variables["a"], i, template_i)
                records.append(record)
                if not optimal:
                    break
            return (records, deadline_hit)

        for iteration in range(1, max_iterations + 1):
            _check_deadline(deadline)
            iteration_start, beta_used = (time.perf_counter(), beta)
            ly, y = _facility_subproblem(
                data, multipliers, fixed_y, pair_cut_multipliers, pair_cut_keys_by_j
            )
            lb_current, gradient, pair_cut_gradient = (ly, {}, {})
            completed, all_optimal, integral_paths = (0, True, {})
            futures = [
                executor.submit(solve_customer_batch, worker, customers)
                for worker, customers in enumerate(customer_batches)
                if customers
            ]
            records, deadline_hit = ([], False)
            for future in futures:
                batch_records, batch_deadline_hit = future.result()
                records.extend(batch_records)
                deadline_hit |= batch_deadline_hit
            records.sort(key=lambda record: customer_order[record["i"]])
            completed = len(records)
            all_optimal = (
                not deadline_hit
                and completed == customer_count
                and all((record["optimal"] for record in records))
            )
            for record in records:
                i = record["i"]
                if record["bound"] is not None:
                    lb_current += max(0.0, record["bound"])
                if not record["optimal"]:
                    continue
                usage = record["usage"]
                for (j, r), value in usage.items():
                    gradient[i, j, r] = value - y[j]
                if station_pair_cuts:
                    for (k, j), value in record["pair_usage"].items():
                        pair_cut_gradient[i, k, j] = value - y[j]
                if "path" in record:
                    integral_paths[i] = record["path"]
            previous_lb = lb_best
            if lb_current > lb_best:
                lb_best, best_lb_iteration = (lb_current, iteration)
                best_multipliers = dict(multipliers)
                best_pair_cut_multipliers = dict(pair_cut_multipliers)
                if all_optimal:
                    best_branch_scores = {
                        j: sum(
                            (
                                max(0.0, gradient[i, j, r])
                                for i in data["I"]
                                for r in range(1, data["R"] + 1)
                            )
                        )
                        for j in data["J"]
                    }
                time_to_best_lb = time.perf_counter() - start
            meaningful = lb_best > previous_lb + lb_improvement_rtol * max(1.0, abs(previous_lb))
            stagnant = 0 if meaningful else stagnant + 1
            ub_candidate = best["value"]

            def consider(candidate_y, source):
                nonlocal best, ub_candidate, best_ub_iteration, time_to_best_ub
                key = tuple((candidate_y[j] for j in data["J"]))
                if key in cache:
                    record = cache[key]
                    cache.move_to_end(key)
                else:
                    try:
                        value, costs, paths = construct_upper_bound_heuristic(
                            data, candidate_y, max_successor_stations, deadline
                        )
                    except IncompleteStationSequence:
                        return
                    record = dict(
                        value=value,
                        y=dict(candidate_y),
                        paths=paths,
                        customer_costs=costs,
                        source=source,
                    )
                    if deadline is None or time.perf_counter() < deadline:
                        cache[key] = record
                        if len(cache) > 8:
                            cache.popitem(last=False)
                ub_candidate = min(ub_candidate, record["value"])
                if record["value"] < best["value"]:
                    best, best_ub_iteration = (record, iteration)
                    time_to_best_ub = time.perf_counter() - start

            consider(y, "facility_block_DP_repaired")
            if not any(y.values()) and (deadline is None or time.perf_counter() < deadline):
                allowed = [jj for jj in data["J"] if fixed_y.get(jj) != 0]
                if allowed:
                    j = min(
                        allowed,
                        key=lambda jj: data["f"][jj]
                        + sum((data["d"][i] * data["c"][i, jj] for i in data["I"])),
                    )
                    one = dict(y)
                    one[j] = 1
                    consider(one, "facility_block_DP_repaired_one_facility")
            if len(integral_paths) == len(data["I"]):
                used = {j for path in integral_paths.values() for _, j in path[:-1]}
                union_y = {j: int(j in used or fixed_y.get(j) == 1) for j in data["J"]}
                value, costs = evaluate_paths(data, union_y, integral_paths)
                ub_candidate = min(ub_candidate, value)
                if value < best["value"]:
                    best = dict(
                        value=value,
                        y=union_y,
                        paths=integral_paths,
                        customer_costs=costs,
                        source="integral_customer_path_union",
                    )
                    best_ub_iteration, time_to_best_ub = (iteration, time.perf_counter() - start)
            gap = _gap(lb_best, best["value"])
            norm_sq = (
                sum((value * value for value in gradient.values()))
                + sum((value * value for value in pair_cut_gradient.values()))
                if all_optimal
                else None
            )
            direction = dict(gradient)
            pair_cut_direction = dict(pair_cut_gradient)
            direction_norm_sq = norm_sq
            direction_alignment = None
            deflection_used = False
            deflection_restarted = False
            if (
                deflected_updates
                and all_optimal
                and (norm_sq is not None)
                and (norm_sq > subgradient_tolerance**2)
            ):
                previous_norm_sq = sum(
                    (value * value for value in previous_direction.values())
                ) + sum((value * value for value in previous_pair_cut_direction.values()))
                if direction_initialized and previous_norm_sq > subgradient_tolerance**2:
                    scale = math.sqrt(norm_sq / previous_norm_sq)
                    old_weight = 1.0 - deflection_weight
                    direction = {
                        key: deflection_weight * gradient[key]
                        + old_weight * scale * previous_direction[key]
                        for key in keys
                    }
                    pair_cut_direction = {
                        key: deflection_weight * pair_cut_gradient[key]
                        + old_weight * scale * previous_pair_cut_direction[key]
                        for key in pair_cut_keys
                    }
                    deflection_used = True
                direction_norm_sq = sum((value * value for value in direction.values())) + sum(
                    (value * value for value in pair_cut_direction.values())
                )
                direction_dot_subgradient = sum(
                    (gradient[key] * direction[key] for key in keys)
                ) + sum((pair_cut_gradient[key] * pair_cut_direction[key] for key in pair_cut_keys))
                if (
                    direction_norm_sq <= subgradient_tolerance**2
                    or direction_dot_subgradient <= 0.0
                ):
                    direction = dict(gradient)
                    pair_cut_direction = dict(pair_cut_gradient)
                    direction_norm_sq = norm_sq
                    direction_dot_subgradient = norm_sq
                    deflection_restarted = True
                    deflection_restarts += 1
                direction_alignment = direction_dot_subgradient / math.sqrt(
                    norm_sq * direction_norm_sq
                )
            step, stop = (0.0, None)
            if deadline is not None and time.perf_counter() >= deadline:
                stop = "time_limit"
            elif not all_optimal:
                stop = "customer_subproblem_not_optimal"
            elif gap <= gap_tolerance:
                stop = "relative_gap"
            elif norm_sq <= subgradient_tolerance**2:
                stop = "small_subgradient"
            else:
                step_target = best["value"]
                step = beta_used * max(0.0, step_target - lb_current) / direction_norm_sq
                for key in keys:
                    multipliers[key] = max(0.0, multipliers[key] + step * direction[key])
                for key in pair_cut_keys:
                    pair_cut_multipliers[key] = max(
                        0.0, pair_cut_multipliers[key] + step * pair_cut_direction[key]
                    )
                if deflected_updates:
                    previous_direction = dict(direction)
                    previous_pair_cut_direction = dict(pair_cut_direction)
                    direction_initialized = True
                if stagnant >= stagnation_window:
                    beta /= beta_contraction
                    reductions, stagnant = (reductions + 1, 0)
                    if beta <= beta_min:
                        stop = "beta_min"
            history.append(
                dict(
                    iteration=iteration,
                    elapsed_time=time.perf_counter() - start,
                    iteration_time=time.perf_counter() - iteration_start,
                    lower_bound=lb_current,
                    best_lower_bound=lb_best,
                    upper_bound_candidate=ub_candidate,
                    best_upper_bound=best["value"],
                    relative_gap=gap,
                    gap_percent=100 * gap,
                    beta_used=beta_used,
                    beta_after=beta,
                    step_size=step,
                    subgradient_norm=None if norm_sq is None else math.sqrt(norm_sq),
                    direction_norm=(
                        None if direction_norm_sq is None else math.sqrt(direction_norm_sq)
                    ),
                    direction_alignment=direction_alignment,
                    deflection_used=deflection_used,
                    deflection_restarted=deflection_restarted,
                    customers_solved=completed,
                    all_subproblems_optimal=all_optimal,
                    termination_triggered=stop,
                )
            )
            if output_flag:
                print(
                    f"LR-II iteration {iteration}: LB={lb_best:.6g}, UB={best['value']:.6g}, gap={100 * gap:.3g}%"
                )
            if stop:
                status = stop
                break
    except _DeadlineExceeded:
        status = "time_limit"
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        for worker_model in worker_models:
            worker_model.dispose()
        for environment in worker_environments:
            environment.dispose()
    elapsed = time.perf_counter() - start
    gap = _gap(lb_best, best["value"])
    method = "LR-II-LP" if relax_integrality else "LR-II-MIP"
    if station_pair_cuts:
        method += "-PairCuts"
    if station_ordering:
        method += "-FixedOrder"
    if deflected_updates:
        method += "-Deflected"
    result = dict(
        method=method,
        lower_bound=lb_best,
        upper_bound=best["value"],
        relative_gap=gap,
        gap_percent=None if gap is None else 100 * gap,
        runtime_seconds=elapsed,
        status=status,
        y=best["y"],
        paths=best["paths"],
        customer_costs=best["customer_costs"],
        incumbent_source=best["source"],
        history=history,
        iterations=len(history),
        beta_final=beta,
        beta_reductions=reductions,
        threads=threads,
        deflected_updates=deflected_updates,
        deflection_weight=deflection_weight,
        deflection_restarts=deflection_restarts,
        relax_integrality=relax_integrality,
        build_seconds=build_seconds,
        best_lb_iteration=best_lb_iteration,
        best_ub_iteration=best_ub_iteration,
        time_to_best_lb=time_to_best_lb,
        time_to_best_ub=time_to_best_ub,
        budget_seconds=time_limit,
        budget_overrun_seconds=0.0 if time_limit is None else max(0.0, elapsed - time_limit),
        customer_model_stats=stats,
    )
    result["station_pair_cuts"] = bool(station_pair_cuts)
    if return_multipliers:
        result["best_multipliers"] = best_multipliers
        result["final_multipliers"] = multipliers
        result["best_branch_scores"] = best_branch_scores
        result["best_pair_cut_multipliers"] = best_pair_cut_multipliers
        result["final_pair_cut_multipliers"] = pair_cut_multipliers
    return result


def run_lr(
    data,
    time_limit=3600.0,
    threads=1,
    gap_tolerance=1e-6,
    max_iterations=100000,
    beta_initial=0.5,
    station_ordering=False,
    output_flag=False,
):
    """Run the LP-customer, pair-cut, deflected LR method."""
    return _run_lr(
        data,
        time_limit=time_limit,
        threads=threads,
        gap_tolerance=gap_tolerance,
        max_iterations=max_iterations,
        beta_initial=beta_initial,
        station_pair_cuts=True,
        deflected_updates=True,
        deflection_weight=0.7,
        station_ordering=station_ordering,
        output_flag=output_flag,
    )
