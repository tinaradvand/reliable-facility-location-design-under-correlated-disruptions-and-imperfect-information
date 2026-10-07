"""Lagrangian branch-and-bound for compact Formulation II."""

from __future__ import annotations

import heapq
import math
import time

from .model import _dummy_solution, _validate_data, evaluate_paths
from .lagrangian import _run_lr


def _gap(ub, lb):
    if ub is None or lb is None or not math.isfinite(ub) or not math.isfinite(lb):
        return None
    if lb > ub + 1e-7 * max(1.0, abs(lb), abs(ub)):
        raise RuntimeError("B&B lower bound exceeds its verified feasible upper bound.")
    return max(0.0, ub - lb) / max(1.0, abs(ub))


def _branch_facility(data, fixed_y, branch_scores=None):
    free = [j for j in data["J"] if j not in fixed_y]
    if not free:
        return None
    scores = {} if branch_scores is None else branch_scores
    largest = max((float(scores.get(j, 0.0)) for j in free), default=0.0)
    if largest > 1e-9:
        return min(
            free,
            key=lambda j: (
                -float(scores.get(j, 0.0)),
                data["f"][j] + sum(data["d"][i] * data["c"][i, j] for i in data["I"]),
                str(j),
            ),
        )
    return min(
        free,
        key=lambda j: (
            data["f"][j] + sum(data["d"][i] * data["c"][i, j] for i in data["I"]),
            str(j),
        ),
    )


def run_lagrangian_bb(
    data,
    *,
    time_limit=3600.0,
    threads=1,
    gap_tolerance=1e-6,
    station_ordering=False,
):
    """Run Lagrangian branch-and-bound under one wall-clock budget.

    The root starts with zero multipliers and no external incumbent. Children
    inherit the best multipliers computed at their parent. Nodes are selected
    by best lower bound, and both y_j=1 and y_j=0 children are created.
    """
    root_lr_iterations, node_lr_iterations, max_node_lr_iterations = 75, 10, 30
    beta_initial, deflection_weight = 0.5, 0.7
    node_extension_min_relative, progress_interval_seconds = 1e-3, 60.0
    if time_limit <= 0 or threads < 1:
        raise ValueError("time_limit and threads must be positive.")
    _branch_facility(data, {})
    start = time.perf_counter()
    deadline = start + float(time_limit)
    _validate_data(data)
    incumbent = _dummy_solution(data)
    incumbent["source"] = "all-dummy incumbent"
    # Heap tuple: lower bound, negative depth, id, node.
    next_id = 1
    root = {
        "id": 0,
        "parent": None,
        "depth": 0,
        "fixed_y": {},
        "lower_bound": 0.0,
        "multipliers": None,
        "pair_cut_multipliers": None,
    }
    frontier = [(0.0, 0, 0, root)]
    processed = created = 0
    pruned = 0
    total_lr_iterations = 0
    lr_chunks = 0
    extended_nodes = 0
    history = []
    last_progress = start
    termination = "tree_exhausted"

    while frontier:
        now = time.perf_counter()
        if now >= deadline:
            termination = "time_limit"
            break
        inherited, _, _, node = heapq.heappop(frontier)
        if inherited >= incumbent["value"] - 1e-6:
            pruned += 1
            continue
        fixed_leaf = len(node["fixed_y"]) == len(data["J"])
        # At a fully fixed leaf, one integer-customer iteration with zero
        # multipliers evaluates that leaf exactly. Elsewhere the root receives
        # the longer root solve and children refine their inherited multipliers.
        first_chunk = (
            1 if fixed_leaf else root_lr_iterations if node["depth"] == 0 else node_lr_iterations
        )
        node_iteration_cap = (
            first_chunk if fixed_leaf or node["depth"] == 0 else max_node_lr_iterations
        )
        node_iterations_used = 0
        node_lb = float(inherited)
        result = best_bound_result = None
        next_multipliers = None if fixed_leaf else node["multipliers"]
        next_pair_cut_multipliers = None if fixed_leaf else node["pair_cut_multipliers"]
        node_was_extended = False
        while node_iterations_used < node_iteration_cap:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                termination = "time_limit"
                break
            chunk = min(
                first_chunk if node_iterations_used == 0 else node_lr_iterations,
                node_iteration_cap - node_iterations_used,
            )
            previous_node_lb = node_lb
            result = _run_lr(
                data,
                time_limit=remaining,
                threads=threads,
                gap_tolerance=gap_tolerance,
                max_iterations=chunk,
                relax_integrality=not fixed_leaf,
                beta_initial=beta_initial,
                fixed_y=node["fixed_y"],
                initial_multipliers=next_multipliers,
                station_pair_cuts=True,
                initial_pair_cut_multipliers=next_pair_cut_multipliers,
                deflected_updates=True,
                deflection_weight=deflection_weight,
                station_ordering=station_ordering,
                return_multipliers=True,
            )
            completed_iterations = int(result.get("iterations") or 0)
            node_iterations_used += completed_iterations
            total_lr_iterations += completed_iterations
            lr_chunks += 1
            candidate_lb = float(result["lower_bound"] or inherited)
            if best_bound_result is None or candidate_lb > node_lb:
                best_bound_result = result
            node_lb = max(node_lb, candidate_lb)
            if result.get("upper_bound") is not None and result["upper_bound"] < incumbent["value"]:
                verified, _ = evaluate_paths(data, result["y"], result["paths"])
                if not math.isclose(verified, result["upper_bound"], rel_tol=1e-8, abs_tol=1e-8):
                    raise RuntimeError("B&B candidate cost does not match its repaired paths.")
                incumbent = {
                    "value": verified,
                    "y": result.get("y"),
                    "paths": result.get("paths"),
                    "source": f"node {node['id']} LR heuristic",
                }
            if fixed_leaf or node["depth"] == 0:
                break
            if completed_iterations < chunk or result.get("status") != "maximum_iterations":
                break
            gain = node_lb - previous_node_lb
            required_gain = node_extension_min_relative * max(1.0, abs(previous_node_lb))
            if node_lb >= incumbent["value"] - 1e-6 or gain < required_gain:
                break
            node_was_extended = True
            next_multipliers = result.get("best_multipliers")
            next_pair_cut_multipliers = result.get("best_pair_cut_multipliers")
        if node_was_extended:
            extended_nodes += 1
        if result is None:
            termination = "time_limit"
            heapq.heappush(frontier, (inherited, -node["depth"], node["id"], node))
            break
        if best_bound_result is None:
            best_bound_result = result
        processed += 1

        if node_lb >= incumbent["value"] - 1e-6:
            pruned += 1
        elif fixed_leaf:
            all_optimal = bool(
                result["history"] and result["history"][-1]["all_subproblems_optimal"]
            )
            if not all_optimal:
                heapq.heappush(
                    frontier,
                    (
                        node_lb,
                        -node["depth"],
                        node["id"],
                        {
                            **node,
                            "lower_bound": node_lb,
                            "multipliers": None,
                            "pair_cut_multipliers": None,
                        },
                    ),
                )
                termination = "unresolved_fixed_y_leaf"
                break
            # With all y fixed and zero multipliers, the integer customer
            # subproblems plus the fixed opening cost are the exact leaf value.
            if node_lb < incumbent["value"]:
                verified, _ = evaluate_paths(data, node["fixed_y"], result["paths"])
                if not math.isclose(verified, node_lb, rel_tol=1e-7, abs_tol=1e-6):
                    raise RuntimeError("Exact fixed-y leaf cost disagrees with its lower bound.")
                incumbent = {
                    "value": verified,
                    "y": dict(node["fixed_y"]),
                    "paths": result.get("paths"),
                    "source": f"exact fixed-y leaf {node['id']}",
                }
        else:
            branch_j = _branch_facility(
                data, node["fixed_y"], best_bound_result.get("best_branch_scores")
            )
            if branch_j is None:  # Defensive: fixed_leaf handles this case.
                raise RuntimeError("No free branching facility at a nonleaf node.")
            child_multipliers = best_bound_result.get("best_multipliers")
            child_pair_cut_multipliers = best_bound_result.get("best_pair_cut_multipliers")
            for value in (1, 0):
                fixed = dict(node["fixed_y"])
                fixed[branch_j] = value
                child = {
                    "id": next_id,
                    "parent": node["id"],
                    "depth": node["depth"] + 1,
                    "fixed_y": fixed,
                    "lower_bound": node_lb,
                    "multipliers": child_multipliers,
                    "pair_cut_multipliers": child_pair_cut_multipliers,
                }
                heapq.heappush(frontier, (node_lb, -child["depth"], next_id, child))
                next_id += 1
                created += 1

        # A global incumbent prunes every dominated open node.
        kept = [entry for entry in frontier if entry[0] < incumbent["value"] - 1e-6]
        pruned += len(frontier) - len(kept)
        frontier = kept
        heapq.heapify(frontier)
        global_lb = min((entry[0] for entry in frontier), default=incumbent["value"])
        current_gap = _gap(incumbent["value"], global_lb)
        elapsed = time.perf_counter() - start
        history.append(
            {
                "processed_nodes": processed,
                "open_nodes": len(frontier),
                "last_depth": node["depth"],
                "lower_bound": global_lb,
                "upper_bound": incumbent["value"],
                "last_node_lr_iterations": node_iterations_used,
                "gap_percent": None if current_gap is None else 100 * current_gap,
                "elapsed_time": elapsed,
            }
        )
        if (
            progress_interval_seconds is not None
            and time.perf_counter() - last_progress >= progress_interval_seconds
        ):
            print(
                f"  progress BB-II: {elapsed:.0f}s, nodes={processed}, "
                f"open={len(frontier)}, depth={node['depth']}, "
                f"UB={incumbent['value']:.6g}, LB={global_lb:.6g}, "
                f"gap={100 * current_gap:.3g}%",
                flush=True,
            )
            last_progress = time.perf_counter()
        if current_gap is not None and current_gap <= gap_tolerance:
            termination = "relative_gap"
            break

    elapsed = time.perf_counter() - start
    global_lb = min((entry[0] for entry in frontier), default=incumbent["value"])
    final_gap = _gap(incumbent["value"], global_lb)
    method = "BB-II-PairCuts-Deflected-Adaptive"
    return {
        "method": method,
        "status": termination,
        "upper_bound": incumbent["value"],
        "lower_bound": global_lb,
        "relative_gap": final_gap,
        "gap_percent": None if final_gap is None else 100 * final_gap,
        "runtime_seconds": elapsed,
        "processed_nodes": processed,
        "created_nodes": created + 1,
        "pruned_nodes": pruned,
        "open_nodes": len(frontier),
        "incumbent_source": incumbent["source"],
        "total_lr_iterations": total_lr_iterations,
        "lr_chunks": lr_chunks,
        "extended_nodes": extended_nodes,
        "y": incumbent["y"],
        "paths": incumbent["paths"],
        "station_completion": True,
        "station_ordering": bool(station_ordering),
        "station_ordering_rule": ("increasing_q_then_station_id" if station_ordering else None),
        "allows_quasi_probabilities_above_one": True,
        "history": history,
        "root_multipliers": "zero",
        "child_multiplier_policy": "inherit_parent",
        "node_selection": "best_bound",
        "branching_rule": "most_violated",
        "root_lr_iterations": root_lr_iterations,
        "node_lr_iterations": node_lr_iterations,
        "max_node_lr_iterations": max_node_lr_iterations,
        "adaptive_node_effort": True,
        "node_extension_min_relative": node_extension_min_relative,
        "station_pair_cuts": True,
        "deflected_updates": True,
        "deflection_weight": deflection_weight,
        "threads": threads,
        "budget_seconds": time_limit,
    }
