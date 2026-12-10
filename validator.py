"""Independent CVRP solution validator.

Recomputes all EUC_2D integer edge distances directly from raw coordinates using
floor(sqrt((x_i - x_j)^2 + (y_i - y_j)^2) + 0.5) and verifies every constraint
against the input VRPInstance.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from vrp_io import VRPInstance


def euc_2d_distance(x1: float, y1: float, x2: float, y2: float) -> int:
    """Exact TSPLIB EUC_2D integer edge distance."""
    dx = x1 - x2
    dy = y1 - y2
    return int(math.floor(math.sqrt(dx * dx + dy * dy) + 0.5))


@dataclass(frozen=True)
class RouteMetrics:
    """Validated per-route metrics using original node IDs."""

    vehicle_id: int
    node_sequence: tuple[int, ...]  # includes depot at start and end
    customer_count: int
    load: int
    capacity: int
    utilization_pct: float
    distance: int


@dataclass(frozen=True)
class ValidationReport:
    """Independent validation result for a CVRP solution."""

    is_feasible: bool
    errors: tuple[str, ...]
    total_distance: int
    num_vehicles: int
    visited_customers: int
    expected_customers: int
    route_metrics: tuple[RouteMetrics, ...]


def validate_solution(
    instance: VRPInstance,
    routes_node_ids: Sequence[Sequence[int]],
    capacity_override: int | None = None,
) -> ValidationReport:
    """Validate a set of routes (given in original node IDs) against instance data.

    Each nonempty route must start and end at `instance.depot_id`, contain valid
    customer node IDs, respect capacity, and collectively visit every customer
    exactly once.
    """
    cap = instance.capacity if capacity_override is None else int(capacity_override)
    depot_id = instance.depot_id
    expected_customers = {instance.node_ids[i] for i in instance.customer_indices}
    seen_counts: dict[int, int] = {}
    errors: list[str] = []
    route_metrics: list[RouteMetrics] = []
    total_distance = 0
    vehicle_num = 0

    for r_idx, raw_route in enumerate(routes_node_ids):
        route = list(raw_route)
        if not route:
            continue
        # Ignore trivial depot-only routes [depot, depot] or [depot]
        if all(nid == depot_id for nid in route):
            continue

        vehicle_num += 1
        if len(route) < 3 or route[0] != depot_id or route[-1] != depot_id:
            errors.append(
                f"Route {r_idx + 1} does not start and end at depot {depot_id}."
            )

        route_load = 0
        route_dist = 0
        cust_count = 0

        for pos, nid in enumerate(route):
            if nid not in instance.id_to_idx:
                errors.append(f"Route {r_idx + 1} contains unknown node ID {nid}.")
                continue
            idx = instance.id_to_idx[nid]
            is_endpoint = pos == 0 or pos == len(route) - 1
            if not is_endpoint:
                if nid == depot_id:
                    errors.append(
                        f"Route {r_idx + 1} visits depot {depot_id} mid-route."
                    )
                else:
                    cust_count += 1
                    seen_counts[nid] = seen_counts.get(nid, 0) + 1
                    route_load += int(instance.demands[idx])

            if pos > 0 and route[pos - 1] in instance.id_to_idx:
                prev_idx = instance.id_to_idx[route[pos - 1]]
                x1, y1 = float(instance.coords[prev_idx, 0]), float(
                    instance.coords[prev_idx, 1]
                )
                x2, y2 = float(instance.coords[idx, 0]), float(instance.coords[idx, 1])
                route_dist += euc_2d_distance(x1, y1, x2, y2)

        if route_load > cap:
            errors.append(
                f"Route {r_idx + 1} exceeds capacity: load {route_load} > {cap}."
            )

        total_distance += route_dist
        util = (route_load / cap * 100.0) if cap > 0 else 0.0
        route_metrics.append(
            RouteMetrics(
                vehicle_id=vehicle_num,
                node_sequence=tuple(route),
                customer_count=cust_count,
                load=route_load,
                capacity=cap,
                utilization_pct=util,
                distance=route_dist,
            )
        )

    missing = sorted(expected_customers - set(seen_counts.keys()))
    if missing:
        errors.append(
            f"{len(missing)} customer(s) not visited (first 5: {missing[:5]})."
        )

    duplicates = sorted(nid for nid, cnt in seen_counts.items() if cnt > 1)
    if duplicates:
        errors.append(
            f"{len(duplicates)} customer(s) visited multiple times (first 5: {duplicates[:5]})."
        )

    return ValidationReport(
        is_feasible=len(errors) == 0,
        errors=tuple(errors),
        total_distance=total_distance,
        num_vehicles=len(route_metrics),
        visited_customers=len(seen_counts),
        expected_customers=len(expected_customers),
        route_metrics=tuple(route_metrics),
    )
