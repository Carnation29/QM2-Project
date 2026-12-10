"""Custom CVRP Metaheuristic Solver (Multi-Start + Granular VND + Ruin & Recreate ILS).

Strictly uses custom-implemented heuristics and metaheuristics (no external
routing libraries or solvers). Enforces a monotonic wall-clock deadline
covering distance-matrix construction, preprocessing, construction, and search.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import time
from typing import Callable

import numpy as np

from vrp_io import VRPInstance
from validator import ValidationReport, validate_solution


@dataclass(frozen=True)
class ConvergencePoint:
    """Timestamped improvement event during optimization."""

    elapsed_sec: float
    total_distance: int
    num_vehicles: int


@dataclass(frozen=True)
class SolveResult:
    """Complete output of a CVRP optimization run."""

    instance_name: str
    routes_node_ids: tuple[tuple[int, ...], ...]
    total_distance: int
    num_vehicles: int
    elapsed_sec: float
    best_found_sec: float
    time_limit_sec: float
    seed: int
    capacity_used: int
    iterations: int
    convergence_history: tuple[ConvergencePoint, ...]
    validation: ValidationReport


def _build_distance_matrix(coords: np.ndarray) -> list[list[int]]:
    """Build exact TSPLIB EUC_2D integer distance matrix inside the time budget."""
    dx = coords[:, 0:1] - coords[:, 0:1].T
    dy = coords[:, 1:2] - coords[:, 1:2].T
    mat = np.floor(np.sqrt(dx * dx + dy * dy) + 0.5).astype(np.int64)
    np.fill_diagonal(mat, 0)
    return mat.tolist()


def _build_knn(dist: list[list[int]], k: int) -> list[list[int]]:
    """Precompute k nearest customer neighbors for each node (excluding depot 0)."""
    n = len(dist)
    knn: list[list[int]] = [[] for _ in range(n)]
    for i in range(1, n):
        row = dist[i]
        # Sort customer indices 1..n-1 excluding i
        neighbors = sorted((j for j in range(1, n) if j != i), key=row.__getitem__)
        knn[i] = neighbors[:k]
    return knn


def _route_cost(route: list[int], dist: list[list[int]]) -> int:
    """Compute integer distance of a single route (list of customer indices, depot=0)."""
    if not route:
        return 0
    c = dist[0][route[0]] + dist[route[-1]][0]
    for i in range(len(route) - 1):
        c += dist[route[i]][route[i + 1]]
    return c


def _solution_cost(routes: list[list[int]], dist: list[list[int]]) -> int:
    return sum(_route_cost(r, dist) for r in routes if r)


def _clarke_wright(
    n: int,
    dist: list[list[int]],
    demands: list[int],
    cap: int,
    lam: float,
    rng: random.Random,
    noise: float = 0.0,
) -> list[list[int]]:
    """Randomized parametric Clarke-Wright Savings algorithm."""
    savings: list[tuple[float, int, int]] = []
    d0 = dist[0]
    for i in range(1, n):
        di = dist[i]
        d0i = d0[i]
        for j in range(i + 1, n):
            s = d0i + d0[j] - lam * di[j]
            if noise > 0.0:
                s *= 1.0 + rng.uniform(-noise, noise)
            if s > 0:
                savings.append((s, i, j))
    savings.sort(key=lambda x: x[0], reverse=True)

    # Each customer starts in its own route
    routes: dict[int, list[int]] = {i: [i] for i in range(1, n)}
    route_load: dict[int, int] = {i: demands[i] for i in range(1, n)}
    cust_route: list[int] = list(range(n))  # cust_route[i] = route id

    for _, i, j in savings:
        ri = cust_route[i]
        rj = cust_route[j]
        if ri == rj:
            continue
        if route_load[ri] + route_load[rj] > cap:
            continue
        route_i = routes[ri]
        route_j = routes[rj]
        # i and j must be endpoints of their respective routes
        i_start = route_i[0] == i
        i_end = route_i[-1] == i
        j_start = route_j[0] == j
        j_end = route_j[-1] == j
        if not ((i_start or i_end) and (j_start or j_end)):
            continue

        if i_end and j_start:
            merged = route_i + route_j
        elif i_start and j_end:
            merged = route_j + route_i
        elif i_end and j_end:
            merged = route_i + route_j[::-1]
        else:  # i_start and j_start
            merged = route_i[::-1] + route_j

        routes[ri] = merged
        route_load[ri] += route_load[rj]
        for node in route_j:
            cust_route[node] = ri
        del routes[rj]
        del route_load[rj]

    return [r for r in routes.values() if r]


def _polar_sweep_construction(
    n: int,
    coords: np.ndarray,
    dist: list[list[int]],
    demands: list[int],
    cap: int,
    angle_offset: float,
    clockwise: bool,
) -> list[list[int]]:
    """Polar sweep clustering followed by cheapest insertion per cluster."""
    dx = coords[1:, 0] - coords[0, 0]
    dy = coords[1:, 1] - coords[0, 1]
    angles = np.arctan2(dy, dx)
    if clockwise:
        angles = -angles
    angles = (angles - angle_offset) % (2.0 * math.pi)
    order = [int(i + 1) for i in np.argsort(angles)]

    routes: list[list[int]] = []
    cur_cluster: list[int] = []
    cur_load = 0
    for c in order:
        dem = demands[c]
        if cur_load + dem <= cap:
            cur_cluster.append(c)
            cur_load += dem
        else:
            routes.append(_cheapest_insertion_tsp(cur_cluster, dist))
            cur_cluster = [c]
            cur_load = dem
    if cur_cluster:
        routes.append(_cheapest_insertion_tsp(cur_cluster, dist))
    return routes


def _cheapest_insertion_tsp(nodes: list[int], dist: list[list[int]]) -> list[int]:
    """Order a single route's customers via cheapest insertion from depot."""
    if len(nodes) <= 2:
        return list(nodes)
    # Start with farthest node from depot
    farthest = max(nodes, key=lambda u: dist[0][u])
    route = [farthest]
    remaining = [u for u in nodes if u != farthest]
    while remaining:
        best_delta = 10**15
        best_u = -1
        best_pos = 0
        for u in remaining:
            du = dist[u]
            # Try all insertion positions
            m = len(route)
            for pos in range(m + 1):
                prev_n = 0 if pos == 0 else route[pos - 1]
                next_n = 0 if pos == m else route[pos]
                delta = du[prev_n] + du[next_n] - dist[prev_n][next_n]
                if delta < best_delta:
                    best_delta = delta
                    best_u = u
                    best_pos = pos
        route.insert(best_pos, best_u)
        remaining.remove(best_u)
    return route


def _intra_2opt(route: list[int], dist: list[list[int]]) -> bool:
    """First-improvement intra-route 2-opt."""
    m = len(route)
    if m < 2:
        return False
    improved = False
    changed = True
    while changed:
        changed = False
        for i in range(m - 1):
            a = 0 if i == 0 else route[i - 1]
            b = route[i]
            dab = dist[a][b]
            da = dist[a]
            db = dist[b]
            for j in range(i + 1, m):
                c = route[j]
                d = 0 if j == m - 1 else route[j + 1]
                if da[c] + db[d] < dab + dist[c][d]:
                    route[i : j + 1] = route[i : j + 1][::-1]
                    changed = True
                    improved = True
                    b = route[i]
                    dab = dist[a][b]
                    db = dist[b]
    return improved


def _intra_or_opt(route: list[int], dist: list[list[int]]) -> bool:
    """Intra-route Or-opt relocating segments of length 1, 2, 3."""
    improved = False
    for seg_len in (1, 2, 3):
        changed = True
        while changed:
            changed = False
            m = len(route)
            if m <= seg_len:
                break
            for i in range(m - seg_len + 1):
                prev_i = 0 if i == 0 else route[i - 1]
                first = route[i]
                last = route[i + seg_len - 1]
                next_i = 0 if i + seg_len == m else route[i + seg_len]
                rem_gain = (
                    dist[prev_i][first]
                    + dist[last][next_i]
                    - dist[prev_i][next_i]
                )
                best_pos = -1
                best_delta = 0
                for pos in range(m - seg_len + 1):
                    if pos == i:
                        continue
                    # Position in route after removing [i : i + seg_len]
                    if pos < i:
                        p_prev = 0 if pos == 0 else route[pos - 1]
                        p_next = route[pos]
                    else:
                        # pos > i
                        adj = pos + seg_len
                        p_prev = route[adj - 1]
                        p_next = 0 if adj == m else route[adj]
                    ins_cost = (
                        dist[p_prev][first]
                        + dist[last][p_next]
                        - dist[p_prev][p_next]
                    )
                    delta = ins_cost - rem_gain
                    if delta < best_delta:
                        best_delta = delta
                        best_pos = pos
                if best_pos != -1:
                    seg = route[i : i + seg_len]
                    del route[i : i + seg_len]
                    route[best_pos:best_pos] = seg
                    changed = True
                    improved = True
                    break
    return improved


def _granular_vnd(
    routes: list[list[int]],
    dist: list[list[int]],
    demands: list[int],
    cap: int,
    knn: list[list[int]],
    deadline: float,
    rng: random.Random,
    dirty_indices: set[int] | None = None,
) -> list[list[int]]:
    """Granular Variable Neighborhood Descent (intra + inter-route moves)."""
    # Remove empty routes
    routes = [list(r) for r in routes if r]
    loads = [sum(demands[u] for u in r) for r in routes]

    if dirty_indices is None:
        dirty = set(range(len(routes)))
    else:
        dirty = {idx for idx in dirty_indices if idx < len(routes)}

    # Initial intra-route polish on dirty routes
    for r_idx in list(dirty):
        _intra_2opt(routes[r_idx], dist)
        _intra_or_opt(routes[r_idx], dist)

    # Node -> (route_idx, pos)
    node_route = [0] * len(dist)
    node_pos = [0] * len(dist)

    def rebuild_index() -> None:
        for r_i, r in enumerate(routes):
            for p_i, u in enumerate(r):
                node_route[u] = r_i
                node_pos[u] = p_i

    rebuild_index()

    while dirty and time.monotonic() < deadline:
        next_dirty: set[int] = set()
        # Process dirty routes in randomized order
        active_routes = list(dirty)
        rng.shuffle(active_routes)

        for r_a in active_routes:
            if time.monotonic() >= deadline:
                break
            if r_a >= len(routes) or not routes[r_a]:
                continue

            route_a = routes[r_a]
            moved_in_ra = False

            # Iterate over nodes in route_a (snapshot since route_a may mutate)
            for u in list(route_a):
                if time.monotonic() >= deadline:
                    break
                if node_route[u] != r_a:
                    continue
                pos_u = node_pos[u]
                m_a = len(route_a)
                if pos_u >= m_a or route_a[pos_u] != u:
                    continue

                prev_u = 0 if pos_u == 0 else route_a[pos_u - 1]
                next_u = 0 if pos_u == m_a - 1 else route_a[pos_u + 1]
                dem_u = demands[u]
                du = dist[u]
                rem_u_delta = dist[prev_u][next_u] - du[prev_u] - du[next_u]

                # 1. Inter-route Relocate (1-0) to neighbor v's route
                best_reloc_delta = 0
                best_reloc_rb = -1
                best_reloc_pos = -1

                for v in knn[u]:
                    r_b = node_route[v]
                    if r_b == r_a or not routes[r_b]:
                        continue
                    if loads[r_b] + dem_u > cap:
                        continue
                    route_b = routes[r_b]
                    pos_v = node_pos[v]
                    m_b = len(route_b)

                    # Try inserting u before v
                    pv = 0 if pos_v == 0 else route_b[pos_v - 1]
                    delta_before = rem_u_delta + du[pv] + du[v] - dist[pv][v]
                    if delta_before < best_reloc_delta:
                        best_reloc_delta = delta_before
                        best_reloc_rb = r_b
                        best_reloc_pos = pos_v

                    # Try inserting u after v
                    nv = 0 if pos_v == m_b - 1 else route_b[pos_v + 1]
                    delta_after = rem_u_delta + du[v] + du[nv] - dist[v][nv]
                    if delta_after < best_reloc_delta:
                        best_reloc_delta = delta_after
                        best_reloc_rb = r_b
                        best_reloc_pos = pos_v + 1

                if best_reloc_rb != -1:
                    r_b = best_reloc_rb
                    route_b = routes[r_b]
                    del route_a[pos_u]
                    route_b.insert(best_reloc_pos, u)
                    loads[r_a] -= dem_u
                    loads[r_b] += dem_u
                    _intra_2opt(route_a, dist)
                    _intra_2opt(route_b, dist)
                    _intra_or_opt(route_a, dist)
                    _intra_or_opt(route_b, dist)
                    for p_i, node in enumerate(route_a):
                        node_route[node] = r_a
                        node_pos[node] = p_i
                    for p_i, node in enumerate(route_b):
                        node_route[node] = r_b
                        node_pos[node] = p_i
                    next_dirty.add(r_a)
                    next_dirty.add(r_b)
                    moved_in_ra = True
                    break

                # 2. Inter-route Swap (1-1) with neighbor v
                best_swap_delta = 0
                best_swap_rb = -1
                best_swap_pos_v = -1

                for v in knn[u]:
                    r_b = node_route[v]
                    if r_b == r_a or not routes[r_b]:
                        continue
                    dem_v = demands[v]
                    if loads[r_a] - dem_u + dem_v > cap or loads[r_b] - dem_v + dem_u > cap:
                        continue
                    route_b = routes[r_b]
                    pos_v = node_pos[v]
                    m_b = len(route_b)
                    pv = 0 if pos_v == 0 else route_b[pos_v - 1]
                    nv = 0 if pos_v == m_b - 1 else route_b[pos_v + 1]
                    dv = dist[v]

                    old_cost = (
                        du[prev_u] + du[next_u] + dv[pv] + dv[nv]
                    )
                    new_cost = (
                        dv[prev_u] + dv[next_u] + du[pv] + du[nv]
                    )
                    delta = new_cost - old_cost
                    if delta < best_swap_delta:
                        best_swap_delta = delta
                        best_swap_rb = r_b
                        best_swap_pos_v = pos_v

                if best_swap_rb != -1:
                    r_b = best_swap_rb
                    route_b = routes[r_b]
                    v = route_b[best_swap_pos_v]
                    dem_v = demands[v]
                    route_a[pos_u] = v
                    route_b[best_swap_pos_v] = u
                    loads[r_a] += dem_v - dem_u
                    loads[r_b] += dem_u - dem_v
                    _intra_2opt(route_a, dist)
                    _intra_2opt(route_b, dist)
                    _intra_or_opt(route_a, dist)
                    _intra_or_opt(route_b, dist)
                    for p_i, node in enumerate(route_a):
                        node_route[node] = r_a
                        node_pos[node] = p_i
                    for p_i, node in enumerate(route_b):
                        node_route[node] = r_b
                        node_pos[node] = p_i
                    next_dirty.add(r_a)
                    next_dirty.add(r_b)
                    moved_in_ra = True
                    break

                # 3. Inter-route 2-opt* (tail swap) between u in r_a and v in r_b
                pref_a = 0
                for idx_k in range(pos_u + 1):
                    pref_a += demands[route_a[idx_k]]
                suf_a = loads[r_a] - pref_a

                for v in knn[u]:
                    r_b = node_route[v]
                    if r_b == r_a or not routes[r_b]:
                        continue
                    route_b = routes[r_b]
                    pos_v = node_pos[v]
                    m_b = len(route_b)
                    # Compute prefix load up to pos_v
                    pref_b = 0
                    for idx_k in range(pos_v + 1):
                        pref_b += demands[route_b[idx_k]]
                    suf_b = loads[r_b] - pref_b

                    # Direct tail swap: (A_pref + B_suf) and (B_pref + A_suf)
                    if pref_a + suf_b <= cap and pref_b + suf_a <= cap:
                        na = 0 if pos_u == m_a - 1 else route_a[pos_u + 1]
                        nb = 0 if pos_v == m_b - 1 else route_b[pos_v + 1]
                        delta = (
                            dist[u][nb] + dist[v][na] - dist[u][na] - dist[v][nb]
                        )
                        if delta < 0:
                            new_a = route_a[: pos_u + 1] + route_b[pos_v + 1 :]
                            new_b = route_b[: pos_v + 1] + route_a[pos_u + 1 :]
                            routes[r_a] = new_a
                            routes[r_b] = new_b
                            loads[r_a] = pref_a + suf_b
                            loads[r_b] = pref_b + suf_a
                            _intra_2opt(routes[r_a], dist)
                            _intra_2opt(routes[r_b], dist)
                            _intra_or_opt(routes[r_a], dist)
                            _intra_or_opt(routes[r_b], dist)
                            for p_i, node in enumerate(routes[r_a]):
                                node_route[node] = r_a
                                node_pos[node] = p_i
                            for p_i, node in enumerate(routes[r_b]):
                                node_route[node] = r_b
                                node_pos[node] = p_i
                            next_dirty.add(r_a)
                            next_dirty.add(r_b)
                            moved_in_ra = True
                            break

                    # Reversed-tail 2-opt*: (A_pref + rev(B_pref)) and (rev(A_suf) + B_suf)
                    if pref_a + pref_b <= cap and suf_a + suf_b <= cap:
                        na = 0 if pos_u == m_a - 1 else route_a[pos_u + 1]
                        nb = 0 if pos_v == m_b - 1 else route_b[pos_v + 1]
                        delta_rev = (
                            dist[u][v] + dist[na][nb] - dist[u][na] - dist[v][nb]
                        )
                        if delta_rev < 0:
                            new_a = route_a[: pos_u + 1] + route_b[: pos_v + 1][::-1]
                            new_b = route_a[pos_u + 1 :][::-1] + route_b[pos_v + 1 :]
                            routes[r_a] = new_a
                            routes[r_b] = new_b
                            loads[r_a] = pref_a + pref_b
                            loads[r_b] = suf_a + suf_b
                            _intra_2opt(routes[r_a], dist)
                            _intra_2opt(routes[r_b], dist)
                            _intra_or_opt(routes[r_a], dist)
                            _intra_or_opt(routes[r_b], dist)
                            for p_i, node in enumerate(routes[r_a]):
                                node_route[node] = r_a
                                node_pos[node] = p_i
                            for p_i, node in enumerate(routes[r_b]):
                                node_route[node] = r_b
                                node_pos[node] = p_i
                            next_dirty.add(r_a)
                            next_dirty.add(r_b)
                            moved_in_ra = True
                            break

                if moved_in_ra:
                    break

        dirty = next_dirty

    return [r for r in routes if r]


def _ruin_and_recreate(
    routes: list[list[int]],
    dist: list[list[int]],
    demands: list[int],
    cap: int,
    knn: list[list[int]],
    rng: random.Random,
    mode: int,
) -> tuple[list[list[int]], set[int]]:
    """Destroy part of the solution and reconstruct with Regret-2 insertion."""
    routes = [list(r) for r in routes if r]
    n_cust = len(dist) - 1
    removed: list[int] = []
    removed_set: set[int] = set()

    if mode == 0:
        # Radial / Related removal around a random seed
        seed_c = rng.randint(1, n_cust)
        q = rng.randint(max(8, n_cust // 25), min(50, max(12, n_cust // 8)))
        cand = knn[seed_c][: min(len(knn[seed_c]), q * 2)]
        removed_set.add(seed_c)
        for v in cand:
            if len(removed_set) >= q:
                break
            if rng.random() < 0.78:
                removed_set.add(v)
        removed = list(removed_set)
    elif mode == 1:
        # String removal from 2..4 nearby routes
        seed_c = rng.randint(1, n_cust)
        target_routes = set()
        cust_to_r = {}
        for r_i, r in enumerate(routes):
            for u in r:
                cust_to_r[u] = r_i
        target_routes.add(cust_to_r[seed_c])
        for v in knn[seed_c]:
            target_routes.add(cust_to_r[v])
            if len(target_routes) >= rng.randint(2, 4):
                break
        for r_i in target_routes:
            r = routes[r_i]
            if not r:
                continue
            seg_len = min(len(r), rng.randint(2, max(3, min(9, len(r)))))
            start = rng.randint(0, len(r) - seg_len)
            for u in r[start : start + seg_len]:
                if u not in removed_set:
                    removed_set.add(u)
                    removed.append(u)
    else:
        # Smallest-load route elimination + nearby customers
        loads = [sum(demands[u] for u in r) for r in routes]
        min_ri = min(range(len(routes)), key=lambda i: (loads[i], len(routes[i])))
        for u in routes[min_ri]:
            removed_set.add(u)
            removed.append(u)
        if removed:
            anchor = rng.choice(removed)
            extra = rng.randint(4, 14)
            for v in knn[anchor]:
                if v not in removed_set:
                    removed_set.add(v)
                    removed.append(v)
                    if len(removed) >= len(routes[min_ri]) + extra:
                        break

    # Filter out removed customers from routes and track modified routes
    new_routes: list[list[int]] = []
    dirty_indices: set[int] = set()
    for r in routes:
        filtered = [u for u in r if u not in removed_set]
        if filtered:
            if len(filtered) != len(r):
                dirty_indices.add(len(new_routes))
            new_routes.append(filtered)

    loads = [sum(demands[u] for u in r) for r in new_routes]
    rng.shuffle(removed)

    # Regret-2 insertion
    unrouted = list(removed)
    while unrouted:
        best_regret = -1
        best_u = -1
        best_ri = -1
        best_pos = 0

        for u in unrouted:
            dem_u = demands[u]
            du = dist[u]
            first_cost = 10**15
            second_cost = 10**15
            first_ri = -1
            first_pos = 0

            for r_i, r in enumerate(new_routes):
                if loads[r_i] + dem_u > cap:
                    continue
                m = len(r)
                best_r_delta = 10**15
                best_r_pos = 0
                for pos in range(m + 1):
                    prev_n = 0 if pos == 0 else r[pos - 1]
                    next_n = 0 if pos == m else r[pos]
                    delta = du[prev_n] + du[next_n] - dist[prev_n][next_n]
                    if delta < best_r_delta:
                        best_r_delta = delta
                        best_r_pos = pos
                if best_r_delta < first_cost:
                    second_cost = first_cost
                    first_cost = best_r_delta
                    first_ri = r_i
                    first_pos = best_r_pos
                elif best_r_delta < second_cost:
                    second_cost = best_r_delta

            # Fallback: open a new route [u]
            new_route_cost = 2 * du[0]
            if first_ri == -1:
                regret = 10**12
                first_ri = len(new_routes)
                first_pos = 0
            else:
                if second_cost >= 10**14:
                    second_cost = new_route_cost
                regret = second_cost - first_cost

            if regret > best_regret:
                best_regret = regret
                best_u = u
                best_ri = first_ri
                best_pos = first_pos

        if best_ri == len(new_routes):
            new_routes.append([best_u])
            loads.append(demands[best_u])
            dirty_indices.add(best_ri)
        else:
            new_routes[best_ri].insert(best_pos, best_u)
            loads[best_ri] += demands[best_u]
            dirty_indices.add(best_ri)
        unrouted.remove(best_u)

    return new_routes, dirty_indices


def solve_cvrp(
    instance: VRPInstance,
    time_limit_sec: float = 30.0,
    seed: int = 42,
    capacity_override: int | None = None,
    progress_callback: Callable[[float, int, int], None] | None = None,
) -> SolveResult:
    """Solve a single-depot CVRP instance within a strict monotonic time budget.

    Args:
        instance: Parsed VRPInstance.
        time_limit_sec: Maximum wall-clock seconds (default 30.0).
        seed: Random seed for reproducibility (default 42).
        capacity_override: Optional scenario capacity override.
        progress_callback: Optional callback(elapsed_sec, best_dist, num_vehicles).
    """
    t_start = time.monotonic()
    # Keep a small 0.12s buffer so post-search return stays strictly <= time_limit_sec
    hard_deadline = t_start + max(0.2, time_limit_sec - 0.12)
    rng = random.Random(seed)

    cap = instance.capacity if capacity_override is None else int(capacity_override)
    demands = instance.demands.tolist()
    n = instance.dimension

    # Verify capacity is sufficient for max customer demand
    max_dem = max(demands[1:]) if n > 1 else 0
    if max_dem > cap:
        raise ValueError(
            f"Capacity {cap} is smaller than maximum customer demand {max_dem}."
        )

    # 1. Distance matrix & k-NN preprocessing (inside the monotonic budget!)
    dist = _build_distance_matrix(instance.coords)
    knn = _build_knn(dist, k=min(35, max(1, n - 2)))

    best_routes: list[list[int]] = []
    best_cost = 10**18
    best_found_sec = 0.0
    history: list[ConvergencePoint] = []

    def record_best(cand_routes: list[list[int]], cand_cost: int) -> None:
        nonlocal best_routes, best_cost, best_found_sec
        if cand_cost < best_cost:
            best_cost = cand_cost
            best_routes = [list(r) for r in cand_routes if r]
            best_found_sec = time.monotonic() - t_start
            history.append(
                ConvergencePoint(
                    elapsed_sec=best_found_sec,
                    total_distance=best_cost,
                    num_vehicles=len(best_routes),
                )
            )
            if progress_callback is not None:
                progress_callback(best_found_sec, best_cost, len(best_routes))

    # 2. Multi-start construction + Granular VND
    candidates: list[list[list[int]]] = []
    for lam in (1.0, 0.85, 1.15, 0.7, 1.3):
        if time.monotonic() >= hard_deadline:
            break
        candidates.append(_clarke_wright(n, dist, demands, cap, lam, rng, noise=0.0))
        candidates.append(_clarke_wright(n, dist, demands, cap, lam, rng, noise=0.05))

    for idx_s in range(4):
        if time.monotonic() >= hard_deadline:
            break
        angle = (idx_s * math.pi) / 2.0
        candidates.append(
            _polar_sweep_construction(
                n, instance.coords, dist, demands, cap, angle, idx_s % 2 == 0
            )
        )

    # Evaluate and polish top candidates
    scored = sorted(
        ((_solution_cost(c, dist), c) for c in candidates), key=lambda x: x[0]
    )
    if scored:
        # Immediately record best raw constructive solution as safe fallback
        record_best(scored[0][1], scored[0][0])

    # Polish top 4 diverse candidates with Granular VND
    construction_deadline = min(hard_deadline, t_start + max(1.0, time_limit_sec * 0.25))
    for _, cand in scored[:4]:
        if time.monotonic() >= construction_deadline:
            break
        polished = _granular_vnd(cand, dist, demands, cap, knn, construction_deadline, rng)
        p_cost = _solution_cost(polished, dist)
        record_best(polished, p_cost)

    # 3. Iterated Local Search (Ruin & Recreate + Granular VND + Record-to-Record)
    cur_routes = [list(r) for r in best_routes]
    cur_cost = best_cost
    iterations = 0
    stagnation = 0

    while time.monotonic() < hard_deadline:
        iterations += 1
        now = time.monotonic()
        progress = min(1.0, (now - t_start) / max(0.1, time_limit_sec))

        # Choose ruin mode: radial (0), string (1), or route-elimination (2)
        if iterations % 14 == 0 and len(cur_routes) > 2:
            mode = 2
        elif iterations % 2 == 0:
            mode = 1
        else:
            mode = 0

        ruined_routes, dirty = _ruin_and_recreate(
            cur_routes, dist, demands, cap, knn, rng, mode
        )
        improved_routes = _granular_vnd(
            ruined_routes,
            dist,
            demands,
            cap,
            knn,
            hard_deadline,
            rng,
            dirty_indices=dirty,
        )
        imp_cost = _solution_cost(improved_routes, dist)

        if imp_cost < best_cost:
            record_best(improved_routes, imp_cost)
            cur_routes = [list(r) for r in improved_routes]
            cur_cost = imp_cost
            stagnation = 0
        else:
            # Record-to-Record Travel threshold decaying from 1.2% to 0.05%
            threshold = 0.012 * (1.0 - progress) + 0.0005
            if imp_cost <= best_cost * (1.0 + threshold):
                cur_routes = improved_routes
                cur_cost = imp_cost
            else:
                stagnation += 1
                if stagnation >= 18:
                    cur_routes = [list(r) for r in best_routes]
                    cur_cost = best_cost
                    stagnation = 0

    # Convert internal indices to original node IDs with explicit depot endpoints
    depot_id = instance.depot_id
    node_ids = instance.node_ids
    routes_node_ids = tuple(
        (depot_id, *(node_ids[u] for u in r), depot_id) for r in best_routes if r
    )

    elapsed_sec = time.monotonic() - t_start
    validation = validate_solution(
        instance, routes_node_ids, capacity_override=cap
    )

    return SolveResult(
        instance_name=instance.name,
        routes_node_ids=routes_node_ids,
        total_distance=validation.total_distance,
        num_vehicles=validation.num_vehicles,
        elapsed_sec=elapsed_sec,
        best_found_sec=best_found_sec,
        time_limit_sec=time_limit_sec,
        seed=seed,
        capacity_used=cap,
        iterations=iterations,
        convergence_history=tuple(history),
        validation=validation,
    )
