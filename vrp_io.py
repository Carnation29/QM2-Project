"""Standard TSPLIB CVRP (.vrp) parser and data model.

Note: Distance-matrix construction is intentionally NOT performed during parsing
so that it is included inside the solver's 30-second monotonic time budget.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class VRPInstance:
    """Parsed CVRP instance data."""

    name: str
    dimension: int
    capacity: int
    edge_weight_type: str
    node_ids: tuple[int, ...]
    id_to_idx: dict[int, int]
    coords: np.ndarray  # shape (N, 2), float64
    demands: np.ndarray  # shape (N,), int64
    depot_idx: int
    depot_id: int
    customer_indices: tuple[int, ...]
    total_demand: int


def parse_vrp_text(text: str, fallback_name: str = "Uploaded_Instance") -> VRPInstance:
    """Parse a standard TSPLIB CVRP .vrp text into a VRPInstance."""
    name = fallback_name
    vrp_type = ""
    dimension = None
    capacity = None
    edge_weight_type = "EUC_2D"

    coords_by_id: dict[int, tuple[float, float]] = {}
    demands_by_id: dict[int, int] = {}
    depot_ids: list[int] = []

    section: str | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        upper = line.upper()
        if upper == "EOF":
            break

        if upper.startswith("NODE_COORD_SECTION"):
            section = "NODE_COORD"
            continue
        if upper.startswith("DEMAND_SECTION"):
            section = "DEMAND"
            continue
        if upper.startswith("DEPOT_SECTION"):
            section = "DEPOT"
            continue

        if section is None:
            if ":" in line:
                key, val = line.split(":", 1)
                key = key.strip().upper()
                val = val.strip()
                if key == "NAME":
                    name = val
                elif key == "TYPE":
                    vrp_type = val.upper()
                elif key == "DIMENSION":
                    dimension = int(val)
                elif key == "CAPACITY":
                    capacity = int(val)
                elif key == "EDGE_WEIGHT_TYPE":
                    edge_weight_type = val.upper()
            continue

        parts = line.split()
        if section == "NODE_COORD":
            if len(parts) < 3:
                raise ValueError(f"Invalid NODE_COORD_SECTION line: {raw_line!r}")
            nid = int(parts[0])
            x = float(parts[1])
            y = float(parts[2])
            coords_by_id[nid] = (x, y)
        elif section == "DEMAND":
            if len(parts) < 2:
                raise ValueError(f"Invalid DEMAND_SECTION line: {raw_line!r}")
            nid = int(parts[0])
            dem = int(round(float(parts[1])))
            demands_by_id[nid] = dem
        elif section == "DEPOT":
            val = int(parts[0])
            if val == -1:
                section = None
            else:
                depot_ids.append(val)

    if vrp_type and "CVRP" not in vrp_type:
        raise ValueError(f"Unsupported VRP TYPE: {vrp_type!r}. Expected CVRP.")
    if edge_weight_type != "EUC_2D":
        raise ValueError(
            f"Unsupported EDGE_WEIGHT_TYPE: {edge_weight_type!r}. Expected EUC_2D."
        )
    if capacity is None or capacity <= 0:
        raise ValueError(f"Invalid or missing CAPACITY: {capacity}")
    if not coords_by_id:
        raise ValueError("Missing NODE_COORD_SECTION data.")
    if not demands_by_id:
        raise ValueError("Missing DEMAND_SECTION data.")
    if not depot_ids:
        raise ValueError("Missing DEPOT_SECTION data.")

    if len(depot_ids) > 1:
        raise ValueError(
            f"Multiple depots found ({depot_ids}); only single-depot CVRP is supported."
        )
    depot_id = depot_ids[0]
    if depot_id not in coords_by_id:
        raise ValueError(f"Depot ID {depot_id} missing from NODE_COORD_SECTION.")

    if dimension is not None and len(coords_by_id) != dimension:
        raise ValueError(
            f"DIMENSION ({dimension}) does not match coordinate count ({len(coords_by_id)})."
        )
    if set(coords_by_id.keys()) != set(demands_by_id.keys()):
        raise ValueError("Node IDs in NODE_COORD_SECTION and DEMAND_SECTION do not match.")

    # Place depot at index 0 for clean internal indexing, preserving original node IDs
    other_ids = sorted(nid for nid in coords_by_id.keys() if nid != depot_id)
    node_ids = (depot_id, *other_ids)
    n = len(node_ids)
    id_to_idx = {nid: idx for idx, nid in enumerate(node_ids)}

    coords = np.zeros((n, 2), dtype=np.float64)
    demands = np.zeros(n, dtype=np.int64)
    for idx, nid in enumerate(node_ids):
        coords[idx, 0], coords[idx, 1] = coords_by_id[nid]
        demands[idx] = demands_by_id[nid]

    if demands[0] != 0:
        raise ValueError(f"Depot (node {depot_id}) has non-zero demand {demands[0]}.")

    customer_indices = tuple(range(1, n))
    if any(demands[i] < 0 for i in customer_indices):
        raise ValueError("Customer demands must be non-negative.")
    if any(demands[i] > capacity for i in customer_indices):
        over = [node_ids[i] for i in customer_indices if demands[i] > capacity]
        raise ValueError(
            f"Customer(s) {over[:5]} have demand exceeding vehicle capacity {capacity}."
        )

    return VRPInstance(
        name=name,
        dimension=n,
        capacity=capacity,
        edge_weight_type=edge_weight_type,
        node_ids=node_ids,
        id_to_idx=id_to_idx,
        coords=coords,
        demands=demands,
        depot_idx=0,
        depot_id=depot_id,
        customer_indices=customer_indices,
        total_demand=int(demands[1:].sum()),
    )


def load_vrp_file(path: str | Path) -> VRPInstance:
    """Load and parse a .vrp file from disk."""
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace")
    return parse_vrp_text(text, fallback_name=p.stem)
