# RoutePulse — CVRP Decision-Support System

Interactive Capacitated Vehicle Routing Problem (CVRP) solver and decision-support web application built with **Streamlit**, **Plotly**, and **React + Three.js**.

## Features
- **Custom CVRP Metaheuristic Solver (`solver.py`)**:
  - Exact TSPLIB `EUC_2D` integer edge distances: `floor(sqrt((x_i - x_j)^2 + (y_i - y_j)^2) + 0.5)`.
  - Multi-start construction (Parametric Clarke-Wright Savings + Polar Sweep with Cheapest Insertion).
  - Granular Variable Neighborhood Descent (`2-opt`, `Or-opt` 1–3, `Relocate (1-0)`, `Swap (1-1)`, direct `2-opt*`, and reversed-tail `2-opt*`).
  - Ruin & Recreate Iterated Local Search (Radial, String, and Smallest-Route elimination + Regret-2 insertion + decaying Record-to-Record Travel) within a strict 30-second `time.monotonic()` budget.
- **Independent Feasibility Validator (`validator.py`)**: Recomputes all edge distances from raw coordinates and verifies 100% customer coverage, depot endpoints, and capacity constraints.
- **Interactive Decision-Support UI (`app.py`, `components_3d.py`, `ui_charts.py`)**:
  - In-memory `.vrp` upload (session-isolated) + built-in 60-node synthetic demo.
  - **3D Cityscape (React + Three.js)**, **Light Operational Map**, and **Dark Network Topology** views.
  - Vehicle-wise dispatch inspector, capacity utilization charts, CSV/JSON export, and What-If Scenario Lab.

## Run Locally
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Reproducible CLI
```bash
python solve_cli.py path/to/instance.vrp --time-limit 30 --seed 42
```
