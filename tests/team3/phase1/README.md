# Team 3 — Predictive Intelligence (ROS 2 Integration & Live Demo)

Self-contained Team 3 runtime wrapper and color-coded terminal dashboard inside `tests/team3/phase1/` on branch `Team3`.

## 1. Local Setup (macOS / Linux without Docker)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r tests/team3/phase1/requirements.txt
```

Run the existing unit & pipeline tests:
```bash
python -m pytest tests/team3/phase1/test_team3_data_contracts.py tests/team3/phase1/test_team3_pipeline.py
```

Run the live local streaming demo (no ROS 2 required):
```bash
# Mixed stream (GOOD + injected anomalies)
python tests/team3/phase1/ros2_node.py --mode local --filter live

# Faulty windows only
python tests/team3/phase1/ros2_node.py --mode local --filter bad --max-windows 5

# Normal windows only
python tests/team3/phase1/ros2_node.py --mode local --filter good --max-windows 5

# Raw ProcessFeedback JSON lines
python tests/team3/phase1/ros2_node.py --mode local --json-only --max-windows 3
```

## 2. Docker / ROS 2 Humble Execution

From the `docker/` directory:
```bash
docker compose run --rm dev
```

Inside the Ubuntu 22.04 + ROS 2 Humble container:
```bash
source /opt/ros/humble/setup.bash
python3 -m pip install -r tests/team3/phase1/requirements.txt

# Loopback mode: publishes mock CellState on /cell/state and ProcessFeedback on /cell/process_feedback
python3 tests/team3/phase1/ros2_node.py --mode ros2 --filter live

# External-producer mode: listen only on /cell/state
python3 tests/team3/phase1/ros2_node.py --mode ros2 --subscribe-only --max-windows 0
```

## 3. CLI Flags (`ros2_node.py`)
- `--mode {auto,ros2,local}`: `ros2` requires `rclpy`; `local` runs in pure Python; `auto` picks `ros2` if available.
- `--filter {live,good,bad}`: Selects mixed, `GOOD`-only, or fault-only mock windows from `data/mock/team3_welding_windows.jsonl`.
- `--interval-ms <float>`: Publish/stream interval in milliseconds (default `50.0`).
- `--max-windows <int>`: Number of windows to process before printing latency summary (`0` = all/continuous, default `15`).
- `--subscribe-only`: In `ros2` mode, disables the built-in mock `/cell/state` publisher.
- `--json-only`: Prints validated `ProcessFeedback` JSON lines instead of the colorized dashboard.
- `--quiet`: Suppresses dashboard output.

## 4. Expected Output & Latency Target
- **Normal windows** print in green with `IF=NORMAL`, `LGBM=GOOD`, and `lat=<ms> [OK]` (`<= 10 ms`).
- **Anomaly windows** print in red with an advisory panel highlighting `recommended_action`, `root_cause`, `path_deviation_vector_m` (`dx, dy, dz`), and `primary_contributing_feature` (SHAP).
- At completion, a rolling summary reports `min`, `avg`, `p95`, `max`, and count of frames `<= 10.0 ms`.
