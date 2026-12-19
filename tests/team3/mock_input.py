
#!/usr/bin/env python3
"""Generate reproducible synthetic 50-sample welding telemetry windows."""

import argparse
import json
import random
import time
from pathlib import Path
from typing import Optional

try:
    from .schemas import (
        CellState,
        DefectLabel,
        MockWeldingRecord,
        RobotKinematics,
    )
except ImportError:
    from schemas import (
        CellState,
        DefectLabel,
        MockWeldingRecord,
        RobotKinematics,
    )

WINDOW_INTERVAL_US = 50_000
SAMPLES_PER_WINDOW = 50
DEFAULT_RECORDS = 100


def generate_window(
    sequence_id: int,
    timestamp_us: int,
    fault: Optional[str],
    rng: random.Random,
) -> MockWeldingRecord:
    """Generate one normal or fault-injected welding window."""

    current = [round(rng.gauss(180.0, 3.0), 2)
               for _ in range(SAMPLES_PER_WINDOW)]
    voltage = [round(rng.gauss(22.5, 0.3), 2)
               for _ in range(SAMPLES_PER_WINDOW)]

    gap_width_mm = round(rng.gauss(2.0, 0.04), 3)
    temperature_c = round(rng.gauss(185.0, 2.0), 2)
    wire_feed_speed_mpm = round(rng.gauss(5.5, 0.08), 3)
    linear_velocity_mms = round(rng.gauss(8.0, 0.1), 3)
    tracking_error_mm = round(rng.gauss(0.0, 0.08), 3)

    label = DefectLabel.GOOD

    if fault == "current_spike":
        # Inject a short high-current event.
        for index in range(20, 27):
            current[index] = round(rng.uniform(330.0, 370.0), 2)
        label = DefectLabel.BURN_THROUGH

    elif fault == "voltage_drop":
        # Inject a short low-voltage event.
        for index in range(20, 27):
            voltage[index] = round(rng.uniform(12.0, 16.0), 2)
        label = DefectLabel.POROSITY

    elif fault == "gap_drift":
        gap_width_mm = round(rng.uniform(3.0, 3.8), 3)
        tracking_error_mm = round(rng.uniform(1.0, 2.0), 3)
        label = DefectLabel.UNDERCUT

    elif fault is not None:
        raise ValueError(f"Unknown fault type: {fault}")

    state = CellState(
        timestamp_us=timestamp_us,
        sequence_id=sequence_id,
        current_samples_a=current,
        voltage_samples_v=voltage,
        robot=RobotKinematics(
            joint_positions_rad=[
                0.0, -0.5, 0.8, 0.0, 0.6, 0.0
            ],
            tcp_position_m=[0.442, -0.0525, 0.835],
            tcp_orientation_xyzw=[0.0, 0.7071, 0.0, 0.7071],
        ),
        gap_width_mm=gap_width_mm,
        temperature_c=temperature_c,
        wire_feed_speed_mpm=wire_feed_speed_mpm,
        linear_velocity_mms=linear_velocity_mms,
        tracking_error_mm=tracking_error_mm,
    )

    return MockWeldingRecord(
        **state.model_dump(),
        label=label,
    )


def generate_dataset(
    count: int = DEFAULT_RECORDS,
    seed: int = 42,
    start_timestamp_us: Optional[int] = None,
):
    """Generate approximately 80% normal and 20% anomalous windows."""

    if count < 1:
        raise ValueError("count must be at least 1")

    rng = random.Random(seed)

    if start_timestamp_us is None:
        start_timestamp_us = time.time_ns() // 1_000

    fault_plan = (
        ["current_spike"] * 7
        + ["voltage_drop"] * 7
        + ["gap_drift"] * 6
    )
    rng.shuffle(fault_plan)

    fault_count = round(count * 0.20)
    faults = fault_plan[:min(fault_count, len(fault_plan))]

    records = []

    for index in range(count):
        fault = faults[index] if index < len(faults) else None

        record = generate_window(
            sequence_id=index,
            timestamp_us=start_timestamp_us + index * WINDOW_INTERVAL_US,
            fault=fault,
            rng=rng,
        )
        records.append(record)

    return records


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic Team 3 welding telemetry."
    )
    parser.add_argument("--count", type=int, default=DEFAULT_RECORDS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        default="data/mock/team3_welding_windows.jsonl",
    )
    parser.add_argument(
        "--sample",
        default="data/mock/team3_cell_state_sample.json",
    )
    args = parser.parse_args()

    records = generate_dataset(count=args.count, seed=args.seed)

    output_path = Path(args.output)
    sample_path = Path(args.sample)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sample_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(record.model_dump(mode="json")) + "\n"
            )

    normal_record = next(
        record for record in records if record.label == DefectLabel.GOOD
    )
    sample = normal_record.model_dump(mode="json")
    sample.pop("label", None)

    with sample_path.open("w", encoding="utf-8") as file:
        json.dump(sample, file, indent=2)
        file.write("\n")

    normal_count = sum(
        record.label == DefectLabel.GOOD for record in records
    )

    print(f"Generated {len(records)} windows")
    print(f"Normal: {normal_count}")
    print(f"Fault-injected: {len(records) - normal_count}")
    print(f"JSONL: {output_path}")
    print(f"Runtime sample: {sample_path}")


if __name__ == "__main__":
    main()
