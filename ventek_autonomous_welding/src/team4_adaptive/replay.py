"""Replay Team 4 seam observations and emit one v0.1 correction per event."""

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .adaptation import utc_text
from .tracking import SeamTracker


def demo_events(tracker, nominal):
    """A 10 Hz stationary seam observation followed by duplicate, large and stale inputs."""
    start = datetime(2026, 10, 25, 10, 1, 5, tzinfo=timezone.utc)
    for tick, (y_mm, age_s) in enumerate([
            (0, 0), (0.4, 0), (0.4, 0), (0.4, 0), (0.4, 0.1), (1.1, 0), (0.4, 0.4)]):
        received = start + timedelta(seconds=0.1 * tick)
        sample = {
            "timestamp": utc_text(received - timedelta(seconds=age_s)),
            "frame_id": "robot_base", "position_unit": "m", "valid": True,
            "trajectory_id": tracker.trajectory_id, "trajectory_revision": tracker.revision,
            "joint_id": tracker.joint_id, "waypoint_index": 1,
            "position_m": [nominal[0], nominal[1] + y_mm / 1000, nominal[2]],
        }
        yield {"received_at": utc_text(received), "waypoint_index": 1, "observation": sample}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    examples = Path("integration/examples")
    parser.add_argument("--trajectory", type=Path, default=examples / "trajectory_ok.json")
    parser.add_argument("--scene", type=Path, default=examples / "scene_ok.json")
    parser.add_argument("--joint", default="candidate_001")
    parser.add_argument("--revision", type=int, default=1)
    parser.add_argument("--events", type=Path, help="Input JSON Lines. Omit for the 10 Hz demo.")
    args = parser.parse_args()
    trajectory = json.loads(args.trajectory.read_text(encoding="utf-8-sig"))
    scene = json.loads(args.scene.read_text(encoding="utf-8-sig"))
    tracker = SeamTracker(trajectory, scene, trajectory_revision=args.revision, joint_id=args.joint)

    def publish(events):
        for event in events:
            correction = tracker.update(event["waypoint_index"], event.get("observation"),
                                        received_at=event["received_at"],
                                        process_feedback=event.get("process_feedback"),
                                        time_from_start_s=event.get("time_from_start_s"))
            print(json.dumps(correction, allow_nan=False))

    if args.events is None:
        publish(demo_events(tracker, trajectory["waypoints"][1]["tcp_position_m"]))
    else:
        with args.events.open(encoding="utf-8-sig") as stream:
            publish(json.loads(line) for line in stream if line.strip())


if __name__ == "__main__":
    main()
