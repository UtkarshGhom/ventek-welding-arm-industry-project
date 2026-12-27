"""Stress test: random unseen part poses and noise levels at 640x480.

    PYTHONPATH=. python tests/team5/seam_sweep.py [captures per noise level]

Prints failures as well as errors. The detector parameters are not changed here.
"""

import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import synthetic_scenes as scenes
from scripts.team5_seam_demo import evaluate
from src.team5_vision.reconstruction import reconstruct
from src.team5_vision.seam_detection import detect_seams
from src.team5_vision.sources import ReplayCaptureSource

# Seeds 0 to 7 were used while adjusting the detector, so they are not reported.
FIRST_SEED = 100


def random_case(noise_mm: float, seed: int) -> scenes.Case:
    rng = np.random.default_rng([int(noise_mm * 1000), seed])
    x, y = rng.uniform(-0.03, 0.03, 2)
    return scenes.Case(
        f"sweep_{noise_mm}_{seed}", shift_m=(x, y, 0.0), yaw_rad=rng.uniform(-0.5, 0.5),
        noise_sigma_m=noise_mm / 1000, keep_fraction=0.97, seed=seed,
        edge_artefacts=True, outlier_fraction=0.01,
    )


def check(case: scenes.Case, folder: Path) -> dict:
    capture = scenes.write_case(case, folder, 640, 480)
    detection = detect_seams(reconstruct(ReplayCaptureSource(capture).capture()).world_cloud)
    truth = json.loads((folder / "ground_truth" / f"{case.name}.json").read_text("utf-8"))
    (capture / "depth.npy").unlink()
    return evaluate(detection.to_dict(), truth)


def main() -> None:
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    print("noise  found  false  | median / max: endpoint mm   length mm    direction deg")
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(4) as pool:
        for noise in (0.0, 1.0, 2.0, 3.0, 4.0):
            cases = [random_case(noise, FIRST_SEED + n) for n in range(count)]
            results = list(pool.map(lambda case: check(case, Path(folder)), cases))
            found = [match for result in results for match in result["matches"]]
            false = sum(len(result["false_positives"]) for result in results)
            line = f"{noise:.0f} mm  {len(found):2}/{count}   {false:3}    |"
            if found:
                ends = [max(m["start_error_mm"], m["end_error_mm"]) for m in found]
                lengths = [abs(m["length_error_mm"]) for m in found]
                angles = [m["direction_error_deg"] for m in found]
                for values in (ends, lengths, angles):
                    line += f"   {np.median(values):.2f} / {max(values):.2f}"
            print(line)


if __name__ == "__main__":
    main()
