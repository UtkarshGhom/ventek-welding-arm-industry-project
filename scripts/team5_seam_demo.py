#!/usr/bin/env python3
"""Team 5 offline demonstration: depth capture in, visible weld-seam candidates out.

    PYTHONPATH=. python scripts/team5_seam_demo.py <capture_dir>... --output <dir>
        [--ground-truth <file or directory>] [--no-ply]

For each capture this writes to <output>/<capture name>/:
    overview.png          depth image, segmentation, 3D view and top view
    reconstructed.ply     original point cloud
    segmented.ply         points coloured by surface, with the seam in red
    candidates.json       machine-readable result
    evaluation.json       errors, only with --ground-truth

Ground truth is opened only after the candidates have been written.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.team5_vision.observation import CaptureError
from src.team5_vision.ply_export import write_ply
from src.team5_vision.reconstruction import project, reconstruct
from src.team5_vision.seam_detection import detect_seams
from src.team5_vision.sources import ReplayCaptureSource

SUPPORT, UNASSIGNED = (150, 150, 150), (225, 225, 225)
PALETTE = [(31, 119, 180), (44, 160, 44), (255, 127, 14), (148, 103, 189), (23, 190, 207),
           (188, 189, 34), (227, 119, 194), (140, 86, 75), (127, 60, 141), (17, 165, 121)]
SEAM_RED, START_GREEN, END_BLUE = (220, 0, 0), (0, 170, 0), (0, 0, 220)


def point_colours(detection):
    colours = np.tile(np.array(UNASSIGNED, np.uint8), (detection.cloud.point_count, 1))
    parts = [s for s in detection.segmentation.segments if not s.is_support]
    for segment in detection.segmentation.segments:
        colour = SUPPORT if segment.is_support else PALETTE[parts.index(segment) % len(PALETTE)]
        colours[segment.point_indices] = colour
    return colours


def write_segmented_ply(path, detection, colours):
    """Coloured cloud plus densely sampled seams and round endpoint markers."""
    points, all_colours = [detection.cloud.points_m], [colours]
    ball = np.random.default_rng(0).normal(size=(300, 3))
    ball *= 0.003 / np.linalg.norm(ball, axis=1, keepdims=True)
    for seam in detection.candidates:
        start, end = seam.start_point_m, seam.end_point_m
        line = start + np.linspace(0, 1, 2000)[:, None] * (end - start)
        for extra, colour in ((line, SEAM_RED), (start + ball, START_GREEN), (end + ball, END_BLUE)):
            points.append(extra)
            all_colours.append(np.tile(np.array(colour, np.uint8), (len(extra), 1)))
    points, all_colours = np.vstack(points), np.vstack(all_colours)
    vertices = np.empty(len(points), dtype=[*((a, "<f8") for a in "xyz"), ("rgb", "u1", 3)])
    for axis, name in enumerate("xyz"):
        vertices[name] = points[:, axis]
    vertices["rgb"] = all_colours
    header = "\n".join([
        "ply", "format binary_little_endian 1.0", "comment units metres",
        f"comment frame_id {json.dumps(detection.cloud.frame.frame_id)}",
        f"comment calibration_status {detection.cloud.calibration_status.value}",
        "comment red: seam candidate, green: start, blue: end; not confirmed weld intent",
        f"element vertex {len(points)}",
        *(f"property double {a}" for a in "xyz"),
        *(f"property uchar {c}" for c in ("red", "green", "blue")), "end_header\n",
    ])
    path.write_bytes(header.encode("ascii") + vertices.tobytes())


def evaluate(report, truth):
    """Compare a candidate report with the seams that the camera could see."""
    references = []
    for name, seam in truth["seams"].items():
        if seam["geometrically_visible"]:
            whole = [seam["endpoints_assembly_world_m"]]
            for segment in seam.get("visible_segments_assembly_world_m", whole):
                references.append((name, np.array(segment)))
    unused = list(report["candidates"])
    matches, missed = [], []
    for name, (start, end) in references:
        length = np.linalg.norm(end - start)
        axis = (end - start) / length
        best = None
        for candidate in unused:
            points = np.array([candidate["start_point_m"], candidate["end_point_m"]])
            if (points[1] - points[0]) @ axis < 0:
                points = points[::-1]
            along = (points - start) @ axis
            off_line = np.linalg.norm(points - start - along[:, None] * axis, axis=1)
            found = (points[1] - points[0]) / np.linalg.norm(points[1] - points[0])
            angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(found, axis)), found @ axis))
            overlap = (min(along[1], length) - max(along[0], 0)) / length
            if angle < 5 and off_line.max() < 0.005 and overlap > 0.5:
                if best is None or overlap > best[0]:
                    best = (overlap, candidate, {
                        "reference": name,
                        "candidate_id": candidate["candidate_id"],
                        "start_error_mm": float(np.linalg.norm(points[0] - start) * 1000),
                        "end_error_mm": float(np.linalg.norm(points[1] - end) * 1000),
                        "length_error_mm": float((candidate["length_m"] - length) * 1000),
                        "direction_error_deg": float(angle),
                        "max_distance_to_reference_line_mm": float(off_line.max() * 1000),
                    })
        if best is None:
            missed.append({"reference": name, "length_mm": float(length * 1000)})
        else:
            matches.append(best[2])
            unused.remove(best[1])
    return {
        "note": truth.get(
            "note", "Synthetic ground truth. Not evidence of physical accuracy."),
        "capture_id": report["capture_id"],
        "visible_references": len(references),
        "matches": matches,
        "missed": missed,
        "false_positives": [c["candidate_id"] for c in unused],
        "hidden_seams_not_evaluated": [
            name for name, seam in truth["seams"].items() if not seam["geometrically_visible"]
        ],
    }


def draw(path, observation, detection, colours):
    cloud = detection.cloud
    figure = plt.figure(figsize=(16, 11))
    figure.suptitle(
        f"{cloud.capture_id}: {len(detection.candidates)} seam candidate(s)   "
        f"[{cloud.source_type.value}, calibration {cloud.calibration_status.value}, "
        "weld intent not confirmed]", fontsize=13,
    )
    pose = cloud.applied_transform.parent_from_child
    pixels = [
        project((np.array([s.start_point_m, s.end_point_m]) - pose[:3, 3]) @ pose[:3, :3],
                observation.intrinsics)
        for s in detection.candidates
    ]
    axes = figure.add_subplot(2, 2, 1)
    shown = axes.imshow(observation.depth_m, cmap="viridis")
    figure.colorbar(shown, ax=axes, label="depth (m)", shrink=0.8)
    axes.set_title("Input depth with projected candidates")
    image = np.full((*observation.depth_m.shape, 3), 255, np.uint8)
    image[cloud.pixels_uv[:, 1], cloud.pixels_uv[:, 0]] = colours
    segmented = figure.add_subplot(2, 2, 2)
    segmented.imshow(image)
    segmented.set_title("Segmented surfaces (grey: support, light: unassigned)")
    for view in (axes, segmented):
        for line in pixels:
            view.plot(*line.T, "r-", lw=2)
            view.plot(*line[0], "o", color="lime", mec="k", ms=8)
            view.plot(*line[1], "o", color="blue", mec="w", ms=8)
        view.set(xlabel="u (px)", ylabel="v (px)")

    parts = [s for s in detection.segmentation.segments if not s.is_support]
    if parts:
        on_part = cloud.points_m[np.concatenate([s.point_indices for s in parts])]
        low, high = on_part.min(axis=0) - 0.03, on_part.max(axis=0) + 0.03
    else:
        low, high = cloud.points_m.min(axis=0), cloud.points_m.max(axis=0)
    near = np.flatnonzero(((cloud.points_m >= low) & (cloud.points_m <= high)).all(axis=1))
    near = np.random.default_rng(0).permutation(near)[:20000]
    points, shades = cloud.points_m[near], colours[near] / 255
    space = figure.add_subplot(2, 2, 3, projection="3d")
    space.scatter(*points.T, c=shades, s=1, alpha=0.35, linewidths=0)
    top = figure.add_subplot(2, 2, 4)
    top.scatter(points[:, 0], points[:, 1], c=shades, s=2, linewidths=0)
    captions = []
    for seam in detection.candidates:
        line = np.array([seam.start_point_m, seam.end_point_m])
        space.plot(*line.T, "r-", lw=3, zorder=10)
        top.plot(line[:, 0], line[:, 1], "r-", lw=2.5)
        for view, size in ((space, 3), (top, 2)):
            view.plot(*line[0][:size, None], "o", color="lime", mec="k", ms=8, zorder=11)
            view.plot(*line[1][:size, None], "o", color="blue", mec="w", ms=8, zorder=11)
        top.annotate(seam.candidate_id, line.mean(axis=0)[:2], xytext=(0, 8), ha="center",
                     textcoords="offset points", fontsize=9,
                     bbox=dict(boxstyle="round", fc="white", alpha=0.85))
        captions.append(
            f"{seam.candidate_id}   {seam.length_m * 1000:6.1f} mm   "
            f"start ({', '.join(f'{x:.4f}' for x in line[0])}) {seam.start_reason:12}   "
            f"end ({', '.join(f'{x:.4f}' for x in line[1])}) {seam.end_reason}"
        )
    space.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)", title="3D view, assembly_world")
    space.set_box_aspect(high - low)
    space.view_init(elev=35, azim=60)
    top.set(xlabel="X (m)", ylabel="Y (m)", title="Top view (green: start, blue: end)",
            xlim=(low[0], high[0]), ylim=(low[1], high[1]), aspect="equal")
    top.grid(alpha=0.3)
    figure.text(0.5, 0.01, "\n".join(captions) or "No seam candidate detected", ha="center",
                va="bottom", family="monospace", fontsize=10)
    figure.tight_layout(rect=(0, 0.03 + 0.017 * len(captions), 1, 1))
    figure.savefig(path, dpi=90)
    plt.close(figure)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(capture_dir, output, truth_path=None, ply=True):
    """Process one capture. Returns (candidate report or None, evaluation or None)."""
    capture_dir = Path(capture_dir).resolve()
    folder = Path(output) / capture_dir.name
    folder.mkdir(parents=True, exist_ok=True)
    # Results are large and reproducible: keep them out of Git.
    (Path(output) / ".gitignore").write_text("*\n", encoding="utf-8")
    print(f"\n=== {capture_dir.name}")
    try:
        observation = ReplayCaptureSource(capture_dir).capture()
        cloud = reconstruct(observation).world_cloud
    except CaptureError as error:
        write_json(folder / "candidates.json", {"refused": error.code.value, "candidates": []})
        print(f"  REFUSED  {error}")
        return None, None
    detection = detect_seams(cloud)
    report = detection.to_dict()
    write_json(folder / "candidates.json", report)
    colours = point_colours(detection)
    if ply:
        write_ply(cloud, folder / "reconstructed.ply")
        write_segmented_ply(folder / "segmented.ply", detection, colours)
    draw(folder / "overview.png", observation, detection, colours)

    print(f"  {len(report['segments'])} surfaces, {len(report['candidates'])} candidate(s), "
          f"detection {report['processing_time_s']:.2f} s")
    for seam in report["candidates"]:
        start, end = (", ".join(f"{x:.4f}" for x in seam[f"{k}_point_m"]) for k in ("start", "end"))
        direction = ", ".join(f"{x:.4f}" for x in seam["direction_unit"])
        print(f"  {seam['candidate_id']}  start ({start}) {seam['start_reason']}\n"
              f"            end   ({end}) {seam['end_reason']}\n"
              f"            length {seam['length_m'] * 1000:.2f} mm, direction ({direction}), "
              f"score {seam['evidence']['score']:.2f}")
    if truth_path is None:
        return report, None
    evaluation = evaluate(report, json.loads(Path(truth_path).read_text(encoding="utf-8")))
    write_json(folder / "evaluation.json", evaluation)
    for match in evaluation["matches"]:
        print("  vs truth  " + "  ".join(
            f"{key}={value:.3f}" for key, value in match.items() if isinstance(value, float)))
    print(f"  missed {len(evaluation['missed'])}, "
          f"false positives {len(evaluation['false_positives'])}")
    return report, evaluation


def main():
    parser = argparse.ArgumentParser(description="Offline weld-seam detection demonstration.")
    parser.add_argument("captures", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path,
                        help="truth file, or a directory with <capture name>.json files")
    parser.add_argument("--no-ply", action="store_true", help="skip the large PLY files")
    arguments = parser.parse_args()
    for capture in arguments.captures:
        truth = arguments.ground_truth
        if truth is not None and truth.is_dir():
            truth = truth / f"{capture.resolve().name}.json"
        run(capture, arguments.output, truth, ply=not arguments.no_ply)


if __name__ == "__main__":
    main()
