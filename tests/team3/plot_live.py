#!/usr/bin/env python3
"""
Team 3 — Live 3-Panel Welding Anomaly & SHAP Visualization.

Streams mock CellState windows through build_models() / run_window() and renders:
  1. Current (A) with red anomaly markers & defect labels
  2. Voltage (V) with aligned red anomaly markers
  3. Quality Score (0-1) with top SHAP contributing feature annotations
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

TEAM3_DIR = Path(__file__).resolve().parent
REPO_ROOT = TEAM3_DIR.parent.parent
for path in (str(TEAM3_DIR), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from pipeline_demo import build_models  # noqa: E402
from ros2_node import load_filtered_records, process_json_payload  # noqa: E402


def _normalize_quality(raw_score: float) -> float:
    score = float(raw_score)
    if score > 1.0:
        score = score / 100.0
    return max(0.0, min(1.0, score))


def _style_axes(ax, ylabel: str) -> None:
    ax.set_facecolor("#1e293b")
    ax.grid(True, linestyle="--", linewidth=0.6, color="#334155", alpha=0.85)
    ax.set_ylabel(ylabel, color="#e2e8f0", fontsize=10, fontweight="bold")
    ax.tick_params(colors="#cbd5e1", labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#475569")


def run_plot(
    stream_filter: str = "live",
    max_windows: int = 15,
    interval_ms: int = 150,
    save_path: Optional[str] = None,
) -> None:
    import matplotlib

    if save_path:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    detector, classifier = build_models()
    records = load_filtered_records(stream_filter, max_windows=max_windows)
    if not records:
        print("No mock windows matched the selected filter.", file=sys.stderr)
        return

    interactive = save_path is None
    if interactive:
        plt.ion()

    fig, (ax_i, ax_v, ax_q) = plt.subplots(
        3,
        1,
        sharex=True,
        figsize=(12, 8.5),
        facecolor="#0f172a",
        gridspec_kw={"height_ratios": [1.0, 1.0, 1.15], "hspace": 0.16},
    )
    fig.suptitle(
        "Team 3 — VENTEK Live Welding Anomaly Detection",
        color="#f8fafc",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )

    xs: List[int] = []
    seq_labels: List[int] = []
    i_vals: List[float] = []
    v_vals: List[float] = []
    q_vals: List[float] = []
    anom_x: List[int] = []
    anom_i: List[float] = []
    anom_v: List[float] = []
    anom_q: List[float] = []
    anom_defects: List[str] = []
    anom_shaps: List[str] = []

    def _redraw(current_callout: str = "") -> None:
        for ax in (ax_i, ax_v, ax_q):
            ax.clear()

        _style_axes(ax_i, "Current (A)")
        _style_axes(ax_v, "Voltage (V)")
        _style_axes(ax_q, "Quality Score (0–1)")

        # Panel 1: Current
        ax_i.plot(xs, i_vals, color="#38bdf8", linewidth=2.0, label="I_mean (A)")
        if anom_x:
            ax_i.scatter(anom_x, anom_i, color="#ef4444", s=65, zorder=5, edgecolors="#fecaca", linewidths=1.0, label="Anomaly / Defect")
            for idx, (x, y, lbl) in enumerate(zip(anom_x, anom_i, anom_defects)):
                ax_i.annotate(
                    lbl,
                    (x, y),
                    textcoords="offset points",
                    xytext=(0, 9),
                    ha="center",
                    fontsize=7.5,
                    fontweight="bold",
                    color="#fca5a5",
                )
        ax_i.legend(loc="upper left", facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5)
        ax_i.margins(y=0.22)

        # Panel 2: Voltage
        ax_v.plot(xs, v_vals, color="#fbbf24", linewidth=2.0, label="V_mean (V)")
        if anom_x:
            ax_v.scatter(anom_x, anom_v, color="#ef4444", s=65, zorder=5, edgecolors="#fecaca", linewidths=1.0, label="Anomaly / Defect")
        ax_v.legend(loc="upper left", facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5)
        ax_v.margins(y=0.22)

        # Panel 3: Quality Score & Top SHAP Feature
        ax_q.plot(xs, q_vals, color="#34d399", linewidth=2.0, label="Quality Score (0–1)")
        ax_q.set_ylim(-0.08, 1.18)
        if anom_x:
            ax_q.scatter(anom_x, anom_q, color="#ef4444", s=65, zorder=5, edgecolors="#fecaca", linewidths=1.0, label="Flagged Window")
            for idx, (x, y, shap_lbl) in enumerate(zip(anom_x, anom_q, anom_shaps)):
                y_off = 16 if idx % 2 == 0 else 44
                ax_q.annotate(
                    shap_lbl,
                    (x, y),
                    textcoords="offset points",
                    xytext=(0, y_off),
                    ha="center",
                    fontsize=7.0,
                    color="#fde68a",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="#0f172a", edgecolor="#ef4444", alpha=0.9),
                )
        if current_callout:
            ax_q.text(
                0.99,
                0.08,
                current_callout,
                transform=ax_q.transAxes,
                ha="right",
                va="bottom",
                fontsize=8,
                color="#f8fafc",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f172a", edgecolor="#38bdf8", alpha=0.9),
            )
        ax_q.legend(loc="upper left", facecolor="#0f172a", edgecolor="#475569", labelcolor="#f8fafc", fontsize=8.5)

        ax_q.set_xlabel("Window Index (sequence_id)", color="#e2e8f0", fontsize=10, fontweight="bold")
        if xs:
            ax_q.set_xticks(xs)
            ax_q.set_xticklabels([f"{i}\n(s{s})" for i, s in zip(xs, seq_labels)], fontsize=7.5, color="#cbd5e1")

    latest_callout = ""
    try:
        for idx, record in enumerate(records):
            if interactive and not plt.fignum_exists(fig.number):
                break
            payload = dict(record)
            payload.pop("label", None)
            result = process_json_payload(json.dumps(payload), detector, classifier)
            if result is None:
                continue
            feedback, _ = result

            i_mean = float(feedback.features.get("current_mean", 0.0))
            v_mean = float(feedback.features.get("voltage_mean", 0.0))
            q_score = _normalize_quality(feedback.supervisory_team1.get("quality_score", 1.0))
            defect = str(feedback.predictions.get("defect_classification", "GOOD"))
            is_flagged = bool(feedback.advisory_team4.get("anomaly_flag") or defect != "GOOD")

            xs.append(idx)
            seq_labels.append(feedback.seq)
            i_vals.append(i_mean)
            v_vals.append(v_mean)
            q_vals.append(q_score)

            if is_flagged:
                explain = feedback.supervisory_team1.get("explainability", {})
                top_feat = explain.get("primary_contributing_feature", "unknown")
                shap_val = float(explain.get("shap_importance_score", 0.0))
                anom_x.append(idx)
                anom_i.append(i_mean)
                anom_v.append(v_mean)
                anom_q.append(q_score)
                anom_defects.append(defect)
                anom_shaps.append(f"{top_feat}\n({shap_val:.2f})")
                latest_callout = f"Latest Alert seq={feedback.seq}: {defect} | SHAP: {top_feat} ({shap_val:.2f})"

            if interactive:
                _redraw(latest_callout)
                fig.canvas.draw_idle()
                plt.pause(max(interval_ms, 1) / 1000.0)

        if not interactive:
            _redraw(latest_callout)
            out_file = Path(save_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out_file, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
            print(f"Saved plot to {out_file} ({len(xs)} windows, {len(anom_x)} flagged)")
            plt.close(fig)
        elif plt.fignum_exists(fig.number):
            plt.ioff()
            plt.show()
    except KeyboardInterrupt:
        plt.close("all")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--filter", dest="stream_filter", choices=("live", "good", "bad"), default="live")
    parser.add_argument("--max-windows", type=int, default=15)
    parser.add_argument("--interval-ms", type=int, default=150)
    parser.add_argument("--save", dest="save_path", default=None, help="Save static PNG snapshot (headless Agg)")
    args = parser.parse_args()

    run_plot(
        stream_filter=args.stream_filter,
        max_windows=args.max_windows,
        interval_ms=args.interval_ms,
        save_path=args.save_path,
    )


if __name__ == "__main__":
    main()
