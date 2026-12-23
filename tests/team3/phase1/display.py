#!/usr/bin/env python3
"""Color-coded terminal dashboard for Team 3 ProcessFeedback frames."""

from __future__ import annotations

import json
import math
from typing import Iterable, List, Optional

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.text import Text

    _RICH_AVAILABLE = True
    _CONSOLE = Console()
except ImportError:
    _RICH_AVAILABLE = False
    _CONSOLE = None

try:
    from .schemas import ProcessFeedback
except ImportError:
    from schemas import ProcessFeedback

ANSI_GREEN = "\033[92m"
ANSI_RED = "\033[91m"
ANSI_YELLOW = "\033[93m"
ANSI_CYAN = "\033[96m"
ANSI_BOLD = "\033[1m"
ANSI_RESET = "\033[0m"


def _format_window_summary(feedback: ProcessFeedback, latency_ms: float) -> tuple[bool, str, Optional[dict]]:
    is_anomaly = bool(
        feedback.advisory_team4.get("anomaly_flag")
        or feedback.predictions.get("defect_classification") != "GOOD"
    )
    i_mean = float(feedback.features.get("current_mean", 0.0))
    v_mean = float(feedback.features.get("voltage_mean", 0.0))
    if_status = feedback.anomaly.get("status", "UNKNOWN")
    if_score = float(feedback.anomaly.get("score", 0.0))
    defect = feedback.predictions.get("defect_classification", "UNKNOWN")
    conf = float(feedback.predictions.get("confidence", 0.0))
    lat_tag = "OK" if latency_ms <= 10.0 else "SLOW"

    line = (
        f"[{'ANOMALY' if is_anomaly else 'NORMAL '}] "
        f"seq={feedback.seq:03d} | "
        f"I_mean={i_mean:6.2f}A V_mean={v_mean:5.2f}V | "
        f"IF={if_status} ({if_score:+.3f}) | "
        f"LGBM={defect:<12} ({conf*100:5.1f}%) | "
        f"lat={latency_ms:5.2f}ms [{lat_tag}]"
    )

    detail: Optional[dict] = None
    if is_anomaly:
        explain = feedback.supervisory_team1.get("explainability", {})
        detail = {
            "seq": feedback.seq,
            "defect_classification": defect,
            "recommended_action": feedback.advisory_team4.get("recommended_action"),
            "root_cause": feedback.advisory_team4.get("root_cause"),
            "suggested_trims": feedback.advisory_team4.get("suggested_trims"),
            "path_deviation_vector_m": feedback.path_deviation_vector,
            "primary_contributing_feature": explain.get("primary_contributing_feature"),
            "shap_importance_score": explain.get("shap_importance_score"),
        }
    return is_anomaly, line, detail


def render_feedback(
    feedback: ProcessFeedback,
    latency_ms: Optional[float] = None,
    quiet: bool = False,
) -> None:
    """Render a single ProcessFeedback frame in green (normal) or red (anomaly)."""
    if quiet:
        return

    lat = (
        float(latency_ms)
        if latency_ms is not None
        else float(feedback.anomaly.get("inference_latency_ms", 0.0))
    )
    is_anomaly, line, detail = _format_window_summary(feedback, lat)

    if _RICH_AVAILABLE and _CONSOLE is not None:
        style = "bold red" if is_anomaly else "green"
        _CONSOLE.print(Text(line, style=style))
        if detail is not None:
            _CONSOLE.print(
                Panel(
                    json.dumps(detail, indent=2),
                    title=f"Team 3 Advisory Highlight (seq={feedback.seq})",
                    border_style="red",
                )
            )
    else:
        color = ANSI_RED if is_anomaly else ANSI_GREEN
        print(f"{color}{line}{ANSI_RESET}")
        if detail is not None:
            print(f"{ANSI_YELLOW}{json.dumps(detail, indent=2)}{ANSI_RESET}")


def compute_latency_stats(latencies_ms: Iterable[float], threshold_ms: float = 10.0) -> dict:
    """Compute min, avg, max, p95, and threshold pass count for latencies in ms."""
    values: List[float] = sorted(float(x) for x in latencies_ms)
    if not values:
        return {
            "count": 0,
            "min_ms": 0.0,
            "avg_ms": 0.0,
            "max_ms": 0.0,
            "p95_ms": 0.0,
            "within_threshold": 0,
            "threshold_ms": threshold_ms,
        }
    p95_idx = max(0, min(len(values) - 1, math.ceil(0.95 * len(values)) - 1))
    return {
        "count": len(values),
        "min_ms": values[0],
        "avg_ms": sum(values) / len(values),
        "max_ms": values[-1],
        "p95_ms": values[p95_idx],
        "within_threshold": sum(1 for v in values if v <= threshold_ms),
        "threshold_ms": threshold_ms,
    }


def render_latency_summary(
    latencies_ms: Iterable[float],
    threshold_ms: float = 10.0,
    quiet: bool = False,
) -> dict:
    """Print and return rolling latency summary statistics."""
    stats = compute_latency_stats(latencies_ms, threshold_ms=threshold_ms)
    if not quiet:
        summary = (
            f"Latency Summary (n={stats['count']}): "
            f"min={stats['min_ms']:.2f}ms | avg={stats['avg_ms']:.2f}ms | "
            f"p95={stats['p95_ms']:.2f}ms | max={stats['max_ms']:.2f}ms | "
            f"<={stats['threshold_ms']:.1f}ms: {stats['within_threshold']}/{stats['count']}"
        )
        if _RICH_AVAILABLE and _CONSOLE is not None:
            _CONSOLE.print(Panel(summary, title="Team 3 Inference Performance", border_style="cyan"))
        else:
            print(f"{ANSI_CYAN}{ANSI_BOLD}{summary}{ANSI_RESET}")
    return stats
