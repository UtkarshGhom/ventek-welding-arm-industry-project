"""Observation sources. None of them falls back to the synthetic scene mock."""

from .base import CaptureSource
from .replay import ReplayCaptureSource

__all__ = ["CaptureSource", "ReplayCaptureSource"]
