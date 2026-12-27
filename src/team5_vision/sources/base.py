"""Interface shared by replay and, later, live capture sources."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..observation import DepthObservation


class CaptureSource(ABC):
    @abstractmethod
    def capture(self) -> DepthObservation:
        """Return one validated observation or raise ``CaptureError``.

        Implementations must not return partial, default or mock data on failure.
        """
