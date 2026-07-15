"""Early-stopping helper for validation-metric plateaus."""

from __future__ import annotations

from typing import Optional

__all__ = ["EarlyStopping"]


class EarlyStopping:
    """Signal when a monitored validation metric stops improving.

    The object is *callable*: pass the latest metric value each time it is
    computed and it returns whether training should stop.

    Parameters
    ----------
    patience:
        Number of successive non-improving observations tolerated before
        signalling a stop.
    min_delta:
        Minimum change required to count as an improvement.
    mode:
        ``"max"`` to stop when the metric stops increasing (e.g. accuracy),
        ``"min"`` to stop when it stops decreasing (e.g. loss).

    Attributes
    ----------
    best_value:
        Best metric value seen so far (``None`` until the first call).
    counter:
        Consecutive non-improving observations.
    should_stop:
        Sticky flag set once ``patience`` is exhausted.
    """

    def __init__(
        self, patience: int = 10, min_delta: float = 0.0001, mode: str = "max"
    ) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_value: Optional[float] = None
        self.should_stop = False

    def __call__(self, value: float) -> bool:
        """Record ``value`` and return whether training should stop."""
        if self.best_value is None:
            self.best_value = value
            return False

        if self.mode == "min":
            improved = value < (self.best_value - self.min_delta)
        else:
            improved = value > (self.best_value + self.min_delta)

        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop
