"""Batch policy for admitting teachers from measured intended-effect scores."""

import os


class TeacherAdmission:
    def __init__(self, minimum, saved=None):
        batch_size = int(os.environ.get("SLIDERS_VIBE_TEACHER_BATCH_SIZE", "8"))
        if batch_size < 1:
            raise ValueError("Teacher admission batch size must be positive")
        self.state = saved if saved is not None else {
            "batch_size": batch_size,
            "minimum_score": round(minimum * 100),
            "attempts": 0,
            "admitted": 0,
            "changes": [],
        }

    @property
    def minimum(self):
        return self.state["minimum_score"] / 100

    @property
    def remaining(self):
        return self.state["batch_size"] - self.state["attempts"]

    def measure(self, admitted, attempt_number):
        """Record a measured attempt. Return true when earlier scores can be reconsidered."""
        state = self.state
        state["attempts"] += 1
        state["admitted"] += bool(admitted)
        if state["attempts"] < state["batch_size"]:
            return False
        relaxed = state["admitted"] == 0 and self.relax(attempt_number)
        state.update(attempts=0, admitted=0)
        return relaxed

    def relax(self, attempt_number):
        """Lower the effect cutoff one step, leaving the measured batch intact."""
        previous = self.state["minimum_score"]
        if previous == 0:
            return False
        current = max(0, previous - 5)
        self.state["minimum_score"] = current
        self.state["changes"].append({"after": attempt_number, "previous": previous, "current": current})
        return True
