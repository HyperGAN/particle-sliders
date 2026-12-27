"""Deterministic music teacher decisions from scored songs, without rendering or judging."""

from . import digest
from .teacher_admission import TeacherAdmission

POLICY = "paced-music-effect-v1"


def best_treatment(row):
    # The listener only compares intact, positive-gain pairs. Relaxing effect
    # must never promote an unmeasured version or a failed comparison.
    eligible = (
        item
        for item in row["treatments"]
        if item["match"]
        and min(item["match"]["scores"].values()) >= 0.6
    )
    return max(eligible, key=lambda item: item["reading"]["scores"]["effect"], default=None)


class MusicTeachers:
    def __init__(self, spec):
        self.goal = spec["teachers"]
        self.admission = TeacherAdmission(spec["minimum"])
        self.attempts = []
        self.candidates = {}
        self.admitted = {}
        self.schedule = None
        self.last_admission = 0

    @property
    def full(self):
        return len(self.admitted) >= self.goal

    @property
    def misses(self):
        return len(self.attempts) - self.last_admission

    def journal(self, miss_limit=None):
        data = {
            "attempts": self.attempts,
            "admission": self.admission.state,
            "admitted": list(self.admitted),
        }
        if self.schedule is not None:
            data["schedule"] = self.schedule
        if miss_limit is not None:
            data["miss_window"] = {"limit": miss_limit, "misses": self.misses}
        return data

    def start_schedule(self, review_after):
        """Bind the new rule to the original decisions without changing paid request keys."""
        schedule = {"policy": POLICY, "review_after": review_after, "legacy_attempts": len(self.attempts)}
        if self.attempts:
            schedule.update(
                legacy_search_sha256=digest(self.journal()),
                legacy_admitted=len(self.admitted),
                legacy_cutoff=self.admission.state["minimum_score"],
            )
        self.schedule = schedule
        if self.attempts:
            self.review()

    def admit(self, key):
        if key in self.admitted or key not in self.candidates:
            return False
        pair = self.candidates[key]
        if pair["winner"]["reading"]["scores"]["effect"] < self.admission.minimum:
            return False
        self.admitted[key] = pair
        # A review can qualify an earlier song. Count progress when the
        # pair entered the set, even if its recording is much older.
        self.last_admission = len(self.attempts)
        return True

    def reconsider(self):
        for key in self.candidates:
            self.admit(key)

    def measure(self, row):
        if self.full:
            raise ValueError("Saved music search continued after filling the training set")
        self.attempts.append(row)
        key = row["case"]["id"]
        # The highest effect among valid comparisons wins at every cutoff.
        winner = best_treatment(row)
        if winner is not None:
            self.candidates[key] = {"case": row["case"], "neutral": row["neutral"], "winner": winner}
        if self.admission.measure(self.admit(key), len(self.attempts)):
            self.reconsider()
        if self.schedule is not None:
            self.review()

    def review(self):
        """Allow partial batches at the old limit and slow but nonzero yield between reviews."""
        if self.full or self.admission.minimum == 0:
            return
        number = len(self.attempts)
        target = self.schedule["review_after"]
        batch_end = self.admission.state["attempts"] == 0
        behind = len(self.admitted) * target < self.goal * number
        # A legacy search might have stopped past the current review point.
        due = number == target or (number == self.schedule["legacy_attempts"] and number > target)
        changes = self.admission.state["changes"]
        already_relaxed = changes and changes[-1]["after"] == number
        if (due or (batch_end and behind)) and not already_relaxed:
            self.admission.relax(number)
            self.reconsider()
        # Once the review point is reached, exhaust usable saved comparisons
        # before paying for more songs. Stop at the highest sufficient cutoff.
        if number >= target and len(self.candidates) >= self.goal:
            while not self.full and self.admission.relax(number):
                self.reconsider()
