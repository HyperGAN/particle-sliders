"""Worst-first iterative branch repair along a progressive BudgetLadder."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Callable, Sequence

from .metrics import assert_finite_json
from .solver import Budget
from .v42 import BranchFitResult


@dataclass(frozen=True)
class BudgetRung:
    name: str
    budget: Budget | None
    exact_union: bool = False


@dataclass(frozen=True)
class BudgetLadder:
    rungs: tuple[BudgetRung, ...]

    def __post_init__(self) -> None:
        if not self.rungs:
            raise ValueError("BudgetLadder requires at least one rung")

    def index_of(self, name: str) -> int:
        for idx, rung in enumerate(self.rungs):
            if rung.name == name:
                return idx
        raise ValueError(f"Unknown ladder rung {name!r}; available: {[r.name for r in self.rungs]}")

    @classmethod
    def default(
        cls,
        count: int,
        *,
        rank: int = 8,
        hidden: int = 48,
        particles: int = 128,
        up_max: int | None = None,
    ) -> "BudgetLadder":
        """Standard 5-rung ladder: compact -> medium -> gentle -> high -> exact_union."""
        if count < 2:
            raise ValueError("BudgetLadder requires count >= 2")
        max_up = rank * count if up_max is None else min(rank * count, int(up_max))

        def _up(per_block: int) -> int:
            return max(1, min(max_up, per_block * count))

        p_compact = min(particles * count, 16 if count <= 4 else 32)
        p_medium = min(particles * count, 32 if count <= 4 else 48)
        p_gentle = min(particles * count, 64)
        p_high = min(particles * count, 128)

        d_compact = max(1, min(rank, rank // 2))
        d_medium = max(1, min(rank, (3 * rank) // 4))
        d_gentle = rank

        h_compact = max(4, min(hidden, hidden // 3))
        h_medium = max(8, min(hidden, hidden // 2))
        h_gentle = max(12, min(hidden, (3 * hidden) // 4))

        up_compact = _up(max(2, rank // 2 if count <= 4 else max(2, rank // 3)))
        up_medium = _up(max(3, (3 * rank) // 4 if count <= 4 else max(4, (5 * rank) // 8)))
        up_gentle = _up(max(4, (7 * rank) // 8 if count <= 4 else (3 * rank) // 4))

        return cls(
            rungs=(
                BudgetRung("compact", Budget(p_compact, h_compact, d_compact, up_compact)),
                BudgetRung("medium", Budget(p_medium, h_medium, d_medium, up_medium)),
                BudgetRung("gentle", Budget(p_gentle, h_gentle, d_gentle, up_gentle)),
                BudgetRung("high", Budget(p_high, hidden, rank, max_up)),
                BudgetRung("exact_union", Budget(particles, hidden, rank, max_up), exact_union=True),
            )
        )

    @classmethod
    def toy_under_2x(
        cls,
        count: int,
        *,
        rank: int = 8,
        hidden: int = 48,
        particles: int = 128,
    ) -> "BudgetLadder":
        """Compact ladder tuned to keep merged parameter count <= 2.0x single adapter at N=4."""
        if count < 2:
            raise ValueError("BudgetLadder requires count >= 2")
        # For N sliders with single size ~ 2*r*D + net(h), keep (N*d + up) <= 2*(2*r) when possible.
        d_lo = max(2, min(rank, max(2, (2 * rank) // count)))
        d_mid = max(d_lo, min(rank, max(3, (3 * rank) // count)))
        d_hi = max(d_mid, min(rank, max(4, (4 * rank) // count)))

        up_lo = max(rank, min(rank * count, int(round(1.4 * rank))))
        up_mid = max(up_lo, min(rank * count, int(round(1.8 * rank))))
        up_hi = max(up_mid, min(rank * count, int(round(2.2 * rank))))

        h_lo = max(8, min(hidden, hidden // 3))
        h_mid = max(h_lo, min(hidden, hidden // 2))
        h_hi = max(h_mid, min(hidden, (2 * hidden) // 3))

        p_lo = min(particles * count, max(16, 8 * count))
        p_mid = min(particles * count, max(32, 12 * count))
        p_hi = min(particles * count, max(48, 16 * count))

        return cls(
            rungs=(
                BudgetRung("compact", Budget(p_lo, h_lo, d_lo, up_lo)),
                BudgetRung("medium", Budget(p_mid, h_mid, d_mid, up_mid)),
                BudgetRung("gentle", Budget(p_hi, h_hi, d_hi, up_hi)),
            )
        )


@dataclass(frozen=True)
class RepairStep:
    step: int
    branch_index: int
    from_rung: str
    to_rung: str
    score_before: float
    score_after: float
    ensemble_before: float
    ensemble_after: float
    min_block_before: float
    min_block_after: float
    delta_params: int
    accepted: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RepairReport:
    results: list[BranchFitResult]
    trace: list[RepairStep]
    rung_indices: list[int]
    rung_counts: dict[str, int]
    initial_min_score: float
    final_min_score: float
    initial_below_floor: int
    final_below_floor: int
    repaired_branches: list[int]
    repair_steps: int
    floor_target: float
    total_params: int
    total_single_params: int
    total_summed_params: int
    size_vs_single: float
    size_vs_summed: float

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "rung_counts": dict(self.rung_counts),
            "initial_min_score": float(self.initial_min_score),
            "final_min_score": float(self.final_min_score),
            "initial_below_floor": int(self.initial_below_floor),
            "final_below_floor": int(self.final_below_floor),
            "repaired_branches": list(self.repaired_branches),
            "repair_steps": int(self.repair_steps),
            "floor_target": float(self.floor_target),
            "total_params": int(self.total_params),
            "total_single_params": int(self.total_single_params),
            "total_summed_params": int(self.total_summed_params),
            "size_vs_single": float(self.size_vs_single),
            "size_vs_summed": float(self.size_vs_summed),
            "trace": [step.to_dict() for step in self.trace],
        }
        assert_finite_json(payload)
        return payload


def _resolve_repair_cap(repair_cap: int | float | None, n_branches: int) -> int | None:
    if repair_cap is None:
        return None
    if isinstance(repair_cap, bool):
        raise ValueError("repair_cap cannot be bool")
    if isinstance(repair_cap, float):
        if not math.isfinite(repair_cap) or repair_cap < 0.0:
            raise ValueError("repair_cap fraction must be finite and >= 0")
        if repair_cap <= 1.0:
            return int(math.floor(repair_cap * n_branches + 1e-12))
        return int(round(repair_cap))
    if repair_cap < 0:
        raise ValueError("repair_cap must be >= 0")
    return int(repair_cap)


def worst_first_repair(
    branch_results: Sequence[BranchFitResult],
    refit_fn: Callable[[int, BudgetRung], BranchFitResult],
    *,
    ladder: BudgetLadder,
    floor_target: float = 0.98,
    repair_cap: int | float | None = None,
    max_repair_steps: int | None = None,
    max_size_vs_summed: float | None = None,
    max_size_vs_single: float | None = None,
    initial_rung_index: int = 0,
    branch_indices: Sequence[int] | None = None,
    metric_fn: Callable[[BranchFitResult], float] | None = None,
) -> RepairReport:
    """Iteratively upgrade the worst-retaining branch along ``ladder`` until floor/cap is hit."""
    if not branch_results:
        raise ValueError("worst_first_repair requires at least one BranchFitResult")
    if not 0 <= initial_rung_index < len(ladder.rungs):
        raise ValueError("initial_rung_index out of range for ladder")

    score_of = metric_fn if metric_fn is not None else (lambda r: float(r.worst_score))
    results = list(branch_results)
    n_branches = len(results)
    ext_indices = list(range(n_branches)) if branch_indices is None else list(branch_indices)
    if len(ext_indices) != n_branches:
        raise ValueError("branch_indices length must match branch_results length")

    rung_idx = [int(initial_rung_index)] * n_branches
    capped = [False] * n_branches
    repaired_set: set[int] = set()
    trace: list[RepairStep] = []

    max_branches = _resolve_repair_cap(repair_cap, n_branches)
    total_params = sum(int(r.param_count) for r in results)
    total_single = sum(int(r.single_param_count) for r in results)
    total_summed = sum(int(r.summed_singles_param_count) for r in results)

    initial_scores = [score_of(r) for r in results]
    initial_min = float(min(initial_scores))
    initial_below = sum(1 for s in initial_scores if s < floor_target)

    top_rung = len(ladder.rungs) - 1
    step_num = 0

    while True:
        if max_repair_steps is not None and step_num >= max_repair_steps:
            break

        # Find worst eligible branch currently below floor_target
        worst_pos: int | None = None
        worst_val = math.inf
        for pos in range(n_branches):
            if capped[pos] or rung_idx[pos] >= top_rung:
                continue
            if max_branches is not None and pos not in repaired_set and len(repaired_set) >= max_branches:
                continue
            sc = score_of(results[pos])
            if sc >= floor_target:
                continue
            if sc < worst_val - 1e-15:
                worst_val = sc
                worst_pos = pos

        if worst_pos is None:
            break

        cur_res = results[worst_pos]
        cur_rung = ladder.rungs[rung_idx[worst_pos]]
        next_rung_i = rung_idx[worst_pos] + 1
        next_rung = ladder.rungs[next_rung_i]

        candidate = refit_fn(ext_indices[worst_pos], next_rung)
        delta_params = int(candidate.param_count) - int(cur_res.param_count)
        new_total_params = total_params + delta_params
        new_score = score_of(candidate)

        size_ok = True
        reason = "upgraded"
        if max_size_vs_summed is not None and total_summed > 0:
            if new_total_params / total_summed > max_size_vs_summed + 1e-12:
                size_ok = False
                reason = "max_size_vs_summed_exceeded"
        if size_ok and max_size_vs_single is not None and total_single > 0:
            if new_total_params / total_single > max_size_vs_single + 1e-12:
                size_ok = False
                reason = "max_size_vs_single_exceeded"

        step_num += 1
        if not size_ok:
            capped[worst_pos] = True
            trace.append(
                RepairStep(
                    step=step_num,
                    branch_index=ext_indices[worst_pos],
                    from_rung=cur_rung.name,
                    to_rung=next_rung.name,
                    score_before=worst_val,
                    score_after=new_score,
                    ensemble_before=float(cur_res.ensemble_retention),
                    ensemble_after=float(candidate.ensemble_retention),
                    min_block_before=float(cur_res.min_block_retention),
                    min_block_after=float(candidate.min_block_retention),
                    delta_params=delta_params,
                    accepted=False,
                    reason=reason,
                )
            )
            continue

        # Advance rung index even if this intermediate rung didn't improve so the next
        # iteration can climb to a higher rung (e.g. exact_union), while only replacing
        # the stored branch when score improves (monotone non-regression).
        rung_idx[worst_pos] = next_rung_i
        repaired_set.add(worst_pos)
        accepted = new_score >= worst_val - 1e-12 or next_rung.exact_union
        if accepted:
            results[worst_pos] = candidate
            total_params = new_total_params
        else:
            reason = "no_improvement_kept_previous"

        trace.append(
            RepairStep(
                step=step_num,
                branch_index=ext_indices[worst_pos],
                from_rung=cur_rung.name,
                to_rung=next_rung.name,
                score_before=worst_val,
                score_after=new_score,
                ensemble_before=float(cur_res.ensemble_retention),
                ensemble_after=float(candidate.ensemble_retention),
                min_block_before=float(cur_res.min_block_retention),
                min_block_after=float(candidate.min_block_retention),
                delta_params=delta_params if accepted else 0,
                accepted=accepted,
                reason=reason,
            )
        )

    final_scores = [score_of(r) for r in results]
    rung_counts: dict[str, int] = {r.name: 0 for r in ladder.rungs}
    for res in results:
        rung_counts[res.rung_name] = rung_counts.get(res.rung_name, 0) + 1

    return RepairReport(
        results=results,
        trace=trace,
        rung_indices=rung_idx,
        rung_counts=rung_counts,
        initial_min_score=initial_min,
        final_min_score=float(min(final_scores)),
        initial_below_floor=initial_below,
        final_below_floor=sum(1 for s in final_scores if s < floor_target),
        repaired_branches=sorted(ext_indices[pos] for pos in repaired_set),
        repair_steps=len(trace),
        floor_target=float(floor_target),
        total_params=total_params,
        total_single_params=total_single,
        total_summed_params=total_summed,
        size_vs_single=float(total_params / max(total_single, 1)),
        size_vs_summed=float(total_params / max(total_summed, 1)),
    )
