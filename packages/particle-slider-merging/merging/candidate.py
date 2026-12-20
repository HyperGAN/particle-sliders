"""Canonical Procedure v4.3/v4.2 candidates and killed-family guardrails for climb iterations."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import torch
from torch import nn

from particle_slider_merging.fp8 import (
    VALID_SCALED_MODES,
    roundtrip_branch_scaled_fp8,
)
from particle_slider_merging.repair import (
    BudgetLadder,
    BudgetRung,
    RepairReport,
    worst_first_repair,
)
from particle_slider_merging.solver import Budget
from particle_slider_merging.v42 import (
    KILLED_FAMILIES,
    BranchFitResult,
    KilledFamilyError,
    V42Config,
    build_attention_codebook,
    build_multibranch_codebook,
    fit_branch_v42,
    fit_branch_v42_from_x,
)
from particle_slider_merging.v43 import (
    V43Config,
    fit_branch_v43,
    fit_branch_v43_from_x,
    fp8_guarded_repair_score_v43,
    roundtrip_branch_v43,
)

V42_PROCEDURE_VERSION = "v4.2"
PROCEDURE_VERSION = "v4.3"
VALID_CANDIDATE_FP8_MODES = VALID_SCALED_MODES | frozenset({"v43_gated"})

_KILLED_METHOD_ALIASES: dict[str, str] = {
    "weight_averaging": "weight_averaging",
    "weight_avg": "weight_averaging",
    "naive_avg": "weight_averaging",
    "naive_averaging": "weight_averaging",
    "perm_avg": "weight_averaging",
    "permutation_avg": "weight_averaging",
    "ties": "weight_averaging",
    "dare": "weight_averaging",
    "fisher": "weight_averaging",
    "regmean": "weight_averaging",
    "global_only": "global_only_mirage_refit",
    "global_only_mirage": "global_only_mirage_refit",
    "global_only_mirage_refit": "global_only_mirage_refit",
    "mirage": "global_only_mirage_refit",
    "shared_wd": "shared_wd_basis",
    "shared_wd_basis": "shared_wd_basis",
    "weighted_refit": "weighted_refit",
    "extended_affine": "extended_affine_refit",
    "extended_affine_refit": "extended_affine_refit",
    "plain_ls": "plain_ls_refit",
    "plain_ls_refit": "plain_ls_refit",
    "vector_alpha": "vector_alpha",
    "unscaled_fp8": "unscaled_fp8",
}


def assert_not_killed(method_name: str, *, config: Any | None = None) -> None:
    """Reject any killed family by name or configuration."""
    normalized = str(method_name).strip().lower().replace("-", "_")
    if normalized in _KILLED_METHOD_ALIASES:
        fam = _KILLED_METHOD_ALIASES[normalized]
        raise KilledFamilyError(fam, KILLED_FAMILIES[fam])
    if isinstance(config, CandidateConfig):
        config.validate()
    elif isinstance(config, V43Config):
        config.validate()
    elif isinstance(config, V42Config):
        if config.allow_killed_controls:
            raise KilledFamilyError(
                "killed_control_in_candidate",
                "Candidate configurations cannot enable allow_killed_controls=True.",
            )
        config.validate()


@dataclass(frozen=True)
class CandidateConfig:
    name: str = PROCEDURE_VERSION
    v42: V42Config = field(default_factory=V42Config)
    v43: V43Config | None = None
    profile: str = "compact"
    enable_repair: bool = True
    floor_target: float = 0.98
    repair_cap: int | float | None = None
    max_repair_steps: int | None = None
    max_size_vs_summed: float | None = None
    max_size_vs_single: float | None = None
    enable_fp8: bool = False
    fp8_mode: str = "per_row"
    fp8_min_elements: int = 64
    fp8_group_size: int = 32
    fp8_repair_floor: float = 0.955
    enable_fp8_repair_guard: bool = True

    def resolved_v43_config(self) -> V43Config:
        return self.v43 if self.v43 is not None else V43Config(v42=self.v42)

    def validate(self) -> None:
        assert_not_killed(self.name)
        if self.v42.allow_killed_controls:
            raise KilledFamilyError(
                "killed_control_in_candidate",
                "Production CandidateConfig forbids v42.allow_killed_controls=True.",
            )
        self.v42.validate()
        if self.v43 is not None:
            self.v43.validate()
        if self.enable_fp8:
            if self.fp8_mode in ("unscaled", "unscaled_control"):
                raise KilledFamilyError("unscaled_fp8", KILLED_FAMILIES["unscaled_fp8"])
            if self.fp8_mode not in VALID_CANDIDATE_FP8_MODES:
                raise ValueError(
                    f"Unsupported fp8_mode={self.fp8_mode!r}; expected {sorted(VALID_CANDIDATE_FP8_MODES)}"
                )
        if not 0.0 <= self.floor_target <= 1.0:
            raise ValueError("floor_target must lie in [0, 1]")
        if self.fp8_group_size < 1:
            raise ValueError("fp8_group_size must be >= 1")
        if not 0.0 <= self.fp8_repair_floor <= 1.0:
            raise ValueError("fp8_repair_floor must lie in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class V42Candidate:
    """Canonical Procedure v4.2 candidate wrapping anchored ridge, repair, and scaled FP8."""

    procedure_version = V42_PROCEDURE_VERSION

    def __init__(self, config: CandidateConfig | None = None) -> None:
        self.config = CandidateConfig() if config is None else config
        self.config.validate()

    def to_metadata(self) -> dict[str, Any]:
        return {
            "procedure_version": self.procedure_version,
            "candidate": self.config.to_dict(),
            "killed_families": sorted(KILLED_FAMILIES.keys()),
        }

    def _default_ladder(self, sources: Sequence[nn.Module], clouds: Sequence[torch.Tensor]) -> BudgetLadder:
        rank = int(sources[0].down.weight.shape[0])
        d_out = int(sources[0].up.weight.shape[0])
        first_lin = next(layer for layer in sources[0].routed.net if isinstance(layer, nn.Linear))
        hidden = int(first_lin.out_features)
        particles = max(int(c.shape[0]) for c in clouds)
        return BudgetLadder.default(
            len(sources),
            rank=rank,
            hidden=hidden,
            particles=particles,
            up_max=d_out,
        )

    def _resolve_initial_rung(
        self,
        ladder: BudgetLadder,
        budget: Budget | None,
    ) -> tuple[int, BudgetRung]:
        if budget is not None:
            return 0, BudgetRung("custom", budget, exact_union=False)
        idx = ladder.index_of(self.config.profile)
        return idx, ladder.rungs[idx]

    def _apply_optional_fp8(
        self,
        result: BranchFitResult,
    ) -> tuple[BranchFitResult, dict[str, Any] | None]:
        if not self.config.enable_fp8:
            return result, None
        restored, payload = roundtrip_branch_scaled_fp8(
            result.branch,
            mode=self.config.fp8_mode,
            min_elements=self.config.fp8_min_elements,
            allow_unscaled_control=False,
        )
        result.branch = restored
        return result, payload.stats.to_dict()

    def merge_branch(
        self,
        sources: Sequence[nn.Module],
        clouds: Sequence[torch.Tensor],
        weights: Sequence[float] | None,
        down_inputs: Sequence[torch.Tensor],
        *,
        held_down_inputs: Sequence[torch.Tensor] | None = None,
        codebook: torch.Tensor | None = None,
        budget: Budget | None = None,
        ladder: BudgetLadder | None = None,
    ) -> BranchFitResult:
        """Fit a single merged branch with optional repair and scaled FP8 round-trip."""
        active_ladder = self._default_ladder(sources, clouds) if ladder is None else ladder
        init_idx, init_rung = self._resolve_initial_rung(active_ladder, budget)
        w_list = [1.0] * len(sources) if weights is None else [float(w) for w in weights]

        def _fit_for_rung(rung: BudgetRung) -> BranchFitResult:
            rung_book = codebook
            if rung_book is None and not rung.exact_union and rung.budget is not None:
                rung_book = build_attention_codebook(
                    sources,
                    clouds,
                    down_inputs,
                    rung.budget.particles,
                    normalize_mass=self.config.v42.normalize_attention_mass,
                )
            return fit_branch_v42(
                sources,
                down_inputs,
                None,
                clouds=clouds,
                weights=w_list,
                codebook=rung_book,
                budget=rung.budget if rung.budget is not None else Budget.for_count(len(sources), "gentle"),
                held_down_inputs=held_down_inputs,
                config=self.config.v42,
                rung_name=rung.name,
                exact_union=rung.exact_union,
            )

        res = _fit_for_rung(init_rung)
        if self.config.enable_repair and budget is None and res.worst_score < self.config.floor_target:
            report = worst_first_repair(
                [res],
                lambda _idx, rung: _fit_for_rung(rung),
                ladder=active_ladder,
                floor_target=self.config.floor_target,
                repair_cap=self.config.repair_cap,
                max_repair_steps=self.config.max_repair_steps,
                max_size_vs_summed=self.config.max_size_vs_summed,
                max_size_vs_single=self.config.max_size_vs_single,
                initial_rung_index=init_idx,
            )
            res = report.results[0]

        res, _ = self._apply_optional_fp8(res)
        return res

    def merge_branch_from_x(
        self,
        sources: Sequence[nn.Module],
        clouds: Sequence[torch.Tensor],
        weights: Sequence[float] | None,
        x_train: torch.Tensor,
        *,
        x_held: torch.Tensor | None = None,
        codebook: torch.Tensor | None = None,
        budget: Budget | None = None,
        ladder: BudgetLadder | None = None,
    ) -> BranchFitResult:
        """Fit a single merged branch from raw activations x_train / x_held."""
        x_tr = x_train.detach().float()
        train_downs = [src.down(x_tr) for src in sources]
        held_downs = None if x_held is None else [src.down(x_held.detach().float()) for src in sources]
        return self.merge_branch(
            sources,
            clouds,
            weights,
            train_downs,
            held_down_inputs=held_downs,
            codebook=codebook,
            budget=budget,
            ladder=ladder,
        )

    def merge_branches(
        self,
        branch_sources: Sequence[Sequence[nn.Module]],
        clouds: Sequence[torch.Tensor],
        weights: Sequence[float] | None,
        train_downs: Sequence[Sequence[torch.Tensor]],
        *,
        held_downs: Sequence[Sequence[torch.Tensor]] | None = None,
        codebook: torch.Tensor | None = None,
        ladder: BudgetLadder | None = None,
        branch_indices: Sequence[int] | None = None,
    ) -> tuple[RepairReport, dict[str, Any]]:
        """Fit a full multi-branch adapter (e.g. 224 Anima branches) with worst-first repair + optional FP8."""
        if not branch_sources or len(branch_sources) != len(train_downs):
            raise ValueError("branch_sources and train_downs must be non-empty and equal length")
        n_branches = len(branch_sources)
        ext_indices = list(range(n_branches)) if branch_indices is None else list(branch_indices)
        pos_by_ext = {ext: pos for pos, ext in enumerate(ext_indices)}
        active_ladder = self._default_ladder(branch_sources[0], clouds) if ladder is None else ladder
        init_idx, init_rung = self._resolve_initial_rung(active_ladder, None)
        w_list = [1.0] * len(clouds) if weights is None else [float(w) for w in weights]

        # Cache shared multi-branch codebooks per particle count to avoid redundant clustering.
        codebook_cache: dict[int, torch.Tensor] = {}

        def _get_codebook(rung: BudgetRung) -> torch.Tensor | None:
            if rung.exact_union:
                return None
            if codebook is not None and rung.name == init_rung.name:
                return codebook
            assert rung.budget is not None
            k_p = int(rung.budget.particles)
            if k_p not in codebook_cache:
                codebook_cache[k_p] = build_multibranch_codebook(
                    branch_sources,
                    clouds,
                    train_downs,
                    k_p,
                    normalize_mass=self.config.v42.normalize_attention_mass,
                )
            return codebook_cache[k_p]

        def _fit_pos(pos: int, rung: BudgetRung) -> BranchFitResult:
            held_b = None if held_downs is None else held_downs[pos]
            return fit_branch_v42(
                branch_sources[pos],
                train_downs[pos],
                None,
                clouds=clouds,
                weights=w_list,
                codebook=_get_codebook(rung),
                budget=rung.budget if rung.budget is not None else Budget.for_count(len(clouds), "gentle"),
                held_down_inputs=held_b,
                config=self.config.v42,
                rung_name=rung.name,
                exact_union=rung.exact_union,
            )

        initial_results = [_fit_pos(pos, init_rung) for pos in range(n_branches)]

        if self.config.enable_repair:
            report = worst_first_repair(
                initial_results,
                lambda ext_idx, rung: _fit_pos(pos_by_ext[ext_idx], rung),
                ladder=active_ladder,
                floor_target=self.config.floor_target,
                repair_cap=self.config.repair_cap,
                max_repair_steps=self.config.max_repair_steps,
                max_size_vs_summed=self.config.max_size_vs_summed,
                max_size_vs_single=self.config.max_size_vs_single,
                initial_rung_index=init_idx,
                branch_indices=ext_indices,
            )
        else:
            rung_counts = {r.name: 0 for r in active_ladder.rungs}
            rung_counts[init_rung.name] = n_branches
            scores = [float(r.worst_score) for r in initial_results]
            tot_p = sum(int(r.param_count) for r in initial_results)
            tot_s = sum(int(r.single_param_count) for r in initial_results)
            tot_sum = sum(int(r.summed_singles_param_count) for r in initial_results)
            report = RepairReport(
                results=initial_results,
                trace=[],
                rung_indices=[init_idx] * n_branches,
                rung_counts=rung_counts,
                initial_min_score=float(min(scores)),
                final_min_score=float(min(scores)),
                initial_below_floor=sum(1 for s in scores if s < self.config.floor_target),
                final_below_floor=sum(1 for s in scores if s < self.config.floor_target),
                repaired_branches=[],
                repair_steps=0,
                floor_target=self.config.floor_target,
                total_params=tot_p,
                total_single_params=tot_s,
                total_summed_params=tot_sum,
                size_vs_single=float(tot_p / max(tot_s, 1)),
                size_vs_summed=float(tot_p / max(tot_sum, 1)),
            )

        fp8_summary: dict[str, Any] | None = None
        if self.config.enable_fp8:
            total_raw_fp32 = 0
            total_raw_fp16 = 0
            total_comp = 0
            max_abs = 0.0
            rel_errs: list[float] = []
            for res in report.results:
                _, stats = self._apply_optional_fp8(res)
                assert stats is not None
                total_raw_fp32 += int(stats["raw_fp32_bytes"])
                total_raw_fp16 += int(stats["raw_fp16_bytes"])
                total_comp += int(stats["compressed_bytes"])
                max_abs = max(max_abs, float(stats["max_abs_err"]))
                rel_errs.append(float(stats["rms_rel_err"]))
            fp8_summary = {
                "mode": self.config.fp8_mode,
                "raw_fp32_bytes": total_raw_fp32,
                "raw_fp16_bytes": total_raw_fp16,
                "compressed_bytes": total_comp,
                "compression_vs_fp32": float(total_comp / max(total_raw_fp32, 1)),
                "compression_vs_fp16": float(total_comp / max(total_raw_fp16, 1)),
                "max_abs_err": max_abs,
                "mean_branch_rms_rel_err": float(sum(rel_errs) / max(len(rel_errs), 1)),
            }

        extra = {
            "metadata": self.to_metadata(),
            "fp8": fp8_summary,
        }
        return report, extra


class V43Candidate(V42Candidate):
    """Canonical Procedure v4.3 candidate (N<=3 exact v4.2, N>=4 minimax CV + 3-way FP8 + OOF guard)."""

    procedure_version = PROCEDURE_VERSION

    def _v43_config(self) -> V43Config:
        return self.config.resolved_v43_config()

    def merge_branch(
        self,
        sources: Sequence[nn.Module],
        clouds: Sequence[torch.Tensor],
        weights: Sequence[float] | None,
        down_inputs: Sequence[torch.Tensor],
        *,
        held_down_inputs: Sequence[torch.Tensor] | None = None,
        codebook: torch.Tensor | None = None,
        budget: Budget | None = None,
        ladder: BudgetLadder | None = None,
    ) -> BranchFitResult:
        active_ladder = self._default_ladder(sources, clouds) if ladder is None else ladder
        init_idx, init_rung = self._resolve_initial_rung(active_ladder, budget)
        w_list = [1.0] * len(sources) if weights is None else [float(w) for w in weights]
        v43_cfg = self._v43_config()

        def _fit_for_rung(rung: BudgetRung) -> BranchFitResult:
            rung_book = codebook
            if rung_book is None and not rung.exact_union and rung.budget is not None:
                rung_book = build_attention_codebook(
                    sources,
                    clouds,
                    down_inputs,
                    rung.budget.particles,
                    normalize_mass=v43_cfg.v42.normalize_attention_mass,
                )
            return fit_branch_v43(
                sources,
                down_inputs,
                None,
                clouds=clouds,
                weights=w_list,
                codebook=rung_book,
                budget=rung.budget if rung.budget is not None else Budget.for_count(len(sources), "gentle"),
                held_down_inputs=held_down_inputs,
                config=v43_cfg,
                rung_name=rung.name,
                exact_union=rung.exact_union,
            )

        res = _fit_for_rung(init_rung)
        if self.config.enable_repair and budget is None and res.worst_score < self.config.floor_target:
            report = worst_first_repair(
                [res],
                lambda _idx, rung: _fit_for_rung(rung),
                ladder=active_ladder,
                floor_target=self.config.floor_target,
                repair_cap=self.config.repair_cap,
                max_repair_steps=self.config.max_repair_steps,
                max_size_vs_summed=self.config.max_size_vs_summed,
                max_size_vs_single=self.config.max_size_vs_single,
                initial_rung_index=init_idx,
            )
            res = report.results[0]

        if self.config.enable_fp8:
            mode = "per_row" if self.config.fp8_mode == "v43_gated" else self.config.fp8_mode
            restored, _ = roundtrip_branch_scaled_fp8(
                res.branch,
                mode=mode,
                min_elements=self.config.fp8_min_elements,
                allow_unscaled_control=False,
            )
            res.branch = restored
        return res

    def merge_branch_from_x(
        self,
        sources: Sequence[nn.Module],
        clouds: Sequence[torch.Tensor],
        weights: Sequence[float] | None,
        x_train: torch.Tensor,
        *,
        x_held: torch.Tensor | None = None,
        codebook: torch.Tensor | None = None,
        budget: Budget | None = None,
        ladder: BudgetLadder | None = None,
    ) -> BranchFitResult:
        """Fit a single merged branch from raw activations with optional OOF FP8-guarded repair & 3-way FP8."""
        active_ladder = self._default_ladder(sources, clouds) if ladder is None else ladder
        init_idx, init_rung = self._resolve_initial_rung(active_ladder, budget)
        w_list = [1.0] * len(sources) if weights is None else [float(w) for w in weights]
        v43_cfg = self._v43_config()
        x_tr = x_train.detach().float()
        train_downs = [src.down(x_tr) for src in sources]

        def _fit_for_rung(rung: BudgetRung) -> BranchFitResult:
            rung_book = codebook
            if rung_book is None and not rung.exact_union and rung.budget is not None:
                rung_book = build_attention_codebook(
                    sources,
                    clouds,
                    train_downs,
                    rung.budget.particles,
                    normalize_mass=v43_cfg.v42.normalize_attention_mass,
                )
            return fit_branch_v43_from_x(
                sources,
                x_tr,
                x_held,
                clouds=clouds,
                weights=w_list,
                codebook=rung_book,
                budget=rung.budget if rung.budget is not None else Budget.for_count(len(sources), "gentle"),
                config=v43_cfg,
                rung_name=rung.name,
                exact_union=rung.exact_union,
            )

        res = _fit_for_rung(init_rung)
        fp8_cache: dict[Any, Any] = {}
        use_fp8_guard = (
            self.config.enable_repair
            and budget is None
            and self.config.enable_fp8
            and self.config.enable_fp8_repair_guard
        )

        if self.config.enable_repair and budget is None:
            metric_fn = None
            if use_fp8_guard:
                metric_fn = lambda r: float(
                    fp8_guarded_repair_score_v43(
                        r,
                        sources,
                        x_tr,
                        clouds=clouds,
                        weights=w_list,
                        codebook=r.codebook,
                        config=v43_cfg,
                        group_size=self.config.fp8_group_size,
                        fp8_floor=self.config.fp8_repair_floor,
                        fp32_floor=self.config.floor_target,
                        fp8_cache=fp8_cache,
                        cache_key=id(r),
                    )
                )
            init_score = metric_fn(res) if metric_fn is not None else res.worst_score
            if init_score < self.config.floor_target:
                report = worst_first_repair(
                    [res],
                    lambda _idx, rung: _fit_for_rung(rung),
                    ladder=active_ladder,
                    floor_target=self.config.floor_target,
                    repair_cap=self.config.repair_cap,
                    max_repair_steps=self.config.max_repair_steps,
                    max_size_vs_summed=self.config.max_size_vs_summed,
                    max_size_vs_single=self.config.max_size_vs_single,
                    initial_rung_index=init_idx,
                    metric_fn=metric_fn,
                )
                res = report.results[0]

        if self.config.enable_fp8:
            cached = fp8_cache.get(id(res))
            if cached is not None:
                q_branch, q_meta = cached
            else:
                q_branch, q_meta = roundtrip_branch_v43(
                    res.branch,
                    sources,
                    x_tr,
                    clouds=clouds,
                    weights=w_list,
                    codebook=res.codebook,
                    config=v43_cfg,
                    group_size=self.config.fp8_group_size,
                    min_elements=self.config.fp8_min_elements,
                    scaled=True,
                )
            res.branch = q_branch
            if "codebook" in q_meta and q_meta["codebook"] is not None:
                res.codebook = q_meta["codebook"]
        return res

    def merge_branches(
        self,
        branch_sources: Sequence[Sequence[nn.Module]],
        clouds: Sequence[torch.Tensor],
        weights: Sequence[float] | None,
        train_downs: Sequence[Sequence[torch.Tensor]],
        *,
        held_downs: Sequence[Sequence[torch.Tensor]] | None = None,
        codebook: torch.Tensor | None = None,
        ladder: BudgetLadder | None = None,
        branch_indices: Sequence[int] | None = None,
    ) -> tuple[RepairReport, dict[str, Any]]:
        if not branch_sources or len(branch_sources) != len(train_downs):
            raise ValueError("branch_sources and train_downs must be non-empty and equal length")
        n_branches = len(branch_sources)
        ext_indices = list(range(n_branches)) if branch_indices is None else list(branch_indices)
        pos_by_ext = {ext: pos for pos, ext in enumerate(ext_indices)}
        active_ladder = self._default_ladder(branch_sources[0], clouds) if ladder is None else ladder
        init_idx, init_rung = self._resolve_initial_rung(active_ladder, None)
        w_list = [1.0] * len(clouds) if weights is None else [float(w) for w in weights]
        v43_cfg = self._v43_config()

        codebook_cache: dict[int, torch.Tensor] = {}

        def _get_codebook(rung: BudgetRung) -> torch.Tensor | None:
            if rung.exact_union:
                return None
            if codebook is not None and rung.name == init_rung.name:
                return codebook
            assert rung.budget is not None
            k_p = int(rung.budget.particles)
            if k_p not in codebook_cache:
                codebook_cache[k_p] = build_multibranch_codebook(
                    branch_sources,
                    clouds,
                    train_downs,
                    k_p,
                    normalize_mass=v43_cfg.v42.normalize_attention_mass,
                )
            return codebook_cache[k_p]

        def _fit_pos(pos: int, rung: BudgetRung) -> BranchFitResult:
            held_b = None if held_downs is None else held_downs[pos]
            return fit_branch_v43(
                branch_sources[pos],
                train_downs[pos],
                None,
                clouds=clouds,
                weights=w_list,
                codebook=_get_codebook(rung),
                budget=rung.budget if rung.budget is not None else Budget.for_count(len(clouds), "gentle"),
                held_down_inputs=held_b,
                config=v43_cfg,
                rung_name=rung.name,
                exact_union=rung.exact_union,
            )

        initial_results = [_fit_pos(pos, init_rung) for pos in range(n_branches)]

        if self.config.enable_repair:
            report = worst_first_repair(
                initial_results,
                lambda ext_idx, rung: _fit_pos(pos_by_ext[ext_idx], rung),
                ladder=active_ladder,
                floor_target=self.config.floor_target,
                repair_cap=self.config.repair_cap,
                max_repair_steps=self.config.max_repair_steps,
                max_size_vs_summed=self.config.max_size_vs_summed,
                max_size_vs_single=self.config.max_size_vs_single,
                initial_rung_index=init_idx,
                branch_indices=ext_indices,
            )
        else:
            rung_counts = {r.name: 0 for r in active_ladder.rungs}
            rung_counts[init_rung.name] = n_branches
            scores = [float(r.worst_score) for r in initial_results]
            tot_p = sum(int(r.param_count) for r in initial_results)
            tot_s = sum(int(r.single_param_count) for r in initial_results)
            tot_sum = sum(int(r.summed_singles_param_count) for r in initial_results)
            report = RepairReport(
                results=initial_results,
                trace=[],
                rung_indices=[init_idx] * n_branches,
                rung_counts=rung_counts,
                initial_min_score=float(min(scores)),
                final_min_score=float(min(scores)),
                initial_below_floor=sum(1 for s in scores if s < self.config.floor_target),
                final_below_floor=sum(1 for s in scores if s < self.config.floor_target),
                repaired_branches=[],
                repair_steps=0,
                floor_target=self.config.floor_target,
                total_params=tot_p,
                total_single_params=tot_s,
                total_summed_params=tot_sum,
                size_vs_single=float(tot_p / max(tot_s, 1)),
                size_vs_summed=float(tot_p / max(tot_sum, 1)),
            )

        fp8_summary: dict[str, Any] | None = None
        if self.config.enable_fp8:
            mode = "per_row" if self.config.fp8_mode == "v43_gated" else self.config.fp8_mode
            total_raw_fp32 = 0
            total_raw_fp16 = 0
            total_comp = 0
            max_abs = 0.0
            rel_errs: list[float] = []
            for res in report.results:
                restored, payload = roundtrip_branch_scaled_fp8(
                    res.branch,
                    mode=mode,
                    min_elements=self.config.fp8_min_elements,
                    allow_unscaled_control=False,
                )
                res.branch = restored
                stats = payload.stats.to_dict()
                total_raw_fp32 += int(stats["raw_fp32_bytes"])
                total_raw_fp16 += int(stats["raw_fp16_bytes"])
                total_comp += int(stats["compressed_bytes"])
                max_abs = max(max_abs, float(stats["max_abs_err"]))
                rel_errs.append(float(stats["rms_rel_err"]))
            fp8_summary = {
                "mode": mode,
                "raw_fp32_bytes": total_raw_fp32,
                "raw_fp16_bytes": total_raw_fp16,
                "compressed_bytes": total_comp,
                "compression_vs_fp32": float(total_comp / max(total_raw_fp32, 1)),
                "compression_vs_fp16": float(total_comp / max(total_raw_fp16, 1)),
                "max_abs_err": max_abs,
                "mean_branch_rms_rel_err": float(sum(rel_errs) / max(len(rel_errs), 1)),
            }

        extra = {
            "metadata": self.to_metadata(),
            "fp8": fp8_summary,
        }
        return report, extra


DefaultCandidate = V43Candidate
