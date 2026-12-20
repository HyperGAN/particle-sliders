"""Native merge task, Procedure v4.3/v4.2 compression solvers, worst-first repair, and scaled FP8."""

from importlib import import_module

_SOLVER_EXPORTS = (
    "Budget",
    "CompactBlock",
    "CompactBranch",
    "DEFAULT_PROCEDURE",
    "attention_mass",
    "fit_branch",
    "important_units",
    "retention",
    "weighted_centers",
)

_V42_EXPORTS = (
    "BranchFitResult",
    "KILLED_FAMILIES",
    "KilledFamilyError",
    "V42Config",
    "build_attention_codebook",
    "build_multibranch_codebook",
    "fit_branch_v42",
    "fit_branch_v42_from_x",
    "select_scalar_alpha",
)

_V43_EXPORTS = (
    "GroupFP8QuantizationStats",
    "GroupScaledFP8Payload",
    "V43Config",
    "dequantize_group_scaled_fp8",
    "fit_branch_v43",
    "fit_branch_v43_from_x",
    "fp8_guarded_repair_score_v43",
    "quantize_group_scaled_fp8",
    "roundtrip_branch_v43",
)

_REPAIR_EXPORTS = (
    "BudgetLadder",
    "BudgetRung",
    "RepairReport",
    "RepairStep",
    "worst_first_repair",
)

_FP8_EXPORTS = (
    "FP8QuantizationStats",
    "ScaledFP8Payload",
    "dequantize_scaled_fp8",
    "quantize_scaled_fp8",
    "roundtrip_branch_scaled_fp8",
)

_METRICS_EXPORTS = (
    "BranchMetrics",
    "RealWeightMetrics",
    "SizeMetrics",
    "ToyMetrics",
    "aggregate_real_weight_metrics",
    "assert_finite_json",
    "check_toy_success_bar",
    "compute_moments",
    "compute_size_metrics",
    "compute_toy_metrics",
    "count_parameters",
    "evaluate_branch_rescaling",
    "relative_retention",
)

_MODULE_MAP = {
    **{name: ".solver" for name in _SOLVER_EXPORTS},
    **{name: ".v42" for name in _V42_EXPORTS},
    **{name: ".v43" for name in _V43_EXPORTS},
    **{name: ".repair" for name in _REPAIR_EXPORTS},
    **{name: ".fp8" for name in _FP8_EXPORTS},
    **{name: ".metrics" for name in _METRICS_EXPORTS},
}

__all__ = [
    *_SOLVER_EXPORTS,
    *_V42_EXPORTS,
    *_V43_EXPORTS,
    *_REPAIR_EXPORTS,
    *_FP8_EXPORTS,
    *_METRICS_EXPORTS,
]


def __getattr__(name):
    module_name = _MODULE_MAP.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module_name, __name__), name)
