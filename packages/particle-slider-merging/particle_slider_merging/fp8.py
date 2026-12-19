"""Scaled FP8 (float8_e4m3fn + FP32 scale factors) storage for merged adapters.

Unscaled FP8 is a killed family and is rejected in production paths; explicit
``allow_unscaled_control=True`` is provided strictly for negative-control
verification.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any, Mapping

import torch

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = float(torch.finfo(FP8_DTYPE).max)
DEFAULT_SCALE_SUFFIX = ".__fp8_scale__"
VALID_SCALED_MODES = frozenset({"per_row", "per_tensor"})


@dataclass(frozen=True)
class FP8QuantizationStats:
    raw_fp32_bytes: int
    raw_fp16_bytes: int
    compressed_bytes: int
    compression_vs_fp32: float
    compression_vs_fp16: float
    max_abs_err: float
    mean_rel_err: float
    rms_rel_err: float
    quantized_tensors: int
    passthrough_tensors: int
    mode: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ScaledFP8Payload:
    tensors: dict[str, torch.Tensor]
    scales: dict[str, torch.Tensor]
    original_dtypes: dict[str, str]
    mode: str
    stats: FP8QuantizationStats
    scale_suffix: str = DEFAULT_SCALE_SUFFIX

    def to_safetensors_dict(self) -> dict[str, torch.Tensor]:
        """Flatten quantized tensors and FP32 scales into one safetensors-ready map."""
        flat: dict[str, torch.Tensor] = {}
        for key, tensor in self.tensors.items():
            flat[key] = tensor.contiguous()
            if key in self.scales:
                flat[f"{key}{self.scale_suffix}"] = self.scales[key].float().contiguous()
        return flat

    @classmethod
    def from_safetensors_dict(
        cls,
        flat: Mapping[str, torch.Tensor],
        *,
        mode: str = "per_row",
        scale_suffix: str = DEFAULT_SCALE_SUFFIX,
        allow_unscaled_control: bool = False,
    ) -> "ScaledFP8Payload":
        """Reconstruct a payload from a flat safetensors dictionary."""
        tensors: dict[str, torch.Tensor] = {}
        scales: dict[str, torch.Tensor] = {}
        for key, value in flat.items():
            if key.endswith(scale_suffix):
                scales[key[: -len(scale_suffix)]] = value.float()
            else:
                tensors[key] = value
        missing = [
            key
            for key, tensor in tensors.items()
            if tensor.dtype == FP8_DTYPE and key not in scales
        ]
        if missing and not allow_unscaled_control:
            from .v42 import KilledFamilyError

            raise KilledFamilyError(
                "unscaled_fp8",
                f"Unscaled FP8 tensors are forbidden in production (missing scales for {missing[:4]})",
            )
        raw_fp32 = sum(int(t.numel()) * 4 for t in tensors.values())
        raw_fp16 = sum(int(t.numel()) * 2 for t in tensors.values())
        comp_bytes = sum(int(t.numel()) * t.element_size() for t in tensors.values()) + sum(
            int(s.numel()) * s.element_size() for s in scales.values()
        )
        q_count = sum(1 for t in tensors.values() if t.dtype == FP8_DTYPE)
        stats = FP8QuantizationStats(
            raw_fp32_bytes=raw_fp32,
            raw_fp16_bytes=raw_fp16,
            compressed_bytes=comp_bytes,
            compression_vs_fp32=(comp_bytes / raw_fp32) if raw_fp32 else 1.0,
            compression_vs_fp16=(comp_bytes / raw_fp16) if raw_fp16 else 1.0,
            max_abs_err=0.0,
            mean_rel_err=0.0,
            rms_rel_err=0.0,
            quantized_tensors=q_count,
            passthrough_tensors=len(tensors) - q_count,
            mode="unscaled_control" if missing else mode,
        )
        return cls(
            tensors=tensors,
            scales=scales,
            original_dtypes={k: "torch.float32" for k in tensors},
            mode=stats.mode,
            stats=stats,
            scale_suffix=scale_suffix,
        )


def quantize_scaled_fp8(
    state_dict: Mapping[str, torch.Tensor],
    *,
    mode: str = "per_row",
    min_elements: int = 64,
    keep_1d_fp32: bool = False,
    allow_unscaled_control: bool = False,
    scale_suffix: str = DEFAULT_SCALE_SUFFIX,
) -> ScaledFP8Payload:
    """Quantize a state dict into scaled float8_e4m3fn + float32 scale factors.

    Per-row scaling is used for >=2D tensors when ``mode == 'per_row'`` and
    per-tensor scaling for 1D tensors (or all tensors when ``mode == 'per_tensor'``).
    Unscaled FP8 is rejected unless ``allow_unscaled_control=True``.
    """
    from .v42 import KilledFamilyError

    if mode in ("unscaled", "unscaled_control"):
        if not allow_unscaled_control:
            raise KilledFamilyError(
                "unscaled_fp8",
                "Unscaled FP8 is a killed family; use mode='per_row' or 'per_tensor' "
                "(or pass allow_unscaled_control=True strictly for negative-control testing).",
            )
        effective_mode = "unscaled_control"
    elif mode in VALID_SCALED_MODES:
        effective_mode = mode
    else:
        raise ValueError(f"Unknown FP8 quantization mode: {mode!r}")

    tensors: dict[str, torch.Tensor] = {}
    scales: dict[str, torch.Tensor] = {}
    original_dtypes: dict[str, str] = {}

    raw_fp32_bytes = 0
    raw_fp16_bytes = 0
    compressed_bytes = 0
    quantized_count = 0
    passthrough_count = 0

    max_abs_err = 0.0
    rel_errs: list[float] = []
    total_err_sq = 0.0
    total_ref_sq = 0.0

    with torch.no_grad():
        for key, raw in state_dict.items():
            if not isinstance(raw, torch.Tensor):
                raise TypeError(f"Expected torch.Tensor for state_dict[{key!r}]")
            if not raw.is_floating_point():
                tensors[key] = raw.detach().clone()
                original_dtypes[key] = str(raw.dtype)
                nbytes = int(raw.numel()) * raw.element_size()
                raw_fp32_bytes += nbytes
                raw_fp16_bytes += nbytes
                compressed_bytes += nbytes
                passthrough_count += 1
                continue

            x = raw.detach().float()
            if not torch.isfinite(x).all():
                raise ValueError(f"Non-finite values in tensor {key!r} before FP8 quantization")

            numel = int(x.numel())
            raw_fp32_bytes += numel * 4
            raw_fp16_bytes += numel * 2
            original_dtypes[key] = str(raw.dtype)

            skip_quant = (
                numel == 0
                or numel < min_elements
                or (keep_1d_fp32 and x.ndim <= 1)
            )
            if skip_quant:
                kept = x.clone()
                tensors[key] = kept
                compressed_bytes += numel * kept.element_size()
                passthrough_count += 1
                continue

            if effective_mode == "unscaled_control":
                q = x.clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
                dq = q.float()
                tensors[key] = q
                compressed_bytes += numel * q.element_size()
            else:
                if effective_mode == "per_row" and x.ndim >= 2:
                    flat = x.reshape(x.shape[0], -1)
                    amax = flat.abs().amax(dim=1)
                    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
                    scale = torch.where(amax > 0, amax / FP8_MAX, torch.ones_like(amax)).reshape(shape)
                else:
                    amax = x.abs().amax()
                    scale = (amax / FP8_MAX).reshape(1) if amax > 0 else torch.ones(1, device=x.device, dtype=torch.float32)

                scale = scale.float()
                q = (x / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
                dq = q.float() * scale
                tensors[key] = q
                scales[key] = scale
                compressed_bytes += numel * q.element_size() + int(scale.numel()) * scale.element_size()

            quantized_count += 1
            diff = (x - dq).double()
            max_abs_err = max(max_abs_err, float(diff.abs().max().item()))
            err_sq = float(diff.square().sum().item())
            ref_sq = float(x.double().square().sum().item())
            total_err_sq += err_sq
            total_ref_sq += ref_sq
            if ref_sq > 0.0:
                rel_errs.append(float((err_sq / ref_sq) ** 0.5))

    rms_rel_err = float((total_err_sq / total_ref_sq) ** 0.5) if total_ref_sq > 0.0 else 0.0
    mean_rel_err = float(sum(rel_errs) / len(rel_errs)) if rel_errs else 0.0
    stats = FP8QuantizationStats(
        raw_fp32_bytes=raw_fp32_bytes,
        raw_fp16_bytes=raw_fp16_bytes,
        compressed_bytes=compressed_bytes,
        compression_vs_fp32=(compressed_bytes / raw_fp32_bytes) if raw_fp32_bytes else 1.0,
        compression_vs_fp16=(compressed_bytes / raw_fp16_bytes) if raw_fp16_bytes else 1.0,
        max_abs_err=max_abs_err,
        mean_rel_err=mean_rel_err,
        rms_rel_err=rms_rel_err,
        quantized_tensors=quantized_count,
        passthrough_tensors=passthrough_count,
        mode=effective_mode,
    )
    return ScaledFP8Payload(
        tensors=tensors,
        scales=scales,
        original_dtypes=original_dtypes,
        mode=effective_mode,
        stats=stats,
        scale_suffix=scale_suffix,
    )


def dequantize_scaled_fp8(
    payload: ScaledFP8Payload | Mapping[str, torch.Tensor],
    *,
    allow_unscaled_control: bool = False,
    target_dtype: torch.dtype | None = torch.float32,
    scale_suffix: str = DEFAULT_SCALE_SUFFIX,
) -> dict[str, torch.Tensor]:
    """Dequantize a ScaledFP8Payload (or flat safetensors dict) back to float tensors."""
    from .v42 import KilledFamilyError

    if not isinstance(payload, ScaledFP8Payload):
        payload = ScaledFP8Payload.from_safetensors_dict(
            payload,
            scale_suffix=scale_suffix,
            allow_unscaled_control=allow_unscaled_control,
        )

    if payload.mode == "unscaled_control" and not allow_unscaled_control:
        raise KilledFamilyError(
            "unscaled_fp8",
            "Refusing to dequantize unscaled FP8 payload without allow_unscaled_control=True.",
        )

    restored: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for key, tensor in payload.tensors.items():
            if tensor.dtype == FP8_DTYPE:
                if key in payload.scales:
                    scale = payload.scales[key].to(device=tensor.device, dtype=torch.float32)
                    value = tensor.float() * scale
                else:
                    if not allow_unscaled_control:
                        raise KilledFamilyError(
                            "unscaled_fp8",
                            f"Missing scale factor for FP8 tensor {key!r}",
                        )
                    value = tensor.float()
            else:
                value = tensor.detach().clone()

            if target_dtype is not None and value.is_floating_point():
                value = value.to(dtype=target_dtype)
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError(f"Non-finite values after FP8 dequantization for {key!r}")
            restored[key] = value
    return restored


def roundtrip_branch_scaled_fp8(
    branch: torch.nn.Module,
    *,
    mode: str = "per_row",
    min_elements: int = 64,
    allow_unscaled_control: bool = False,
) -> tuple[torch.nn.Module, ScaledFP8Payload]:
    """Deepcopy a branch, round-trip its state_dict through scaled FP8, and return both."""
    restored = deepcopy(branch)
    payload = quantize_scaled_fp8(
        restored.state_dict(),
        mode=mode,
        min_elements=min_elements,
        allow_unscaled_control=allow_unscaled_control,
    )
    dequantized = dequantize_scaled_fp8(
        payload,
        allow_unscaled_control=allow_unscaled_control,
        target_dtype=torch.float32,
    )
    restored.load_state_dict(dequantized, strict=True)
    return restored, payload
