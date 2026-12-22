# SPDX-License-Identifier: Apache-2.0
"""FlashInfer batch-invariant MoE runner on Blackwell / Rubin (SM100/103/107).

Drives FlashInfer's unified ``MoELayer`` batch-invariant configs (``BF16``,
``FP8PerTensor``, ``DeepSeekFp8``, ``MXFP8``, ``NVFP4``, ``MXFP4`` W4A4/W4A8,
and ``MXFP4 x BF16`` W4A16) with ``RoutingInputMode.UnpackedPrecomputed`` on
SGLang's deterministic top-k routing output.
"""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

import torch

from sglang.srt.batch_invariant_ops.flashinfer_support import (
    flashinfer_bi_supported,
    has_flashinfer_bi_moe_bf16,
)
from sglang.srt.layers.moe.moe_runner.base import (
    DispatchMoeRunnerCore,
    MoeQuantInfo,
    MoeRunnerConfig,
)
from sglang.srt.layers.moe.token_dispatcher.standard import (
    StandardCombineInput,
    StandardDispatchOutput,
)
from sglang.srt.layers.moe.topk import TopKOutputChecker
from sglang.srt.layers.moe.utils import MoeRunnerBackend, get_moe_a2a_backend

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher.base import CombineInput, DispatchOutput

logger = logging.getLogger(__name__)

DIRECT_WEIGHT_UPDATE_ERROR = (
    "Direct weight updates (load_format='direct') are not supported with "
    "flashinfer_batch_invariant MoE because gated W13 weights are stored in "
    "an 8-row interleaved layout; use the default load_format between "
    "begin_weight_update() and end_weight_update()."
)

SUPPORTED_BI_MOE_MODES = (
    "bf16",
    "fp8_per_tensor",
    "deepseek_fp8",
    "mxfp8",
    "nvfp4_static",
    "nvfp4_per_token",
    "w4a16",
    "mxfp4_mxfp8",
    "mxfp4",
)


@dataclass
class FlashInferBatchInvariantMoeQuantInfo(MoeQuantInfo):
    w13_weight: torch.Tensor
    w2_weight: torch.Tensor
    mode: str = "bf16"
    w13_scale: Optional[torch.Tensor] = None
    w2_scale: Optional[torch.Tensor] = None
    s_x: Optional[torch.Tensor] = None
    s_inter: Optional[torch.Tensor] = None
    m_x: Optional[torch.Tensor] = None
    m_inter: Optional[torch.Tensor] = None
    g1_alpha: Optional[torch.Tensor] = None
    g2_alpha: Optional[torch.Tensor] = None
    a2_scale: Optional[torch.Tensor] = None
    a2_gscale: Optional[torch.Tensor] = None


def interleave_w13_gate_up_inplace(w13: torch.Tensor) -> None:
    """Permute ``w13 [E, 2I, X]`` in place from ``[gate; up]`` to FlashInfer's
    8-row interleaved ``[u_0..u_7, g_0..g_7, ...]`` layout."""
    from flashinfer.fused_moe import BatchInvariantBf16Config, SwiGLU

    if w13.dtype == torch.bfloat16:
        w2_stub = torch.empty(
            (w13.shape[0], w13.shape[2], w13.shape[1] // 2),
            dtype=torch.bfloat16,
            device="meta",
        )
        # Validate dimensions and permute via public API when bf16.
        if w13.shape[2] % 8 == 0 and (w13.shape[1] // 2) % 8 == 0:
            w2_min = w13.new_empty((w13.shape[0], w13.shape[2], w13.shape[1] // 2))
            BatchInvariantBf16Config.prepare_weights(
                w13, w2_min, activation=SwiGLU(), inplace=True, gate_first=True
            )
            return
        del w2_stub

    num_experts, two_inter, _ = w13.shape
    if two_inter % 16 != 0:
        raise ValueError(f"intermediate size {two_inter // 2} must be a multiple of 8")
    inter = two_inter // 2
    blocks = inter // 8
    base = torch.arange(blocks, device=w13.device).unsqueeze(1) * 8 + torch.arange(
        8, device=w13.device
    )
    idx = torch.stack((base + inter, base), dim=1).reshape(two_inter)
    view_u8 = w13.view(torch.uint8) if not w13.is_floating_point() else w13
    for e in range(num_experts):
        view_u8[e] = view_u8[e].index_select(0, idx)


def restore_w13_gate_up_inplace(w13: torch.Tensor) -> None:
    """Inverse of :func:`interleave_w13_gate_up_inplace`, restoring ``[gate; up]``
    in place before an online weight update."""
    from flashinfer.fused_moe import BatchInvariantBf16Config, SwiGLU

    if (
        w13.dtype == torch.bfloat16
        and w13.shape[2] % 8 == 0
        and (w13.shape[1] // 2) % 8 == 0
    ):
        BatchInvariantBf16Config.restore_weights(
            w13, activation=SwiGLU(), inplace=True, gate_first=True
        )
        return

    num_experts, two_inter, _ = w13.shape
    inter = two_inter // 2
    blocks = inter // 8
    base = torch.arange(blocks, device=w13.device).unsqueeze(1) * 8 + torch.arange(
        8, device=w13.device
    )
    inv_idx = torch.argsort(torch.stack((base + inter, base), dim=1).reshape(two_inter))
    view_u8 = w13.view(torch.uint8) if not w13.is_floating_point() else w13
    for e in range(num_experts):
        view_u8[e] = view_u8[e].index_select(0, inv_idx)


def _fi_quant_and_backend(mode: str) -> tuple[Any, Any]:
    from flashinfer.fused_moe import (
        BatchInvariantBf16Config,
        BatchInvariantFp4Config,
        BatchInvariantFp8BlockConfig,
        BatchInvariantFp8PerTensorConfig,
        BatchInvariantW4A16Config,
        QuantConfig,
        QuantFormat,
    )

    if mode == "bf16":
        return (
            QuantConfig(weight=QuantFormat.BF16, activation=QuantFormat.BF16),
            BatchInvariantBf16Config(),
        )
    if mode == "fp8_per_tensor":
        return (
            QuantConfig(
                weight=QuantFormat.FP8PerTensor,
                activation=QuantFormat.FP8PerTensor,
            ),
            BatchInvariantFp8PerTensorConfig(),
        )
    if mode == "deepseek_fp8":
        return (
            QuantConfig(
                weight=QuantFormat.DeepSeekFp8,
                activation=QuantFormat.DeepSeekFp8,
            ),
            BatchInvariantFp8BlockConfig(),
        )
    if mode == "mxfp8":
        return (
            QuantConfig(weight=QuantFormat.MXFP8, activation=QuantFormat.MXFP8),
            BatchInvariantFp8BlockConfig(),
        )
    if mode == "nvfp4_static":
        return (
            QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            BatchInvariantFp4Config(intermediate="static"),
        )
    if mode == "nvfp4_per_token":
        return (
            QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4),
            BatchInvariantFp4Config(intermediate="per_token"),
        )
    if mode == "w4a16":
        return (
            QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.BF16),
            BatchInvariantW4A16Config(),
        )
    if mode == "mxfp4_mxfp8":
        return (
            QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP8),
            BatchInvariantFp4Config(),
        )
    if mode == "mxfp4":
        return (
            QuantConfig(weight=QuantFormat.MXFP4, activation=QuantFormat.MXFP4),
            BatchInvariantFp4Config(),
        )
    raise ValueError(f"Unsupported FlashInfer BI MoE mode={mode!r}")


def flashinfer_bi_activation(config: MoeRunnerConfig) -> Any:
    """Map ``MoeRunnerConfig`` to FlashInfer's typed ``ActivationConfig``.

    - ``activation='silu'`` (gated):
      - ``gemm1_alpha`` set -> ``SwiGLU(alpha=..., beta=..., limit=...)``
      - ``gemm1_clamp_limit`` set -> ``SwiGLUStep(limit=L)``
      - ``swiglu_limit`` set -> ``SwiGLU(limit=L)``
      - default -> ``SwiGLU()``
    - ``activation='situ'`` (gated, Kimi-K3):
      - ``gemm1_alpha`` carries ``gate_scale`` (``situ_beta``)
      - ``gemm1_clamp_limit`` carries ``linear_scale`` (``situ_linear_beta``)
    - ``activation='gelu'`` / ``'gelu_tanh'`` (gated) -> ``GeGLU()`` / ``GeGLUTanh()``
    - ungated ``'relu2'`` / ``'silu'`` / ``'gelu'`` -> ``ReLU2()`` / ``SiLU()`` / ``GELU()``
    """
    from flashinfer.fused_moe import (
        GELU,
        GeGLU,
        GeGLUTanh,
        ReLU2,
        SiLU,
        SiTU,
        SwiGLU,
        SwiGLUStep,
    )

    act = config.activation
    if config.is_gated:
        if act == "silu":
            if config.gemm1_alpha is not None:
                limit = (
                    config.gemm1_clamp_limit
                    if config.gemm1_clamp_limit is not None
                    else config.swiglu_limit
                )
                if limit is None:
                    raise ValueError(
                        "SwiGLU with gemm1_alpha requires gemm1_clamp_limit or swiglu_limit"
                    )
                beta = 1.0 if config.gemm1_beta is None else float(config.gemm1_beta)
                return SwiGLU(
                    alpha=float(config.gemm1_alpha),
                    beta=beta,
                    limit=float(limit),
                )
            if config.gemm1_beta is not None:
                raise ValueError("gemm1_beta requires gemm1_alpha")
            if config.gemm1_clamp_limit is not None and config.swiglu_limit is not None:
                raise ValueError(
                    "gemm1_clamp_limit and swiglu_limit cannot both be set"
                )
            if config.gemm1_clamp_limit is not None:
                return SwiGLUStep(limit=float(config.gemm1_clamp_limit))
            if config.swiglu_limit is not None:
                return SwiGLU(limit=float(config.swiglu_limit))
            return SwiGLU()
        if act == "situ":
            if config.gemm1_alpha is None:
                raise ValueError("situ activation requires gemm1_alpha (situ_beta)")
            lin = config.gemm1_clamp_limit
            linear_scale = None if lin is None or float(lin) <= 0.0 else float(lin)
            clamp = None if config.swiglu_limit is None else float(config.swiglu_limit)
            return SiTU(
                gate_scale=float(config.gemm1_alpha),
                linear_scale=linear_scale,
                clamp_limit=clamp,
            )
        if act == "gelu":
            return GeGLU()
        if act == "gelu_tanh":
            return GeGLUTanh()
    else:
        if act == "relu2":
            return ReLU2()
        if act == "silu":
            return SiLU()
        if act == "gelu":
            return GELU()
    raise ValueError(
        f"Unsupported activation={act!r} (is_gated={config.is_gated}) "
        "for flashinfer_batch_invariant MoE"
    )


def _build_fi_moe_config(
    moe_runner_config: MoeRunnerConfig,
    fi_quant: Any,
    fi_backend_cfg: Any,
    fi_activation: Any,
) -> Any:
    from flashinfer.fused_moe import (
        BackendOptions,
        ExecutionConfig,
        ExpertConfig,
        MoEConfig,
        MoEFinalizeConfig,
        RoutingConfig,
    )

    return MoEConfig(
        routing=RoutingConfig(
            num_experts=int(moe_runner_config.num_experts or 0),
            top_k=int(moe_runner_config.top_k or 0),
        ),
        quant=fi_quant,
        experts=ExpertConfig(
            intermediate_size=int(
                moe_runner_config.intermediate_size_per_partition or 0
            ),
            hidden_size=int(moe_runner_config.hidden_size or 0),
        ),
        activation=fi_activation,
        backend=BackendOptions((fi_backend_cfg,)),
        execution=ExecutionConfig(tune_max_num_tokens=None),
        finalize=MoEFinalizeConfig(do_finalize=True),
    )


def flashinfer_bi_layer_unsupported_reason(
    *,
    moe_runner_config: MoeRunnerConfig,
    mode: str = "bf16",
    with_bias: bool = False,
    device: Optional[torch.device] = None,
    weight_block_size: Optional[list[int]] = None,
) -> Optional[str]:
    """Return why a ``FusedMoE`` layer cannot run ``flashinfer_batch_invariant``
    under ``mode``, or ``None`` when supported."""
    if not has_flashinfer_bi_moe_bf16():
        return "FlashInfer batch-invariant MoE (>= 0.7.9) symbols are unavailable"
    if mode not in SUPPORTED_BI_MOE_MODES:
        return f"unsupported quantization mode={mode!r}"

    if device is not None and device.type not in ("cuda", "cpu", "meta"):
        return f"requires a CUDA device, got {device}"
    if not torch.cuda.is_available():
        return "CUDA is not available"
    dev_idx = (
        device.index
        if (device is not None and device.type == "cuda" and device.index is not None)
        else torch.cuda.current_device()
    )
    if not flashinfer_bi_supported(dev_idx, "moe_bf16"):
        return "device compute capability is not supported by FlashInfer BI MoE"

    if moe_runner_config.params_dtype != torch.bfloat16:
        return f"requires bfloat16 activations, got {moe_runner_config.params_dtype}"
    if mode == "deepseek_fp8" and weight_block_size not in (None, [128, 128]):
        return (
            "DeepSeekFp8 batch-invariant MoE requires weight_block_size=[128, 128], "
            f"got {weight_block_size}"
        )
    if with_bias:
        return "expert biases are not supported"
    if not get_moe_a2a_backend().is_none():
        return f"requires --moe-a2a-backend none, got {get_moe_a2a_backend().value}"
    if moe_runner_config.layer is not None and moe_runner_config.moe_ep_size > 1:
        return f"expert parallelism (ep_size={moe_runner_config.moe_ep_size}) is not supported"
    if (moe_runner_config.num_fused_shared_experts or 0) > 0:
        return "fused shared experts are not supported"
    if moe_runner_config.no_combine:
        return "no_combine is not supported"

    top_k = moe_runner_config.top_k or 0
    if moe_runner_config.apply_router_weight_on_input and top_k != 1:
        return f"apply_router_weight_on_input requires top_k=1, got {top_k}"

    for limit_name, limit_val in (
        ("gemm1_clamp_limit", moe_runner_config.gemm1_clamp_limit),
        ("swiglu_limit", moe_runner_config.swiglu_limit),
    ):
        if limit_val is not None and moe_runner_config.activation != "situ":
            fval = float(limit_val)
            if not (math.isfinite(fval) and fval > 0.0):
                return f"{limit_name}={limit_val} must be finite and positive"

    try:
        fi_act = flashinfer_bi_activation(moe_runner_config)
        fi_quant, fi_backend_cfg = _fi_quant_and_backend(mode)
        major, minor = torch.cuda.get_device_capability(dev_idx)
        fi_cfg = _build_fi_moe_config(
            moe_runner_config, fi_quant, fi_backend_cfg, fi_act
        )
        fi_backend_cfg.supported(major * 10 + minor, fi_cfg, raise_on_unsupported=True)
    except Exception as exc:
        return str(exc)
    return None


def flashinfer_bi_bf16_layer_unsupported_reason(
    *,
    moe_runner_config: MoeRunnerConfig,
    with_bias: bool,
    device: Optional[torch.device] = None,
) -> Optional[str]:
    """Compatibility wrapper for BF16 ``FusedMoE`` static checks."""
    return flashinfer_bi_layer_unsupported_reason(
        moe_runner_config=moe_runner_config,
        mode="bf16",
        with_bias=with_bias,
        device=device,
    )


def _upsert_nonpersistent_buffer(
    layer: torch.nn.Module, name: str, value: torch.Tensor
) -> torch.Tensor:
    """Register or update a ``persistent=False`` buffer on ``layer`` in place.

    Preserves buffer addresses across online weight updates (for captured CUDA
    graphs) while remaining visible to ``sglang_memory_saver`` via
    ``layer.named_buffers()``.
    """
    existing = layer._buffers.get(name)
    if (
        isinstance(existing, torch.Tensor)
        and existing.shape == value.shape
        and existing.dtype == value.dtype
        and existing.device == value.device
    ):
        if existing.data_ptr() != value.data_ptr():
            existing.copy_(value)
        return existing
    buf = value.clone(memory_format=torch.contiguous_format)
    layer.register_buffer(name, buf, persistent=False)
    return buf


class FlashInferBiLayerState:
    """Manages in-place W13 interleaving, symmetric restoration, and fixed-address
    derived buffers on a quantized or BF16 ``FusedMoE`` layer."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self._interleaved = False
        self._pending_post_load = False
        self._lock = threading.Lock()

    def prepare_after_loading(
        self,
        layer: torch.nn.Module,
        runner_config: MoeRunnerConfig,
        *,
        gate_up_interleaved: bool = False,
    ) -> None:
        from flashinfer.fused_moe import (
            BatchInvariantFp4Config,
            BatchInvariantFp8BlockConfig,
            BatchInvariantFp8PerTensorConfig,
            BatchInvariantW4A16Config,
        )

        fi_act = flashinfer_bi_activation(runner_config)
        fi_quant, _ = _fi_quant_and_backend(self.mode)
        gated = runner_config.is_gated

        with self._lock:
            self._pending_post_load = False
            if self.mode == "bf16":
                if gated and not self._interleaved:
                    interleave_w13_gate_up_inplace(layer.w13_weight.data)
                    self._interleaved = True
                return

            if self.mode == "fp8_per_tensor":
                w13_s = layer.w13_weight_scale.data.to(torch.float32).reshape(-1)
                if w13_s.numel() == 1:
                    w13_s = w13_s.expand(layer.w13_weight.shape[0])
                w2_s = layer.w2_weight_scale.data.to(torch.float32).reshape(-1)
                if w2_s.numel() == 1:
                    w2_s = w2_s.expand(layer.w2_weight.shape[0])
                sx = layer.w13_input_scale.data.max().to(torch.float32).reshape(1)
                si = layer.w2_input_scale.data.max().to(torch.float32).reshape(1)
                view = BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
                    layer.w13_weight.data,
                    w13_s.contiguous(),
                    layer.w2_weight.data,
                    w2_s.contiguous(),
                    w1_input_scale=sx.contiguous(),
                    w2_input_scale=si.contiguous(),
                    activation=fi_act,
                    inplace=not self._interleaved,
                    gate_first=gated and not self._interleaved,
                    prepared=self._interleaved,
                )
                self._interleaved = gated
                _upsert_nonpersistent_buffer(layer, "_fi_bi_s_w1", view["s_w1"])
                _upsert_nonpersistent_buffer(layer, "_fi_bi_s_w2", view["s_w2"])
                _upsert_nonpersistent_buffer(layer, "_fi_bi_s_x", view["s_x"])
                _upsert_nonpersistent_buffer(layer, "_fi_bi_s_inter", view["s_inter"])
                _upsert_nonpersistent_buffer(layer, "_fi_bi_m_x", view["m_x"])
                _upsert_nonpersistent_buffer(layer, "_fi_bi_m_inter", view["m_inter"])
                return

            if self.mode in ("deepseek_fp8", "mxfp8"):
                s1_src = layer.w13_weight_scale_inv.data
                s2_src = layer.w2_weight_scale_inv.data
                view = BatchInvariantFp8BlockConfig.prepare_quantized_weights(
                    layer.w13_weight.data,
                    s1_src.clone(memory_format=torch.contiguous_format),
                    layer.w2_weight.data,
                    s2_src.clone(memory_format=torch.contiguous_format),
                    quant=fi_quant,
                    activation=fi_act,
                    inplace=not self._interleaved,
                    gate_first=gated and not self._interleaved,
                    prepared=self._interleaved,
                )
                self._interleaved = gated
                _upsert_nonpersistent_buffer(layer, "_fi_bi_w13_sf", view["w1_sf"])
                _upsert_nonpersistent_buffer(layer, "_fi_bi_w2_sf", view["w2_sf"])
                return

            if self.mode in ("nvfp4_static", "nvfp4_per_token"):
                num_experts = layer.w13_weight.shape[0]
                s2_param = layer.w13_weight_scale_2.data.to(torch.float32)
                ratios: Optional[torch.Tensor] = None
                if s2_param.dim() == 2 and s2_param.shape[1] >= 2:
                    g1_gate, g1_up = s2_param[:, 0], s2_param[:, 1]
                    shared = torch.maximum(g1_gate, g1_up)
                    if not torch.equal(g1_gate, g1_up):
                        ratios = torch.stack([g1_gate, g1_up], dim=1) / shared[:, None]
                    g1_vec = shared.contiguous()
                else:
                    g1_vec = s2_param.reshape(-1).expand(num_experts).contiguous()
                g2_vec = (
                    layer.w2_weight_scale_2.data.to(torch.float32)
                    .reshape(-1)
                    .expand(num_experts)
                    .contiguous()
                )
                inter = "static" if self.mode == "nvfp4_static" else "per_token"
                inter_scales: Optional[torch.Tensor] = None
                if inter == "static":
                    w2_in = layer.w2_input_scale.data.to(torch.float32).reshape(-1)
                    if w2_in.numel() == num_experts:
                        a2_s = w2_in.contiguous()
                    elif w2_in.numel() == 1:
                        a2_s = w2_in.expand(num_experts).contiguous()
                    else:
                        start = layer.moe_ep_rank * num_experts
                        a2_s = w2_in[start : start + num_experts].contiguous()
                    inter_scales = torch.reciprocal(a2_s).contiguous()
                    _upsert_nonpersistent_buffer(layer, "_fi_bi_a2_scale", a2_s)
                    _upsert_nonpersistent_buffer(
                        layer, "_fi_bi_a2_gscale", inter_scales
                    )
                s1_src = layer.w13_weight_scale.data
                if ratios is not None:
                    s1_src = (
                        s1_src.unflatten(1, (2, -1))
                        .float()
                        .mul_(ratios[:, :, None, None])
                        .to(s1_src.dtype)
                        .flatten(1, 2)
                    )
                view = BatchInvariantFp4Config.prepare_quantized_weights(
                    layer.w13_weight.data.view(torch.uint8),
                    s1_src,
                    layer.w2_weight.data.view(torch.uint8),
                    layer.w2_weight_scale.data,
                    quant=fi_quant,
                    w1_global_scale=g1_vec,
                    w2_global_scale=g2_vec,
                    intermediate=inter,
                    intermediate_scales=inter_scales,
                    activation=fi_act,
                    inplace=not self._interleaved,
                    gate_first=gated and not self._interleaved,
                    prepared=self._interleaved,
                )
                self._interleaved = gated
                _upsert_nonpersistent_buffer(
                    layer, "_fi_bi_w13_sf", view["gemm1_weights_scale"]
                )
                _upsert_nonpersistent_buffer(
                    layer, "_fi_bi_w2_sf", view["gemm2_weights_scale"]
                )
                _upsert_nonpersistent_buffer(layer, "_fi_bi_g1", g1_vec)
                _upsert_nonpersistent_buffer(layer, "_fi_bi_g2", g2_vec)
                return

            assert self.mode in ("w4a16", "mxfp4_mxfp8", "mxfp4"), self.mode
            w13_u8 = layer.w13_weight.data.view(torch.uint8)
            s1_u8 = layer.w13_weight_scale.data.view(torch.uint8)
            if gated and gate_up_interleaved:
                if not self._interleaved:
                    w13_u8.copy_(torch.cat([w13_u8[:, 0::2], w13_u8[:, 1::2]], dim=1))
                s1_src = torch.cat([s1_u8[:, 0::2], s1_u8[:, 1::2]], dim=1).contiguous()
            else:
                s1_src = s1_u8.clone(memory_format=torch.contiguous_format)
            if self.mode == "w4a16":
                view = BatchInvariantW4A16Config.prepare_quantized_weights(
                    w13_u8,
                    s1_src,
                    layer.w2_weight.data.view(torch.uint8),
                    layer.w2_weight_scale.data.view(torch.uint8),
                    activation=fi_act,
                    inplace=not self._interleaved,
                    gate_first=gated and not self._interleaved,
                    prepared=self._interleaved,
                )
                _upsert_nonpersistent_buffer(layer, "_fi_bi_w13_sf", view["s1t"])
                _upsert_nonpersistent_buffer(layer, "_fi_bi_w2_sf", view["s2t"])
            else:
                view = BatchInvariantFp4Config.prepare_quantized_weights(
                    w13_u8,
                    s1_src,
                    layer.w2_weight.data.view(torch.uint8),
                    layer.w2_weight_scale.data.view(torch.uint8),
                    quant=fi_quant,
                    activation=fi_act,
                    inplace=not self._interleaved,
                    gate_first=gated and not self._interleaved,
                    prepared=self._interleaved,
                )
                _upsert_nonpersistent_buffer(
                    layer, "_fi_bi_w13_sf", view["gemm1_weights_scale"]
                )
                _upsert_nonpersistent_buffer(
                    layer, "_fi_bi_w2_sf", view["gemm2_weights_scale"]
                )
            self._interleaved = gated

    def restore_before_loading(
        self,
        layer: torch.nn.Module,
        runner_config: MoeRunnerConfig,
        *,
        gate_up_interleaved: bool = False,
    ) -> None:
        gated = runner_config.is_gated
        with self._lock:
            if not self._interleaved:
                return
            if gated:
                restore_w13_gate_up_inplace(layer.w13_weight.data)
                if gate_up_interleaved and self.mode in (
                    "w4a16",
                    "mxfp4_mxfp8",
                    "mxfp4",
                ):
                    w13_u8 = layer.w13_weight.data.view(torch.uint8)
                    half = w13_u8.shape[1] // 2
                    interleaved_pairs = (
                        torch.stack([w13_u8[:, :half], w13_u8[:, half:]], dim=2)
                        .flatten(1, 2)
                        .contiguous()
                    )
                    w13_u8.copy_(interleaved_pairs)
            self._interleaved = False

    def maybe_restore_for_param_load(
        self,
        layer: torch.nn.Module,
        param: torch.nn.Parameter,
        runner_config: MoeRunnerConfig,
        *,
        gate_up_interleaved: bool = False,
    ) -> None:
        if param is layer.w13_weight:
            self.restore_before_loading(
                layer, runner_config, gate_up_interleaved=gate_up_interleaved
            )
            with self._lock:
                self._pending_post_load = True
        elif "_parameters" in layer.__dict__ and any(
            param is p for p in layer._parameters.values()
        ):
            with self._lock:
                self._pending_post_load = True

    def build_quant_info(
        self, layer: torch.nn.Module
    ) -> FlashInferBatchInvariantMoeQuantInfo:
        if self._pending_post_load:
            raise RuntimeError(
                "FlashInfer batch-invariant MoE weights were modified without "
                "calling process_weights_after_loading()"
            )
        bufs = layer._buffers
        return FlashInferBatchInvariantMoeQuantInfo(
            w13_weight=layer.w13_weight,
            w2_weight=layer.w2_weight,
            mode=self.mode,
            w13_scale=bufs.get("_fi_bi_w13_sf", bufs.get("_fi_bi_s_w1")),
            w2_scale=bufs.get("_fi_bi_w2_sf", bufs.get("_fi_bi_s_w2")),
            s_x=bufs.get("_fi_bi_s_x"),
            s_inter=bufs.get("_fi_bi_s_inter"),
            m_x=bufs.get("_fi_bi_m_x"),
            m_inter=bufs.get("_fi_bi_m_inter"),
            g1_alpha=bufs.get("_fi_bi_g1"),
            g2_alpha=bufs.get("_fi_bi_g2"),
            a2_scale=bufs.get("_fi_bi_a2_scale"),
            a2_gscale=bufs.get("_fi_bi_a2_gscale"),
        )


class FlashInferBatchInvariantRunnerCore(DispatchMoeRunnerCore):
    """MoE runner core backed by FlashInfer's unified ``MoELayer`` BI backends."""

    def __init__(self, config: MoeRunnerConfig):
        super().__init__(config)
        self._fi_activation = flashinfer_bi_activation(config)
        self._layers: dict[tuple[torch.device, str], tuple[Any, Any]] = {}
        self._weights_key: Optional[tuple[Any, ...]] = None
        self._weights: Any = None

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.FLASHINFER_BATCH_INVARIANT

    def _get_layer(self, device: torch.device, mode: str) -> tuple[Any, Any]:
        cache_key = (device, mode)
        cached = self._layers.get(cache_key)
        if cached is None:
            from flashinfer.fused_moe import MoELayer

            fi_quant, fi_backend_cfg = _fi_quant_and_backend(mode)
            layer = MoELayer(
                _build_fi_moe_config(
                    self.config, fi_quant, fi_backend_cfg, self._fi_activation
                ),
                device=device,
            )
            cached = (layer, fi_quant)
            self._layers[cache_key] = cached
        return cached

    def _weight_pack(
        self, quant_info: FlashInferBatchInvariantMoeQuantInfo, fi_quant: Any
    ) -> Any:
        from flashinfer.fused_moe import (
            BatchInvariantBf16Config,
            BatchInvariantFp4Config,
            BatchInvariantFp8BlockConfig,
            BatchInvariantFp8PerTensorConfig,
            BatchInvariantW4A16Config,
            MoEWeightPack,
        )

        mode = quant_info.mode
        w1 = quant_info.w13_weight
        w2 = quant_info.w2_weight
        s1 = quant_info.w13_scale
        s2 = quant_info.w2_scale
        ptrs: tuple[Any, ...] = (
            mode,
            w1.data_ptr(),
            w2.data_ptr(),
            None if s1 is None else s1.data_ptr(),
            None if s2 is None else s2.data_ptr(),
            None if quant_info.s_x is None else quant_info.s_x.data_ptr(),
            None if quant_info.s_inter is None else quant_info.s_inter.data_ptr(),
            None if quant_info.m_x is None else quant_info.m_x.data_ptr(),
            None if quant_info.m_inter is None else quant_info.m_inter.data_ptr(),
            None if quant_info.g1_alpha is None else quant_info.g1_alpha.data_ptr(),
            None if quant_info.g2_alpha is None else quant_info.g2_alpha.data_ptr(),
            None if quant_info.a2_scale is None else quant_info.a2_scale.data_ptr(),
            None if quant_info.a2_gscale is None else quant_info.a2_gscale.data_ptr(),
        )
        if ptrs == self._weights_key:
            return self._weights

        pack = MoEWeightPack({})
        if mode == "bf16":
            view = BatchInvariantBf16Config.prepare_weights(
                w1, w2, activation=self._fi_activation, prepared=True
            )
            pack.prepare_for(BatchInvariantBf16Config.BACKEND_KEY, view)
        elif mode == "fp8_per_tensor":
            assert (
                s1 is not None
                and s2 is not None
                and quant_info.s_x is not None
                and quant_info.s_inter is not None
                and quant_info.m_x is not None
                and quant_info.m_inter is not None
            )
            view = BatchInvariantFp8PerTensorConfig.prepare_quantized_weights(
                w1,
                s1,
                w2,
                s2,
                w1_input_scale=quant_info.s_x,
                w2_input_scale=quant_info.s_inter,
                w1_input_scale_inv=quant_info.m_x,
                w2_input_scale_inv=quant_info.m_inter,
                activation=self._fi_activation,
                prepared=True,
            )
            pack.prepare_for(BatchInvariantFp8PerTensorConfig.BACKEND_KEY, view)
        elif mode in ("deepseek_fp8", "mxfp8"):
            assert s1 is not None and s2 is not None
            view = BatchInvariantFp8BlockConfig.prepare_quantized_weights(
                w1,
                s1,
                w2,
                s2,
                quant=fi_quant,
                activation=self._fi_activation,
                prepared=True,
            )
            pack.prepare_for(BatchInvariantFp8BlockConfig.BACKEND_KEY, view)
        elif mode == "w4a16":
            assert s1 is not None and s2 is not None
            view = BatchInvariantW4A16Config.prepare_quantized_weights(
                w1.view(torch.uint8),
                s1,
                w2.view(torch.uint8),
                s2,
                activation=self._fi_activation,
                prepared=True,
            )
            pack.prepare_for(BatchInvariantW4A16Config.BACKEND_KEY, view)
        elif mode in ("mxfp4", "mxfp4_mxfp8"):
            assert s1 is not None and s2 is not None
            view = BatchInvariantFp4Config.prepare_quantized_weights(
                w1.view(torch.uint8),
                s1.view(torch.uint8),
                w2.view(torch.uint8),
                s2.view(torch.uint8),
                quant=fi_quant,
                activation=self._fi_activation,
                prepared=True,
            )
            pack.prepare_for(BatchInvariantFp4Config.BACKEND_KEY, view)
        else:
            assert mode in ("nvfp4_static", "nvfp4_per_token"), mode
            assert (
                s1 is not None
                and s2 is not None
                and quant_info.g1_alpha is not None
                and quant_info.g2_alpha is not None
            )
            inter = "static" if mode == "nvfp4_static" else "per_token"
            view = BatchInvariantFp4Config.prepare_quantized_weights(
                w1.view(torch.uint8),
                s1.view(torch.uint8),
                w2.view(torch.uint8),
                s2.view(torch.uint8),
                quant=fi_quant,
                w1_global_scale=quant_info.g1_alpha,
                w2_global_scale=quant_info.g2_alpha,
                intermediate=inter,
                intermediate_scales=quant_info.a2_gscale if inter == "static" else None,
                intermediate_scales_inv=(
                    quant_info.a2_scale if inter == "static" else None
                ),
                activation=self._fi_activation,
                prepared=True,
            )
            pack.prepare_for(BatchInvariantFp4Config.BACKEND_KEY, view)
        self._weights_key, self._weights = ptrs, pack
        return pack

    def _pack_activations(
        self,
        hidden_states: torch.Tensor,
        quant_info: FlashInferBatchInvariantMoeQuantInfo,
        fi_quant: Any,
    ) -> tuple[torch.Tensor, Any]:
        mode = quant_info.mode
        x = hidden_states.contiguous()
        if mode == "fp8_per_tensor":
            from flashinfer.fused_moe import BatchInvariantFp8PerTensorConfig

            assert quant_info.m_x is not None
            return BatchInvariantFp8PerTensorConfig.prepare_activations(
                x, hidden_states_scale_global=quant_info.m_x
            )
        if mode == "mxfp8":
            from flashinfer.fused_moe import BatchInvariantFp8BlockConfig

            return BatchInvariantFp8BlockConfig.prepare_activations(x, quant=fi_quant)
        if mode == "mxfp4_mxfp8":
            from flashinfer.fused_moe import BatchInvariantFp4Config

            return BatchInvariantFp4Config.prepare_activations(x, quant=fi_quant)
        return x, None

    @torch.compiler.disable
    def run_from_dispatch(
        self,
        dispatch_output: DispatchOutput,
        quant_info: MoeQuantInfo,
        runner_config: MoeRunnerConfig,
        hooks: Any = None,
    ) -> CombineInput:
        from flashinfer.fused_moe import MoEActivationPack, RoutingInputMode

        assert hooks is None, (
            "FlashInferBatchInvariantRunnerCore does not support MoE LoRA hooks"
        )
        assert isinstance(dispatch_output, StandardDispatchOutput)
        assert isinstance(quant_info, FlashInferBatchInvariantMoeQuantInfo)

        hidden_states = dispatch_output.hidden_states
        num_tokens = hidden_states.shape[0]
        if num_tokens == 0:
            return StandardCombineInput(hidden_states=torch.empty_like(hidden_states))

        topk_output = dispatch_output.topk_output
        if TopKOutputChecker.format_is_bypassed(topk_output):
            topk_output = topk_output.to_standard()
        topk_weights, topk_ids = topk_output.topk_weights, topk_output.topk_ids

        topk_weights_f32 = topk_weights.to(torch.float32)
        if runner_config.apply_router_weight_on_input:
            assert topk_weights_f32.dim() == 2 and topk_weights_f32.shape[-1] == 1, (
                "apply_router_weight_on_input requires top_k=1"
            )
            hidden_states = hidden_states * topk_weights_f32.to(hidden_states.dtype)
            token_final_scales = torch.ones_like(topk_weights_f32)
        else:
            token_final_scales = topk_weights_f32.contiguous()

        layer, fi_quant = self._get_layer(hidden_states.device, quant_info.mode)
        act_q, act_scale = self._pack_activations(hidden_states, quant_info, fi_quant)
        result = layer(
            MoEActivationPack(
                act_q,
                act_scale,
                topk_ids=topk_ids.to(torch.int32).contiguous(),
                topk_weights=token_final_scales,
                routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
            ),
            self._weight_pack(quant_info, fi_quant),
        )
        return StandardCombineInput(hidden_states=result)
