"""Mutable Gated DeltaNet implementation.

This is the only model source file changed by idea implementations and the
inner evolution loop. The seed deliberately preserves LLM Foundry's supplied
GDN behavior; research ideas evolve subclasses from this starting point.
"""

from __future__ import annotations

import math
from typing import Any

from composer.utils import dist
from einops import rearrange
from fla.ops.gated_delta_rule import (
    chunk_gated_delta_rule,
    fused_recurrent_gated_delta_rule,
)
from llmfoundry.models.layers.attention import (
    Qwen3NextGatedDeltaNet,
    _apply_sigmoid_gate_fp32,
)
import torch
from torch.nn import functional as F


class AutoresearchGatedDeltaNet(Qwen3NextGatedDeltaNet):
    """GDN with bounded, content-dependent modulation of scalar decay."""

    def __init__(self, config: Any, layer_idx: int | None = None) -> None:
        # Dense Gigar exposes the GDN dimensions but not these GigaMix defaults.
        # Keep them here because gate behavior and initialization are part of
        # the mutable research implementation.
        config.linear_gating_type = getattr(
            config,
            "linear_gating_type",
            "gated_rmsnorm",
        )
        config.linear_sigmoid_gate_scale = getattr(
            config,
            "linear_sigmoid_gate_scale",
            1.0,
        )
        config.linear_conv_init_std = getattr(
            config,
            "linear_conv_init_std",
            0.006,
        )
        config.linear_use_legacy_qkvz_layout = getattr(
            config,
            "linear_use_legacy_qkvz_layout",
            False,
        )
        super().__init__(config=config, layer_idx=layer_idx)

        input_std = 1 / math.sqrt(config.hidden_size)
        self.ba_proj._init_std = input_std
        if self.use_legacy_qkvz_layout:
            self.qkvz_proj._init_std = input_std
        else:
            self.qkv_proj._init_std = input_std
            self.z_proj._init_std = input_std

        output_std = input_std
        if config.init_type == "dclm" and layer_idx is not None and layer_idx >= 0:
            output_std /= math.sqrt(2 * (layer_idx + 1))
        elif config.init_type == "olmo3":
            output_std /= math.sqrt(2 * config.num_hidden_layers)
        self.o_proj._init_std = output_std

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Any = None,
        position_ids: Any = None,
        past_key_value: Any = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cu_seqlens: Any = None,
        max_seqlen: Any = None,
        logical_batch_size: int | None = None,
        is_left_padded_eval: bool = False,
    ):
        """Run the inherited GDN path with a bounded per-head log-decay.

        ``1 + a / (1 + abs(a))`` is strictly positive, nonconstant, and
        bounded in ``(0, 2)``. Thus each log-decay is always negative and its
        magnitude is at most twice the learned positive base rate
        ``exp(A_log) * softplus(dt_bias)``. At ``a = 0`` it exactly preserves
        that base rate. Relative to the inherited arctangent response, this
        rational response gives a smaller multiplier for ``a > 1`` while
        retaining a unit slope at the origin, testing stronger protection
        against the positive-gate contraction tail without a dead gate.
        """
        assert not use_cache and past_key_value is None, (
            "AutoresearchGatedDeltaNet does not support cache and past_key_value"
        )
        batch_size, q_len, _ = hidden_states.shape
        mode = "fused_recurrent" if q_len <= 64 and self.sp_size == 1 else "chunk"
        if self.training:
            assert mode == "chunk", "Only chunk mode is supported in training."

        hidden_states = self.apply_mask_to_padding_states(hidden_states, attention_mask)
        sp_group = dist.get_sp_group()
        is_sp_active = self.sp_size > 1 and self.training

        projected_states_ba = self.ba_proj(hidden_states)
        if self.use_legacy_qkvz_layout:
            projected_states_qkvz = self.qkvz_proj(hidden_states)
        else:
            projected_states_qkv = self.qkv_proj(hidden_states)
            projected_states_z = self.z_proj(hidden_states)

        cp_context = (
            self._build_cp_context(
                batch_size=batch_size,
                local_q_len=q_len,
                cu_seqlens=cu_seqlens,
                sp_group=sp_group,
                device=hidden_states.device,
            )
            if is_sp_active
            else None
        )

        if self.use_legacy_qkvz_layout:
            q, k, v, z, b, a = self.fix_query_key_value_ordering_legacy(
                projected_states_qkvz, projected_states_ba
            )
            query = rearrange(q, "... h d -> ... (h d)")
            key = rearrange(k, "... h d -> ... (h d)")
            value = rearrange(v, "... h d -> ... (h d)")
            q, _ = self.q_conv1d(query, cp_context=cp_context, cu_seqlens=cu_seqlens)
            k, _ = self.k_conv1d(key, cp_context=cp_context, cu_seqlens=cu_seqlens)
            v, _ = self.v_conv1d(value, cp_context=cp_context, cu_seqlens=cu_seqlens)
            q = rearrange(q, "... (h d) -> ... h d", d=self.head_dim)
            k = rearrange(k, "... (h d) -> ... h d", d=self.head_dim)
            v = rearrange(v, "... (h d) -> ... h d", d=self.head_v_dim)
        else:
            qkv, _ = self.qkv_conv1d(
                projected_states_qkv, cp_context=cp_context, cu_seqlens=cu_seqlens
            )
            q, k, v, z, b, a = self.fix_query_key_value_ordering(
                qkv, projected_states_z, projected_states_ba
            )

        b.sigmoid_()
        base_rate = self.A_log.float().exp() * F.softplus(self.dt_bias.float())
        modulation = 1.0 + a.float() / (1.0 + a.float().abs())
        g = -base_rate * modulation

        if mode == "chunk":
            if self.num_v_heads // self.num_heads > 1:
                q = q.repeat_interleave(self.num_v_heads // self.num_heads, dim=2)
                k = k.repeat_interleave(self.num_v_heads // self.num_heads, dim=2)
            o, _ = chunk_gated_delta_rule(
                q=q.contiguous(),
                k=k.contiguous(),
                v=v.contiguous(),
                g=g.contiguous(),
                beta=b,
                output_final_state=use_cache,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu_seqlens,
                cp_context=cp_context,
            )
        else:
            o, _ = fused_recurrent_gated_delta_rule(
                q=q.contiguous(),
                k=k.contiguous(),
                v=v.contiguous(),
                g=g.contiguous(),
                beta=b,
                output_final_state=use_cache,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu_seqlens,
            )

        if is_sp_active:
            expected_size = (batch_size, q_len, self.num_v_heads, self.head_v_dim)
            if o.size() != expected_size:
                raise ValueError(
                    f"attn_output should be of size {expected_size}, but is {o.size()}"
                )

        if self.linear_gating_type == "gated_rmsnorm":
            o = self.o_norm(o, z)
            o = rearrange(o, "b t h d -> b t (h d)")
        elif self.linear_gating_type in (
            "gated_rmsnorm_sigmoid",
            "gated_rmsnorm_sigmoid_zero_centered",
        ):
            o = self.o_norm(o, z)
            if self.linear_sigmoid_gate_scale != 1.0:
                o = o * self.linear_sigmoid_gate_scale
            o = rearrange(o, "b t h d -> b t (h d)")
        elif self.linear_gating_type == "sigmoid_gate":
            o = rearrange(o, "b t h d -> b t (h d)").contiguous()
            z = rearrange(z, "b t h d -> b t (h d)").contiguous()
            o = _apply_sigmoid_gate_fp32(o, z * self.linear_sigmoid_gate_scale)
        o = self.o_proj(o)
        if attention_mask is not None:
            o = self.apply_mask_to_padding_states(o, attention_mask)
        return o, None, past_key_value
