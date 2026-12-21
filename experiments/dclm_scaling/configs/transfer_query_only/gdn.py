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
    FusedG,
    Qwen3NextGatedDeltaNet,
    _apply_sigmoid_gate_fp32,
)
import torch
from torch.nn import functional as F


class AutoresearchGatedDeltaNet(Qwen3NextGatedDeltaNet):
    """Query-only ablation of idea 0005."""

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
        """Inject 0005 query innovation, keeping canonical decay."""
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
            raw_q = q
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
            raw_qkv = projected_states_qkv.view(
                *projected_states_qkv.shape[:-1],
                self.num_heads,
                2 * self.head_dim
                + self.head_v_dim * self.num_v_heads // self.num_heads,
            )
            raw_q = raw_qkv[..., : self.head_dim]
            qkv, _ = self.qkv_conv1d(
                projected_states_qkv, cp_context=cp_context, cu_seqlens=cu_seqlens
            )
            q, k, v, z, b, a = self.fix_query_key_value_ordering(
                qkv, projected_states_z, projected_states_ba
            )

        # Keep query routing separate from state writes: the current-token
        # projection bypasses the causal convolution, while keys and values stay
        # filtered. Normalize each route before mixing so a high-norm projection
        # cannot erase the other route before the kernel's existing L2 norm.
        #
        # Only inject the part of the raw direction that the convolution did
        # not retain. Its component parallel to ``filtered_query`` would only
        # rescale that direction and is therefore removed by the kernel's L2
        # normalization. The orthogonal residual instead gives the read a
        # direction-changing path precisely when local transport has changed
        # the current-token selecting feature. The learned decay signal still
        # chooses the strength of this stateless, causal contribution.
        filtered_query = F.normalize(q, dim=-1)
        raw_query = F.normalize(raw_q, dim=-1)
        raw_parallel = (raw_query * filtered_query).sum(dim=-1, keepdim=True)
        raw_innovation = raw_query - raw_parallel * filtered_query
        raw_query_weight = a.sigmoid().unsqueeze(-1)
        # ``normalize`` is promoted to fp32 by autocast, whereas the recurrent
        # Triton kernel requires q to match the bf16 key/value state dtype.
        # Keep the numerically stable route mixing above, then restore the
        # convolution output dtype at the kernel boundary.
        q = (filtered_query + raw_query_weight * raw_innovation).to(dtype=q.dtype)

        b.sigmoid_()
        g = FusedG.apply(a, self.A_log, self.dt_bias)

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
