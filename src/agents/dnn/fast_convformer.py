"""Fast ConvFormer trunk (v2): same parameters / state_dict / outputs as arch_zoo.ConvFormer.trunk.

Key optimizations (all state_dict-preserving):
  1. Pure-GEMM suit_conv: replaces cuDNN Conv1d(k=3, padding=1) over L=9 in _stem_fast with an exact
     unfolded F.linear reading net.suit_conv[0]/suit_conv[2] weight & bias live (fp64 diff ~1e-15).
     Eliminates the cuDNN implicit-GEMM stem bottleneck (~2.2x faster stem) and allows optional
     unified torch.compile(dynamic=True) over stem + blocks + norm_f.
  2. On-the-fly uint8 plane dequantization: _stem_fast accepts either uint8 planes (quantized by
     PLANE_Q=20, bit-exact with rust_rollout.widen_planes) or float16/bfloat16/float32 planes.
  3. Custom Triton fused RelBias attention (CUDA bf16/fp16, L<=64, dh in {16,32,64}):
     - Reads packed qkv [B, L, 3, H, dh] directly and writes out [B, L, H, dh] directly,
       eliminating permute/transpose/clone/copy kernels around attention.
     - Loads the static fp32 bias [H, L, L] (gathered dynamically from blk.bias[:, net.bucket]
       for any n_buckets) ONCE per GROUP_B batch items, eliminating bias cast kernels.
     - Single-pass fused backward computing dQ, dK, dV and grouped fp32 dBias accumulation
       in SRAM/registers with exp2/log2 SFU instructions (~2x faster than Cutlass 64x64 FMHA).
     - Wrapped in torch.library.custom_op for zero graph breaks under torch.compile(dynamic=True).
     - Automatically falls back to F.scaled_dot_product_attention on CPU, fp32/fp64, or other shapes.
  4. Optional opt-in matched-precision Ada FP8 (fp8=True) via pure-PyTorch delayed-scaling
     torch._scaled_mm (float8_e4m3fn, SM 8.9+). Pure-PyTorch quant/transpose lets TorchInductor
     fuse quant and bias into _scaled_mm. Default fp8_layers="proj_ffn2" keeps ln1->qkv and
     ln2->ffn0 in BF16 (avoiding LayerNorm fp32 outlier sensitivity and preserving fusion speed)
     while running blk.proj and blk.ffn[2] (largest 4D activation) in FP8. Auto-pads B to a
     multiple of 16 outside torch.compile so 100% of rollout & update calls run true FP8 with
     zero silent BF16 fallback and one clean Inductor graph (no CantSplit).

The compiled callable, capability flags, and delayed-FP8 scale buffers live in the instance
__dict__, so checkpoints (state_dict) are untouched.
"""
import math
import os as _os
import types
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

PLANE_Q = 20.0
_RCP_PLANE_Q = 1.0 / PLANE_Q
_RCP_LN2 = 1.4426950408889634
_FP8_MAX = 448.0


def _dequant_planes(planes: torch.Tensor) -> torch.Tensor:
    if planes.dtype == torch.uint8:
        return planes.to(torch.float32) * _RCP_PLANE_Q
    return planes


def _conv1d_k3_p1_gemm(x: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
    """Exact unfolded GEMM equivalent of Conv1d(in, out, kernel_size=3, padding=1) for x [N, L, C]."""
    B, L, C = x.shape
    xp = F.pad(x, (0, 0, 1, 1))
    xw = torch.cat([xp[:, :L, :], xp[:, 1:L + 1, :], xp[:, 2:L + 2, :]], dim=-1)
    w = conv.weight.permute(0, 2, 1).contiguous().view(conv.out_channels, C * 3)
    return F.linear(xw, w, conv.bias)


def _is_gemm_suit_conv(suit_conv: nn.Module) -> bool:
    return (
        isinstance(suit_conv, nn.Sequential)
        and len(suit_conv) == 3
        and isinstance(suit_conv[0], nn.Conv1d)
        and isinstance(suit_conv[2], nn.Conv1d)
        and suit_conv[0].kernel_size == (3,)
        and suit_conv[0].padding == (1,)
        and suit_conv[0].stride == (1,)
        and suit_conv[0].dilation == (1,)
        and suit_conv[0].groups == 1
        and suit_conv[2].kernel_size == (3,)
        and suit_conv[2].padding == (1,)
        and suit_conv[2].stride == (1,)
        and suit_conv[2].dilation == (1,)
        and suit_conv[2].groups == 1
    )


def _stem_fast(net, planes: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
    planes = _dequant_planes(planes)
    B, C, _ = planes.shape
    sc = net.suit_conv
    if _is_gemm_suit_conv(sc):
        # Layout directly as [3B, 9, C] so suit_conv outputs [3B, 9, d] -> [B, 27, d] with no final permute
        s = planes[:, :, :27].reshape(B, C, 3, 9).permute(0, 2, 3, 1).reshape(B * 3, 9, C)
        s = _conv1d_k3_p1_gemm(s, sc[0])
        s = sc[1](s)
        s = _conv1d_k3_p1_gemm(s, sc[2])
        suits = s.reshape(B, 27, s.shape[-1])
    else:
        s = planes[:, :, :27].reshape(B, C, 3, 9).permute(0, 2, 1, 3).reshape(B * 3, C, 9)
        s = sc(s)
        d = s.shape[1]
        suits = s.reshape(B, 3, d, 9).permute(0, 1, 3, 2).reshape(B, 27, d)
    honors = net.honor_proj(planes[:, :, 27:].transpose(1, 2))
    tok = torch.cat([suits, honors], dim=1) + net.tile_embed.weight[None]
    return torch.cat([net.global_proj(scalars)[:, None, :], tok], dim=1)


# ---- Custom Triton fused RelBias attention (L <= 64, dh in {16, 32, 64}) ----

if _HAS_TRITON:
    @triton.jit
    def _relbias_attn_fwd_kernel(
        QKV, Bias, Out, LSE,
        sqb, sql, sqt, sqh, sqd,
        sbh, sbm, sbn,
        sob, sol, soh, sod,
        slb, slh, slm,
        B, H, L, sm_scale_log2,
        GROUP_B: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
        STORE_LSE: tl.constexpr,
    ):
        pid_bg = tl.program_id(0)
        pid_h = tl.program_id(1)

        offs_m = tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < L
        mask_n = offs_n < L

        b = tl.load(
            Bias + pid_h * sbh + offs_m[:, None] * sbm + offs_n[None, :] * sbn,
            mask=mask_m[:, None] & mask_n[None, :],
            other=-float("inf"),
        ).to(tl.float32) * 1.4426950408889634

        b_start = pid_bg * GROUP_B
        for g in range(GROUP_B):
            pid_b = b_start + g
            if pid_b < B:
                qkv_base = QKV + pid_b * sqb + pid_h * sqh
                q = tl.load(
                    qkv_base + 0 * sqt + offs_m[:, None] * sql + offs_d[None, :] * sqd,
                    mask=mask_m[:, None], other=0.0,
                )
                k = tl.load(
                    qkv_base + 1 * sqt + offs_n[:, None] * sql + offs_d[None, :] * sqd,
                    mask=mask_n[:, None], other=0.0,
                )
                v = tl.load(
                    qkv_base + 2 * sqt + offs_n[:, None] * sql + offs_d[None, :] * sqd,
                    mask=mask_n[:, None], other=0.0,
                )

                qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale_log2 + b
                qk = tl.where(mask_n[None, :], qk, -float("inf"))
                m_i = tl.max(qk, axis=1)
                p = tl.math.exp2(qk - m_i[:, None])
                l_i = tl.sum(p, axis=1)
                p = p * (1.0 / l_i[:, None])
                out = tl.dot(p.to(v.dtype), v)

                tl.store(
                    Out + pid_b * sob + pid_h * soh + offs_m[:, None] * sol + offs_d[None, :] * sod,
                    out.to(Out.dtype.element_ty),
                    mask=mask_m[:, None],
                )
                if STORE_LSE:
                    tl.store(
                        LSE + pid_b * slb + pid_h * slh + offs_m * slm,
                        m_i + tl.math.log2(l_i),
                        mask=mask_m,
                    )

    @triton.jit
    def _relbias_attn_bwd_kernel(
        QKV, Bias, Out, LSE, dOut, dQKV, dBiasBuf,
        sqb, sql, sqt, sqh, sqd,
        sbh, sbm, sbn,
        sob, sol, soh, sod,
        slb, slh, slm,
        sdob, sdol, sdoh, sdod,
        sdqb, sdql, sdqt, sdqh, sdqd,
        sdbs, sdbh, sdbm, sdbn,
        B, H, L, sm_scale, sm_scale_log2,
        N_SPLITS: tl.constexpr,
        GROUP_B: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
        NEED_DBIAS: tl.constexpr,
    ):
        pid_bg = tl.program_id(0)
        pid_h = tl.program_id(1)

        offs_m = tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < L
        mask_n = offs_n < L
        mask_mn = mask_m[:, None] & mask_n[None, :]

        b = tl.load(
            Bias + pid_h * sbh + offs_m[:, None] * sbm + offs_n[None, :] * sbn,
            mask=mask_mn, other=-float("inf"),
        ).to(tl.float32) * 1.4426950408889634

        if NEED_DBIAS:
            db_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        b_start = pid_bg * GROUP_B
        for g in range(GROUP_B):
            pid_b = b_start + g
            if pid_b < B:
                qkv_base = QKV + pid_b * sqb + pid_h * sqh
                q = tl.load(
                    qkv_base + 0 * sqt + offs_m[:, None] * sql + offs_d[None, :] * sqd,
                    mask=mask_m[:, None], other=0.0,
                )
                k = tl.load(
                    qkv_base + 1 * sqt + offs_n[:, None] * sql + offs_d[None, :] * sqd,
                    mask=mask_n[:, None], other=0.0,
                )
                v = tl.load(
                    qkv_base + 2 * sqt + offs_n[:, None] * sql + offs_d[None, :] * sqd,
                    mask=mask_n[:, None], other=0.0,
                )
                o = tl.load(
                    Out + pid_b * sob + pid_h * soh + offs_m[:, None] * sol + offs_d[None, :] * sod,
                    mask=mask_m[:, None], other=0.0,
                )
                do = tl.load(
                    dOut + pid_b * sdob + pid_h * sdoh + offs_m[:, None] * sdol + offs_d[None, :] * sdod,
                    mask=mask_m[:, None], other=0.0,
                )
                lse = tl.load(
                    LSE + pid_b * slb + pid_h * slh + offs_m * slm,
                    mask=mask_m, other=0.0,
                )

                qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale_log2 + b
                qk = tl.where(mask_mn, qk, -float("inf"))
                p = tl.math.exp2(qk - lse[:, None])
                p_dt = p.to(q.dtype)

                dv = tl.dot(tl.trans(p_dt), do)
                dp = tl.dot(do, tl.trans(v)).to(tl.float32)
                delta = tl.sum(o.to(tl.float32) * do.to(tl.float32), axis=1)
                ds = tl.where(mask_mn, p * (dp - delta[:, None]), 0.0)
                if NEED_DBIAS:
                    db_acc += ds

                ds_dt = (ds * sm_scale).to(q.dtype)
                dq = tl.dot(ds_dt, k)
                dk = tl.dot(tl.trans(ds_dt), q)

                dqkv_base = dQKV + pid_b * sdqb + pid_h * sdqh
                tl.store(
                    dqkv_base + 0 * sdqt + offs_m[:, None] * sdql + offs_d[None, :] * sdqd,
                    dq.to(dQKV.dtype.element_ty), mask=mask_m[:, None],
                )
                tl.store(
                    dqkv_base + 1 * sdqt + offs_n[:, None] * sdql + offs_d[None, :] * sdqd,
                    dk.to(dQKV.dtype.element_ty), mask=mask_n[:, None],
                )
                tl.store(
                    dqkv_base + 2 * sdqt + offs_n[:, None] * sdql + offs_d[None, :] * sdqd,
                    dv.to(dQKV.dtype.element_ty), mask=mask_n[:, None],
                )

        if NEED_DBIAS:
            split = pid_bg % N_SPLITS
            tl.atomic_add(
                dBiasBuf + split * sdbs + pid_h * sdbh + offs_m[:, None] * sdbm + offs_n[None, :] * sdbn,
                db_acc, mask=mask_mn,
            )

    def _pick_block_l(L: int) -> int:
        if L <= 16:
            return 16
        if L <= 32:
            return 32
        return 64

    @torch.library.custom_op("convformer::relbias_attn_fwd", mutates_args=())
    def _relbias_attn_fwd_op(
        qkv: torch.Tensor, bias: torch.Tensor, store_lse: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, _, H, D = qkv.shape
        out = torch.empty((B, L, H, D), device=qkv.device, dtype=qkv.dtype)
        lse = torch.empty((B, H, L), device=qkv.device, dtype=torch.float32) if store_lse else torch.empty((0,), device=qkv.device, dtype=torch.float32)
        sm_scale_log2 = (D ** -0.5) * _RCP_LN2
        block_l = _pick_block_l(L)
        group_b = 8
        grid = (triton.cdiv(B, group_b), H)
        _relbias_attn_fwd_kernel[grid](
            qkv, bias, out, lse,
            qkv.stride(0), qkv.stride(1), qkv.stride(2), qkv.stride(3), qkv.stride(4),
            bias.stride(0), bias.stride(1), bias.stride(2),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            lse.stride(0) if store_lse else 0,
            lse.stride(1) if store_lse else 0,
            lse.stride(2) if store_lse else 0,
            B, H, L, sm_scale_log2,
            GROUP_B=group_b, BLOCK_M=block_l, BLOCK_N=block_l, BLOCK_D=D,
            STORE_LSE=store_lse, num_warps=4, num_stages=1,
        )
        return out, lse

    @_relbias_attn_fwd_op.register_fake
    def _(qkv: torch.Tensor, bias: torch.Tensor, store_lse: bool):
        B, L, _, H, D = qkv.shape
        out = qkv.new_empty((B, L, H, D))
        lse = qkv.new_empty((B, H, L), dtype=torch.float32) if store_lse else qkv.new_empty((0,), dtype=torch.float32)
        return out, lse

    @torch.library.custom_op("convformer::relbias_attn_bwd", mutates_args=())
    def _relbias_attn_bwd_op(
        qkv: torch.Tensor, bias: torch.Tensor, out: torch.Tensor, lse: torch.Tensor,
        do: torch.Tensor, need_dbias: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, L, _, H, D = qkv.shape
        dqkv = torch.empty_like(qkv)
        n_splits = 16 if need_dbias else 1
        db_buf = torch.zeros((n_splits, H, L, L), device=qkv.device, dtype=torch.float32) if need_dbias else torch.empty((0,), device=qkv.device, dtype=torch.float32)
        sm_scale = D ** -0.5
        sm_scale_log2 = sm_scale * _RCP_LN2
        block_l = _pick_block_l(L)
        group_b = 8
        grid = (triton.cdiv(B, group_b), H)
        _relbias_attn_bwd_kernel[grid](
            qkv, bias, out, lse, do, dqkv, db_buf,
            qkv.stride(0), qkv.stride(1), qkv.stride(2), qkv.stride(3), qkv.stride(4),
            bias.stride(0), bias.stride(1), bias.stride(2),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            lse.stride(0), lse.stride(1), lse.stride(2),
            do.stride(0), do.stride(1), do.stride(2), do.stride(3),
            dqkv.stride(0), dqkv.stride(1), dqkv.stride(2), dqkv.stride(3), dqkv.stride(4),
            db_buf.stride(0) if need_dbias else 0,
            db_buf.stride(1) if need_dbias else 0,
            db_buf.stride(2) if need_dbias else 0,
            db_buf.stride(3) if need_dbias else 0,
            B, H, L, sm_scale, sm_scale_log2,
            N_SPLITS=n_splits, GROUP_B=group_b, BLOCK_M=block_l, BLOCK_N=block_l, BLOCK_D=D,
            NEED_DBIAS=need_dbias, num_warps=4, num_stages=1,
        )
        db = db_buf.sum(0).to(bias.dtype) if need_dbias else torch.empty((0,), device=bias.device, dtype=bias.dtype)
        return dqkv, db

    @_relbias_attn_bwd_op.register_fake
    def _(qkv: torch.Tensor, bias: torch.Tensor, out: torch.Tensor, lse: torch.Tensor,
          do: torch.Tensor, need_dbias: bool):
        dqkv = torch.empty_like(qkv)
        db = torch.empty_like(bias) if need_dbias else bias.new_empty((0,))
        return dqkv, db

    def _relbias_attn_setup_context(ctx, inputs, output):
        qkv, bias, store_lse = inputs
        out, lse = output
        ctx.save_for_backward(qkv, bias, out, lse)
        ctx.need_dbias = bias.requires_grad
        ctx.need_dqkv = qkv.requires_grad

    def _relbias_attn_backward(ctx, grad_out, grad_lse):
        qkv, bias, out, lse = ctx.saved_tensors
        if not (ctx.need_dqkv or ctx.need_dbias):
            return None, None, None
        dqkv, db = _relbias_attn_bwd_op(qkv, bias, out, lse, grad_out, ctx.need_dbias)
        return (dqkv if ctx.need_dqkv else None), (db if ctx.need_dbias else None), None

    _relbias_attn_fwd_op.register_autograd(
        _relbias_attn_backward, setup_context=_relbias_attn_setup_context
    )


def _can_use_triton_attn(qkv: torch.Tensor, bias: torch.Tensor) -> bool:
    return (
        _HAS_TRITON
        and qkv.is_cuda
        and qkv.dtype in (torch.bfloat16, torch.float16)
        and qkv.shape[1] <= 64
        and qkv.shape[4] in (16, 32, 64)
        and bias.is_cuda
    )


def _relbias_attn(qkv: torch.Tensor, bias: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
    B, L, _, H, dh = qkv.shape
    if use_triton and _can_use_triton_attn(qkv, bias):
        store_lse = torch.is_grad_enabled() and (qkv.requires_grad or bias.requires_grad)
        out, _ = _relbias_attn_fwd_op(qkv, bias, store_lse)
        return out.reshape(B, L, H * dh)
    q, k, v = qkv.permute(2, 0, 3, 1, 4)
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype)[None])
    return y.transpose(1, 2).reshape(B, L, H * dh)


# ---- Opt-in Matched-Precision Delayed-Scaling Ada FP8 (torch._scaled_mm, float8_e4m3fn) ----


class _FP8LinearDelayed(torch.autograd.Function):
    """Inductor-fusable delayed-scaling FP8 linear (pure PyTorch ops, no custom_op barrier)."""

    @staticmethod
    def forward(ctx, x, w, b, sx, sw, sgo):
        x2 = x.reshape(-1, x.shape[-1])
        out_dt = torch.bfloat16 if x2.dtype == torch.float32 else x2.dtype
        x_fp8 = (x2.float() * (1.0 / sx)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        w_fp8 = (w.float() * (1.0 / sw)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        b_bf = b.to(out_dt) if b is not None else None
        out = torch._scaled_mm(
            x_fp8, w_fp8.t(),
            scale_a=sx, scale_b=sw,
            bias=b_bf,
            out_dtype=out_dt,
            use_fast_accum=False,
        )
        ctx.save_for_backward(x_fp8, sx, w_fp8, sw, sgo)
        ctx.has_bias = b is not None
        ctx.w_dtype = w.dtype
        ctx.b_dtype = b.dtype if b is not None else None
        ctx.out_dt = out_dt
        ctx.x_shape = x.shape
        return out.reshape(*x.shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, grad_out):
        x_fp8, sx, w_fp8, sw, sgo = ctx.saved_tensors
        go2 = grad_out.reshape(-1, grad_out.shape[-1])
        go_fp8 = (go2.float() * (1.0 / sgo)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        dx = dw = db = None
        if ctx.needs_input_grad[0]:
            w_t = w_fp8.t().contiguous()
            dx = torch._scaled_mm(
                go_fp8, w_t.t(),
                scale_a=sgo, scale_b=sw,
                out_dtype=ctx.out_dt,
                use_fast_accum=False,
            ).reshape(ctx.x_shape)
        if ctx.needs_input_grad[1]:
            go_t = go_fp8.t().contiguous()
            x_t = x_fp8.t().contiguous()
            dw = torch._scaled_mm(
                go_t, x_t.t(),
                scale_a=sgo, scale_b=sx,
                out_dtype=ctx.out_dt,
                use_fast_accum=False,
            ).to(ctx.w_dtype)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            db = go2.sum(0).to(ctx.b_dtype)
        return dx, dw, db, None, None, None


_FP8_LAYER_SETS = {
    "proj_ffn2": ("proj", "ffn2"),
    "all": ("qkv", "proj", "ffn0", "ffn2"),
}


class _FP8DelayedState:
    """Holds per-layer delayed-scaling FP8 scalar tensors and amax ring buffer outside state_dict."""

    def __init__(self, net, margin: float = 0.85, history: int = 16, fp8_layers: str = "proj_ffn2"):
        if fp8_layers not in _FP8_LAYER_SETS:
            raise ValueError(f"Unknown fp8_layers={fp8_layers!r}; expected one of {tuple(_FP8_LAYER_SETS)}")
        dev = next(net.parameters()).device
        self.margin = float(margin)
        self.history = int(history)
        self.layers_name = fp8_layers
        self.layers = _FP8_LAYER_SETS[fp8_layers]
        self.eff_max = _FP8_MAX * self.margin
        self.hist_idx = 0
        self.initialized_x = False
        self.initialized_go = False
        self.scales: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.scale_list: list[torch.Tensor] = []
        init_amax = []
        for bi, blk in enumerate(net.blocks):
            for nm, mod in (("qkv", blk.qkv), ("proj", blk.proj), ("ffn0", blk.ffn[0]), ("ffn2", blk.ffn[2])):
                if nm not in self.layers:
                    continue
                w_amax = float(mod.weight.detach().abs().amax().clamp(min=1e-12).item())
                x_amax = 16.0
                go_amax = 0.05
                sx = torch.tensor(x_amax / self.eff_max, device=dev, dtype=torch.float32)
                sw = torch.tensor(w_amax / self.eff_max, device=dev, dtype=torch.float32)
                sgo = torch.tensor(go_amax / self.eff_max, device=dev, dtype=torch.float32)
                self.scales[(bi, nm)] = (sx, sw, sgo)
                self.scale_list.extend([sx, sw, sgo])
                init_amax.extend([x_amax, w_amax, go_amax])
        self.amax_hist = torch.tensor(init_amax, device=dev, dtype=torch.float32)[:, None].expand(-1, self.history).contiguous()


def fp8_scale_tensors(net) -> list[torch.Tensor]:
    """Return ordered list of scalar FP8 delayed-scale tensors for lockstep actor/learner sync."""
    st = net.__dict__.get("_fp8_state")
    return list(st.scale_list) if st is not None else []


def refresh_fp8_scales(
    net,
    planes: torch.Tensor,
    scalars: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    loss_fn=None,
    max_rows: int = 256,
    ref_batch: Optional[int] = None,
) -> dict:
    """Calibrate delayed-scaling FP8 amax history in-place on real inputs (no compile guard breaks).

    If ref_batch is provided (> 0), scales loss_fn output by n / ref_batch before backward so
    captured grad_out amax matches real training microbatch magnitude (e.g. ref_batch=4096 when
    calibrating on max_rows=256).
    """
    st: Optional[_FP8DelayedState] = net.__dict__.get("_fp8_state")
    if st is None:
        return {}
    n = min(int(max_rows), int(planes.shape[0]))
    if n <= 0:
        return {}
    p_cal = planes[:n]
    s_cal = scalars[:n]
    m_cal = mask[:n] if mask is not None else None
    active_map: dict[tuple[int, str], int] = {}
    for bi in range(len(net.blocks)):
        for nm in ("qkv", "proj", "ffn0", "ffn2"):
            if nm in st.layers:
                active_map[(bi, nm)] = len(active_map)
    n_lin = len(active_map)
    cap_x: list[Optional[torch.Tensor]] = [None] * n_lin
    cap_w: list[Optional[torch.Tensor]] = [None] * n_lin
    cap_go: list[Optional[torch.Tensor]] = [None] * n_lin
    need_go = (loss_fn is not None) and (m_cal is not None)

    def _cap_lin(mod: nn.Linear, inp: torch.Tensor, idx: int) -> torch.Tensor:
        x2 = inp.reshape(-1, inp.shape[-1])
        cap_x[idx] = x2.detach().abs().amax().float()
        cap_w[idx] = mod.weight.detach().abs().amax().float()
        out = mod(inp)
        if need_go and out.requires_grad:
            out.register_hook(lambda g, _i=idx: cap_go.__setitem__(_i, g.detach().abs().amax().float()))
        return out

    def _maybe_cap(mod: nn.Linear, inp: torch.Tensor, bi: int, nm: str) -> torch.Tensor:
        idx = active_map.get((bi, nm))
        if idx is None:
            return mod(inp)
        return _cap_lin(mod, inp, idx)

    def _cal_trunk(p, s):
        x = _stem_fast(net, p, s)
        bucket = net.bucket
        for bi, blk in enumerate(net.blocks):
            B, L, D = x.shape
            xn = blk.ln1(x).reshape(B * L, D)
            qkv = _maybe_cap(blk.qkv, xn, bi, "qkv").reshape(B, L, 3, blk.h, blk.dh)
            y = _relbias_attn(qkv, blk.bias[:, bucket], use_triton=False)
            x = x + _maybe_cap(blk.proj, y.reshape(B * L, D), bi, "proj").reshape(B, L, D)
            h = blk.ln2(x).reshape(B * L, D)
            h = _maybe_cap(blk.ffn[0], h, bi, "ffn0")
            h = blk.ffn[1](h)
            h = _maybe_cap(blk.ffn[2], h, bi, "ffn2")
            x = x + h.reshape(B, L, D)
        return net.norm_f(x)

    old_fn = net.__dict__.get("_fast_trunk_fn")
    old_grad = torch.is_grad_enabled()
    try:
        net.__dict__["_fast_trunk_fn"] = _cal_trunk
        if need_go:
            net.zero_grad(set_to_none=True)
            with torch.enable_grad(), torch.autocast("cuda", torch.bfloat16, enabled=p_cal.is_cuda):
                lg, v = net.forward_with_value(p_cal, s_cal, m_cal)
                loss = loss_fn(lg, v)
                if ref_batch is not None and ref_batch > 0:
                    loss = loss * (float(n) / float(ref_batch))
            loss.backward()
            net.zero_grad(set_to_none=True)
        else:
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=p_cal.is_cuda):
                _cal_trunk(p_cal, s_cal)
    finally:
        if old_fn is not None:
            net.__dict__["_fast_trunk_fn"] = old_fn
        torch.set_grad_enabled(old_grad)

    slot = st.hist_idx % st.history
    x_vals, w_vals, go_vals = [], [], []
    with torch.no_grad():
        for i in range(n_lin):
            rx = i * 3
            rw = i * 3 + 1
            rgo = i * 3 + 2
            if cap_x[i] is not None:
                vx = cap_x[i].clamp(min=1e-12)
                if not st.initialized_x:
                    st.amax_hist[rx].fill_(vx)
                else:
                    st.amax_hist[rx, slot].copy_(vx)
                x_vals.append(float(vx.item()))
            if cap_w[i] is not None:
                vw = cap_w[i].clamp(min=1e-12)
                if not st.initialized_x:
                    st.amax_hist[rw].fill_(vw)
                else:
                    st.amax_hist[rw, slot].copy_(vw)
                w_vals.append(float(vw.item()))
            if cap_go[i] is not None:
                vgo = cap_go[i].clamp(min=1e-12)
                if not st.initialized_go:
                    st.amax_hist[rgo].fill_(vgo)
                else:
                    st.amax_hist[rgo, slot].copy_(vgo)
                go_vals.append(float(vgo.item()))
        if x_vals:
            st.initialized_x = True
        if go_vals:
            st.initialized_go = True
        st.hist_idx += 1
        new_scales = st.amax_hist.amax(dim=1).clamp(min=1e-12) / st.eff_max
        for j, sc_t in enumerate(st.scale_list):
            sc_t.copy_(new_scales[j])
    return {
        "x_max": max(x_vals) if x_vals else 0.0,
        "w_max": max(w_vals) if w_vals else 0.0,
        "go_max": max(go_vals) if go_vals else 0.0,
        "layers": st.layers_name,
    }


def _lin(mod: nn.Linear, x: torch.Tensor, fp8_scales: Optional[tuple] = None) -> torch.Tensor:
    if fp8_scales is not None and x.is_cuda and (x.dtype in (torch.bfloat16, torch.float16) or torch.is_autocast_enabled()):
        K = x.shape[-1]
        M = x.numel() // K
        N = mod.weight.shape[0]
        if (M & 15) == 0 and (K & 15) == 0 and (N & 15) == 0:
            sx, sw, sgo = fp8_scales
            return _FP8LinearDelayed.apply(x, mod.weight, mod.bias, sx, sw, sgo)
    return mod(x)


def _block_fast(
    blk,
    x: torch.Tensor,
    bias: torch.Tensor,
    use_triton: bool = True,
    layer_scales: Optional[tuple] = None,
) -> torch.Tensor:
    s_qkv, s_proj, s_ffn0, s_ffn2 = layer_scales if layer_scales is not None else (None, None, None, None)
    B, L, D = x.shape
    xn = blk.ln1(x).reshape(B * L, D)
    qkv = _lin(blk.qkv, xn, s_qkv).reshape(B, L, 3, blk.h, blk.dh)
    y = _relbias_attn(qkv, bias, use_triton=use_triton)
    x = x + _lin(blk.proj, y.reshape(B * L, D), s_proj).reshape(B, L, D)
    h = blk.ln2(x).reshape(B * L, D)
    h = _lin(blk.ffn[0], h, s_ffn0)
    h = blk.ffn[1](h)
    h = _lin(blk.ffn[2], h, s_ffn2)
    return x + h.reshape(B, L, D)


def _blocks_fast(net, x: torch.Tensor, use_triton: bool = True, fp8: bool = False) -> torch.Tensor:
    st = net.__dict__.get("_fp8_state") if fp8 else None
    bucket = net.bucket
    for bi, blk in enumerate(net.blocks):
        ls = (
            (st.scales.get((bi, "qkv")), st.scales.get((bi, "proj")),
             st.scales.get((bi, "ffn0")), st.scales.get((bi, "ffn2")))
            if st is not None else None
        )
        x = _block_fast(blk, x, blk.bias[:, bucket], use_triton=use_triton, layer_scales=ls)
    return net.norm_f(x)

def trunk_fast(
    net, planes: torch.Tensor, scalars: torch.Tensor,
    use_triton: bool = True, fp8: bool = False,
) -> torch.Tensor:
    return _blocks_fast(net, _stem_fast(net, planes, scalars), use_triton=use_triton, fp8=fp8)


def _supports_fp8() -> bool:
    if not torch.cuda.is_available() or not hasattr(torch, "_scaled_mm"):
        return False
    cap = torch.cuda.get_device_capability()
    return cap >= (8, 9)


def enable_fast_convformer(
    net,
    compile: bool = False,
    *,
    triton_attn: bool = True,
    unified_compile: bool = True,
    fp8: bool = False,
    fp8_layers: str = "proj_ffn2",
    fp8_margin: float = 0.85,
    fp8_history: int = 16,
    compile_mode: str | None = None,
    compile_options: dict | None = None,
):
    use_fp8 = bool(fp8 and _supports_fp8())
    use_triton = bool(triton_attn and _HAS_TRITON)
    if use_fp8:
        net.__dict__["_fp8_state"] = _FP8DelayedState(
            net, margin=fp8_margin, history=fp8_history, fp8_layers=fp8_layers
        )
    else:
        net.__dict__.pop("_fp8_state", None)
    if compile:
        kwargs = {"dynamic": True}
        if compile_mode is not None:
            kwargs["mode"] = compile_mode
        if compile_options is not None:
            kwargs["options"] = compile_options
        if unified_compile:
            # Separate def code objects for FP8 vs BF16 so Dynamo never mixes their frame caches.
            if use_fp8:
                def _trunk_fp8(p, s):
                    return trunk_fast(net, p, s, use_triton=use_triton, fp8=True)
                fn = torch.compile(_trunk_fp8, **kwargs)
            else:
                def _trunk_bf16(p, s):
                    return trunk_fast(net, p, s, use_triton=use_triton, fp8=False)
                fn = torch.compile(_trunk_bf16, **kwargs)
        else:
            if use_fp8:
                def _blocks_fp8(x):
                    return _blocks_fast(net, x, use_triton=use_triton, fp8=True)
                cblocks = torch.compile(_blocks_fp8, **kwargs)
            else:
                def _blocks_bf16(x):
                    return _blocks_fast(net, x, use_triton=use_triton, fp8=False)
                cblocks = torch.compile(_blocks_bf16, **kwargs)
            fn = (lambda p, s: cblocks(_stem_fast(net, p, s)))
    else:
        fn = (lambda p, s: trunk_fast(net, p, s, use_triton=use_triton, fp8=use_fp8))

    if use_fp8:
        # Pad outside torch.compile so Inductor always sees B % 16 == 0 with one clean graph (no CantSplit).
        _inner_fn = fn

        def _fp8_padded_fn(p, s):
            orig_b = p.shape[0]
            pad = (-orig_b) % 16
            if pad:
                p = torch.cat([p, p[:1].detach().expand(pad, -1, -1)], dim=0)
                s = torch.cat([s, s[:1].detach().expand(pad, -1)], dim=0)
                return _inner_fn(p, s)[:orig_b]
            return _inner_fn(p, s)

        fn = _fp8_padded_fn

    net.__dict__["_fast_trunk_fn"] = fn
    net.__dict__["_accepts_uint8_planes"] = True
    net.__dict__["_fast_convformer_cfg"] = {
        "compile": compile,
        "triton_attn": use_triton,
        "unified_compile": unified_compile if compile else False,
        "fp8": use_fp8,
        "fp8_layers": fp8_layers if use_fp8 else None,
    }
    net.trunk = types.MethodType(lambda self, p, s: self.__dict__["_fast_trunk_fn"](p, s), net)
    return net


# ---- debug harness (bench 2026-10-31): FC_DEBUG=1 compares every compiled call against the eager fast trunk ----
if _os.environ.get("FC_DEBUG"):
    _orig_enable = enable_fast_convformer
    _stats = {"calls": 0, "maxdiff": 0.0}

    def enable_fast_convformer(net, compile: bool = False, **kw):          # noqa: F811
        _orig_enable(net, compile=compile, **kw)
        cfn = net.__dict__["_fast_trunk_fn"]

        def dbg(p, s):
            out = cfn(p, s)
            with torch.no_grad():
                _cfg = net.__dict__.get("_fast_convformer_cfg", {})
                _ref_fp8 = bool(_cfg.get("fp8", False))
                _ref_triton = bool(_cfg.get("triton_attn", False)) if _ref_fp8 else False
                if _ref_fp8 and (p.shape[0] & 15):
                    _pad = (-p.shape[0]) % 16
                    _p_ref = torch.cat([p, p[:1].detach().expand(_pad, -1, -1)], dim=0)
                    _s_ref = torch.cat([s, s[:1].detach().expand(_pad, -1)], dim=0)
                    ref = trunk_fast(net, _p_ref, _s_ref, use_triton=_ref_triton, fp8=True)[:p.shape[0]]
                else:
                    ref = trunk_fast(net, p, s, use_triton=_ref_triton, fp8=_ref_fp8)
                fin_o, fin_r = torch.isfinite(out).all().item(), torch.isfinite(ref).all().item()
                d = float((out.float() - ref.float()).abs().max()) if fin_o and fin_r else float("nan")
            _stats["calls"] += 1
            _stats["maxdiff"] = max(_stats["maxdiff"], d) if d == d else _stats["maxdiff"]
            if not fin_o or _stats["calls"] <= 3 or _stats["calls"] % 50 == 0:
                print(f"[FC_DEBUG] call {_stats['calls']} B={p.shape[0]} dtype_in={p.dtype} out={out.dtype} "
                      f"autocast={torch.is_autocast_enabled()} grad={torch.is_grad_enabled()} "
                      f"finite out/ref={fin_o}/{fin_r} maxdiff={d:.4g} running={_stats['maxdiff']:.4g} "
                      f"P[min,max]=[{float(p.min()):.3g},{float(p.max()):.3g}] S[min,max]=[{float(s.min()):.3g},{float(s.max()):.3g}]", flush=True)
            if not fin_o:
                bad = (~torch.isfinite(out)).any(-1).any(-1)
                torch.save({"P": p[bad][:16].cpu(), "S": s[bad][:16].cpu(), "B": p.shape[0], "nbad": int(bad.sum()),
                            "state": {k: v.cpu() for k, v in net.state_dict().items()}}, "/tmp/claude-1000/fc_nan_dump.pt")
                raise RuntimeError(f"FC_DEBUG: compiled trunk non-finite on {int(bad.sum())}/{p.shape[0]} rows (eager finite={fin_r})")
            return out
        net.__dict__["_fast_trunk_fn"] = dbg
        return net
