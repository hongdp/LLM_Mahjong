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
  4. Optional opt-in Ada FP8 (fp8=True) via torch._scaled_mm (float8_e4m3fn) with dynamic per-tensor
     scaling for block linear projections (qkv, proj, ffn) on SM 8.9+ GPUs.

The compiled callable and capability flags live in the instance __dict__, so checkpoints are untouched.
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


# ---- Opt-in Ada FP8 Linear (torch._scaled_mm, float8_e4m3fn) via custom_op for zero graph breaks ----

if _HAS_TRITON:
    @triton.jit
    def _fp8_quant_1d_kernel(X, Scale, Out, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        inv_s = 1.0 / tl.load(Scale).to(tl.float32)
        v = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32) * inv_s
        v = tl.maximum(tl.minimum(v, 448.0), -448.0)
        tl.store(Out + offs, v.to(tl.float8e4nv), mask=mask)

    @triton.jit
    def _fp8_quant_dual_kernel(
        X, Scale, Out, OutT, M, N,
        sxm, sxn, som, son, stm, stn,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        WRITE_T: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        inv_s = 1.0 / tl.load(Scale).to(tl.float32)
        v = tl.load(X + offs_m[:, None] * sxm + offs_n[None, :] * sxn, mask=mask, other=0.0).to(tl.float32) * inv_s
        v = tl.maximum(tl.minimum(v, 448.0), -448.0).to(tl.float8e4nv)
        tl.store(Out + offs_m[:, None] * som + offs_n[None, :] * son, v, mask=mask)
        if WRITE_T:
            tl.store(OutT + offs_n[None, :] * stm + offs_m[:, None] * stn, v, mask=mask)


def _quant_fp8(t: torch.Tensor, write_t: bool = False):
    """Quantize 2D [M, K] tensor to float8_e4m3fn with zero fp32 full-tensor temp."""
    M, K = t.shape
    scale = t.detach().abs().amax().float().clamp(min=1e-12) * (1.0 / _FP8_MAX)
    out = torch.empty((M, K), device=t.device, dtype=torch.float8_e4m3fn)
    out_t = torch.empty((K, M), device=t.device, dtype=torch.float8_e4m3fn) if write_t else None
    if _HAS_TRITON and t.is_cuda:
        if write_t:
            grid = (triton.cdiv(M, 32), triton.cdiv(K, 32))
            _fp8_quant_dual_kernel[grid](
                t, scale, out, out_t, M, K,
                t.stride(0), t.stride(1), out.stride(0), out.stride(1),
                out_t.stride(0), out_t.stride(1),
                BLOCK_M=32, BLOCK_N=32, WRITE_T=True, num_warps=4,
            )
        else:
            n = M * K
            t_flat = t.contiguous().view(-1)
            _fp8_quant_1d_kernel[(triton.cdiv(n, 1024),)](
                t_flat, scale, out.view(-1), n, BLOCK=1024, num_warps=4,
            )
    else:
        q = (t.float() / scale).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
        out.copy_(q)
        if write_t:
            out_t.copy_(q.t())
    return out, out_t, scale


@torch.library.custom_op("convformer::fp8_linear_fwd", mutates_args=())
def _fp8_linear_fwd_op(
    x: torch.Tensor, w: torch.Tensor, b: Optional[torch.Tensor], need_bwd: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1])
    M, K = x2.shape
    N = w.shape[0]
    use_fp8 = (
        x2.is_cuda
        and x2.dtype in (torch.bfloat16, torch.float16)
        and (M % 16 == 0) and (K % 16 == 0) and (N % 16 == 0)
    )
    if not use_fp8:
        out = F.linear(x2, w.to(x2.dtype), b.to(x2.dtype) if b is not None else None).reshape(*orig_shape[:-1], N)
        return (
            out,
            x2.clone() if need_bwd else torch.empty((0,), device=x.device, dtype=torch.float32),
            torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=x.device, dtype=torch.float32),
            torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=x.device, dtype=torch.float32),
            False,
        )

    x_fp8, x_t_fp8, sx = _quant_fp8(x2, write_t=need_bwd)
    w_fp8, w_t_fp8, sw = _quant_fp8(w, write_t=need_bwd)

    out = torch._scaled_mm(
        x_fp8, w_fp8.t(),
        scale_a=sx, scale_b=sw,
        out_dtype=x2.dtype,
        use_fast_accum=False,
    )
    if b is not None:
        out = out + b.to(out.dtype)
    out = out.reshape(*orig_shape[:-1], N)
    if not need_bwd:
        return (
            out,
            torch.empty((0,), device=x.device, dtype=torch.float32),
            torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=x.device, dtype=torch.float32),
            torch.empty((0,), device=x.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=x.device, dtype=torch.float32),
            True,
        )
    return out, torch.empty((0,), device=x.device, dtype=torch.float32), x_t_fp8, sx, w_t_fp8, sw, True


@_fp8_linear_fwd_op.register_fake
def _(x: torch.Tensor, w: torch.Tensor, b: Optional[torch.Tensor], need_bwd: bool):
    N = w.shape[0]
    out = x.new_empty((*x.shape[:-1], N))
    M = x.numel() // x.shape[-1] if x.ndim > 0 else 0
    K = x.shape[-1] if x.ndim > 0 else 0
    use_fp8 = (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and (M % 16 == 0) and (K % 16 == 0) and (N % 16 == 0)
    )
    e8 = x.new_empty((0,), dtype=torch.float8_e4m3fn)
    e32 = x.new_empty((0,), dtype=torch.float32)
    if use_fp8 and need_bwd:
        return (
            out,
            e32,
            x.new_empty((K, M), dtype=torch.float8_e4m3fn),
            x.new_empty((), dtype=torch.float32),
            w.new_empty((K, N), dtype=torch.float8_e4m3fn),
            w.new_empty((), dtype=torch.float32),
            True,
        )
    if (not use_fp8) and need_bwd:
        return out, x.new_empty((M, K)), e8, e32, e8, e32, False
    return out, e32, e8, e32, e8, e32, bool(use_fp8)


@torch.library.custom_op("convformer::fp8_linear_bwd", mutates_args=())
def _fp8_linear_bwd_op(
    grad_out: torch.Tensor,
    x_save: torch.Tensor,
    w_orig: torch.Tensor,
    x_t_fp8: torch.Tensor,
    sx: torch.Tensor,
    w_t_fp8: torch.Tensor,
    sw: torch.Tensor,
    used_fp8: bool,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N = w_orig.shape[0]
    K = w_orig.shape[1]
    go2 = grad_out.reshape(-1, N)
    if not used_fp8:
        dx = (go2 @ w_orig.to(go2.dtype)).reshape(*grad_out.shape[:-1], K) if need_dx else torch.empty((0,), device=go2.device, dtype=go2.dtype)
        dw = (go2.t() @ x_save.to(go2.dtype)).to(w_orig.dtype) if need_dw else torch.empty((0,), device=go2.device, dtype=w_orig.dtype)
        db = go2.sum(0) if need_db else torch.empty((0,), device=go2.device, dtype=go2.dtype)
        return dx, dw, db

    go_fp8, go_t_fp8, sgo = _quant_fp8(go2, write_t=need_dw)
    if need_dx:
        # w_t_fp8 is [K, N] row-major, so w_t_fp8.t() is [N, K] col-major!
        dx = torch._scaled_mm(
            go_fp8, w_t_fp8.t(),
            scale_a=sgo, scale_b=sw,
            out_dtype=go2.dtype,
            use_fast_accum=False,
        ).reshape(*grad_out.shape[:-1], K)
    else:
        dx = torch.empty((0,), device=go2.device, dtype=go2.dtype)
    if need_dw:
        # x_t_fp8 is [K, M] row-major, so x_t_fp8.t() is [M, K] col-major!
        dw_dt = w_orig.dtype if w_orig.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        dw = torch._scaled_mm(
            go_t_fp8, x_t_fp8.t(),
            scale_a=sgo, scale_b=sx,
            out_dtype=dw_dt,
            use_fast_accum=False,
        ).to(w_orig.dtype)
    else:
        dw = torch.empty((0,), device=go2.device, dtype=w_orig.dtype)
    db = go2.sum(0) if need_db else torch.empty((0,), device=go2.device, dtype=go2.dtype)
    return dx, dw, db


@_fp8_linear_bwd_op.register_fake
def _(grad_out, x_save, w_orig, x_t_fp8, sx, w_t_fp8, sw, used_fp8, need_dx, need_dw, need_db):
    K = w_orig.shape[1]
    dx = grad_out.new_empty((*grad_out.shape[:-1], K)) if need_dx else grad_out.new_empty((0,))
    dw = torch.empty_like(w_orig) if need_dw else w_orig.new_empty((0,))
    db = grad_out.new_empty((w_orig.shape[0],)) if need_db else grad_out.new_empty((0,))
    return dx, dw, db


def _fp8_linear_setup_context(ctx, inputs, output):
    x, w, b, need_bwd = inputs
    out, x_save, x_t_fp8, sx, w_t_fp8, sw, used_fp8 = output
    ctx.save_for_backward(x_save, w, x_t_fp8, sx, w_t_fp8, sw)
    ctx.used_fp8 = bool(used_fp8)
    ctx.need_dx = x.requires_grad
    ctx.need_dw = w.requires_grad
    ctx.need_db = (b is not None) and b.requires_grad
    ctx.b_dtype = b.dtype if b is not None else None


def _fp8_linear_backward(ctx, grad_out, *_):
    x_save, w, x_t_fp8, sx, w_t_fp8, sw = ctx.saved_tensors
    if not (ctx.need_dx or ctx.need_dw or ctx.need_db):
        return None, None, None, None
    dx, dw, db = _fp8_linear_bwd_op(
        grad_out, x_save, w, x_t_fp8, sx, w_t_fp8, sw,
        ctx.used_fp8, ctx.need_dx, ctx.need_dw, ctx.need_db,
    )
    return (
        dx if ctx.need_dx else None,
        dw if ctx.need_dw else None,
        db.to(ctx.b_dtype) if ctx.need_db else None,
        None,
    )


_fp8_linear_fwd_op.register_autograd(_fp8_linear_backward, setup_context=_fp8_linear_setup_context)


def _lin(mod: nn.Linear, x: torch.Tensor, fp8: bool = False) -> torch.Tensor:
    if fp8 and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
        need_bwd = torch.is_grad_enabled() and (x.requires_grad or mod.weight.requires_grad or (mod.bias is not None and mod.bias.requires_grad))
        out, *_ = _fp8_linear_fwd_op(x, mod.weight, mod.bias, need_bwd)
        return out
    return mod(x)


def _block_fast(blk, x: torch.Tensor, bias: torch.Tensor, use_triton: bool = True, fp8: bool = False) -> torch.Tensor:
    B, L, D = x.shape
    xn = blk.ln1(x).reshape(B * L, D)
    qkv = _lin(blk.qkv, xn, fp8=fp8).reshape(B, L, 3, blk.h, blk.dh)
    y = _relbias_attn(qkv, bias, use_triton=use_triton)
    x = x + _lin(blk.proj, y.reshape(B * L, D), fp8=fp8).reshape(B, L, D)
    h = blk.ln2(x).reshape(B * L, D)
    h = _lin(blk.ffn[0], h, fp8=fp8)
    h = blk.ffn[1](h)
    h = _lin(blk.ffn[2], h, fp8=fp8)
    return x + h.reshape(B, L, D)


def _blocks_fast(net, x: torch.Tensor, use_triton: bool = True, fp8: bool = False) -> torch.Tensor:
    bucket = net.bucket
    for blk in net.blocks:
        x = _block_fast(blk, x, blk.bias[:, bucket], use_triton=use_triton, fp8=fp8)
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
    compile_mode: str | None = None,
    compile_options: dict | None = None,
):
    use_fp8 = bool(fp8 and _supports_fp8())
    use_triton = bool(triton_attn and _HAS_TRITON)
    if compile:
        kwargs = {"dynamic": True}
        if compile_mode is not None:
            kwargs["mode"] = compile_mode
        if compile_options is not None:
            kwargs["options"] = compile_options
        if unified_compile:
            fn = torch.compile(
                lambda p, s: trunk_fast(net, p, s, use_triton=use_triton, fp8=use_fp8),
                **kwargs,
            )
        else:
            cblocks = torch.compile(
                lambda x: _blocks_fast(net, x, use_triton=use_triton, fp8=use_fp8),
                **kwargs,
            )
            fn = (lambda p, s: cblocks(_stem_fast(net, p, s)))
    else:
        fn = (lambda p, s: trunk_fast(net, p, s, use_triton=use_triton, fp8=use_fp8))

    net.__dict__["_fast_trunk_fn"] = fn
    net.__dict__["_accepts_uint8_planes"] = True
    net.__dict__["_fast_convformer_cfg"] = {
        "compile": compile,
        "triton_attn": use_triton,
        "unified_compile": unified_compile if compile else False,
        "fp8": use_fp8,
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
                ref = trunk_fast(net, p, s, use_triton=False, fp8=False)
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
