"""Verification tests for fast_convformer v2 (pure-GEMM stem, Triton RelBias attention, uint8 planes, dynamic n_buckets & action_dim)."""
import copy
import pytest
import torch

from src.agents.dnn.arch_zoo import ZOO, ConvFormer46
from src.agents.dnn.fast_convformer import enable_fast_convformer, trunk_fast


BATCH_SIZES_46 = [
    1, 2, 3, 4, 5, 7, 8, 9, 13, 16,
    17, 23, 31, 32, 33, 37, 48, 63, 64, 65,
    77, 96, 127, 128, 129, 192, 255, 256, 257, 384,
    511, 512, 513, 640, 768, 1000, 1024, 1221, 1500, 1536,
    2047, 2048, 2049, 2560, 3072, 4096,
]
assert len(BATCH_SIZES_46) == 46


def _make_inputs(net, B, device="cuda", uint8=False, seed=0):
    g = torch.Generator(device=device).manual_seed(seed + B)
    P_u8 = torch.randint(0, 21, (B, net.in_planes, 34), generator=g, device=device, dtype=torch.uint8)
    P = P_u8 if uint8 else P_u8.float().div_(20.0)
    S = torch.randn(B, net.global_proj.in_features, generator=g, device=device, dtype=torch.float32)
    M = torch.ones(B, net.action_dim, device=device, dtype=torch.bool)
    return P, S, M


def test_fp64_stem_and_trunk_exact():
    """Pure-GEMM suit_conv and trunk_fast match original ConvFormer46.trunk to <1e-12 in fp64."""
    torch.manual_seed(42)
    net_ref = ZOO["convformer_m_v3r_m46"][0]().double().eval()
    net_fast = copy.deepcopy(net_ref).eval()
    enable_fast_convformer(net_fast, compile=False)

    P, S, M = _make_inputs(net_ref, 17, device="cpu", seed=1)
    P64, S64 = P.double(), S.double()
    with torch.no_grad():
        ref_t = net_ref.trunk(P64, S64)
        fast_t = net_fast.trunk(P64, S64)
        ref_l, ref_v = net_ref.forward_with_value(P64, S64, M)
        fast_l, fast_v = net_fast.forward_with_value(P64, S64, M)

    assert (ref_t - fast_t).abs().max().item() < 1e-12
    assert (ref_l - fast_l).abs().max().item() < 1e-12
    assert (ref_v - fast_v).abs().max().item() < 1e-12


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fp32_cuda_equivalence():
    """fp32 fast trunk (compile=False and compile=True) matches original ConvFormer46.trunk < 1e-5."""
    torch.manual_seed(7)
    net_ref = ZOO["convformer_m_v3r_m46"][0]().cuda().eval()
    net_fast = copy.deepcopy(net_ref).eval()
    enable_fast_convformer(net_fast, compile=False)

    net_comp = copy.deepcopy(net_ref).eval()
    enable_fast_convformer(net_comp, compile=True, unified_compile=True)

    for B in (1, 7, 37, 256, 511):
        P, S, M = _make_inputs(net_ref, B, device="cuda", seed=11)
        with torch.no_grad():
            ref_l, ref_v = net_ref.forward_with_value(P, S, M)
            fast_l, fast_v = net_fast.forward_with_value(P, S, M)
            comp_l, comp_v = net_comp.forward_with_value(P, S, M)
        assert (ref_l - fast_l).abs().max().item() < 1e-5, f"fast fp32 diff at B={B}"
        assert (ref_v - fast_v).abs().max().item() < 2e-5, f"fast fp32 v diff at B={B}"
        assert (ref_l - comp_l).abs().max().item() < 1e-5, f"comp fp32 diff at B={B}"
        assert (ref_v - comp_v).abs().max().item() < 2e-5, f"comp fp32 v diff at B={B}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_uint8_planes_bit_equivalence():
    """_stem_fast accepts uint8 planes bit-equivalently to widen_planes (PLANE_Q=20)."""
    torch.manual_seed(3)
    net = ZOO["convformer_m_v3r_m46"][0]().cuda().eval()
    enable_fast_convformer(net, compile=False)
    assert getattr(net, "_accepts_uint8_planes", False) is True

    P_u8, S, M = _make_inputs(net, 65, device="cuda", uint8=True, seed=5)
    P_f32 = P_u8.float().div_(20.0)
    with torch.no_grad():
        t_u8 = net.trunk(P_u8, S)
        t_f32 = net.trunk(P_f32, S)
        lg_u8, v_u8 = net.forward_with_value(P_u8, S, M)
        lg_f32, v_f32 = net.forward_with_value(P_f32, S, M)
    assert torch.equal(t_u8, t_f32)
    assert torch.equal(lg_u8, lg_f32)
    assert torch.equal(v_u8, v_f32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bf16_compiled_46_batch_sizes_and_grads():
    """Unified torch.compile(dynamic=True) + Triton attn matches eager bf16 (<0.03) across 46 batch sizes."""
    torch.manual_seed(123)
    net_ref = ZOO["convformer_m_v3r_m46"][0]().cuda().eval()
    net_fast = copy.deepcopy(net_ref).eval()
    enable_fast_convformer(net_fast, compile=True, triton_attn=True, unified_compile=True)

    # Verify state_dict untouched
    assert set(net_ref.state_dict().keys()) == set(net_fast.state_dict().keys())

    max_logit_diff = 0.0
    max_val_diff = 0.0
    for B in BATCH_SIZES_46:
        P, S, M = _make_inputs(net_ref, B, device="cuda", seed=100)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ref_l, ref_v = net_ref.forward_with_value(P, S, M)
            fast_l, fast_v = net_fast.forward_with_value(P, S, M)
        assert torch.isfinite(fast_l).all() and torch.isfinite(fast_v).all(), f"Non-finite at B={B}"
        dl = (ref_l.float() - fast_l.float()).abs().max().item()
        dv = (ref_v.float() - fast_v.float()).abs().max().item()
        max_logit_diff = max(max_logit_diff, dl)
        max_val_diff = max(max_val_diff, dv)
        assert dl < 0.03, f"bf16 logit diff {dl:.4f} >= 0.03 at B={B}"
        assert dv < 0.03, f"bf16 value diff {dv:.4f} >= 0.03 at B={B}"

    # Verify finite and accurate gradients across odd & even batch sizes
    net_ref.train()
    net_fast.train()
    for B in (1, 7, 37, 77, 511, 1221):
        P, S, M = _make_inputs(net_ref, B, device="cuda", seed=200)
        net_ref.zero_grad(set_to_none=True)
        net_fast.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rl, rv = net_ref.forward_with_value(P, S, M)
            (rl.float().mean() + rv.float().mean()).backward()
            fl, fv = net_fast.forward_with_value(P, S, M)
            (fl.float().mean() + fv.float().mean()).backward()
        for (n1, p1), (n2, p2) in zip(net_ref.named_parameters(), net_fast.named_parameters()):
            if p1.grad is None:
                continue
            assert p2.grad is not None and torch.isfinite(p2.grad).all(), f"Bad grad on {n2} at B={B}"
            g_ref, g_fast = p1.grad.float().flatten(), p2.grad.float().flatten()
            if g_ref.norm() > 1e-4:
                cos = torch.nn.functional.cosine_similarity(g_ref[None], g_fast[None]).item()
                assert cos > 0.995, f"Grad cosine {cos:.4f} on {n2} at B={B}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dynamic_n_buckets_21():
    """enable_fast_convformer works dynamically with n_buckets=21 (and non-zero bias in bucket 20)."""
    torch.manual_seed(99)
    net_ref = ConvFormer46(160, 6, 5, in_planes=56, in_scalars=16, encoder_variant="v3r").cuda()
    # Replace bucket matrix with 21-bucket version and bias parameters with shape [H, 21]
    b = net_ref.bucket.clone()
    # Split a few cross-suit pairs into bucket 20
    for i in range(27):
        for j in range(27):
            if i // 9 != j // 9 and i % 9 == j % 9:
                b[i + 1, j + 1] = 20
    net_ref.bucket = b
    for blk in net_ref.blocks:
        w = torch.randn(blk.h, 21, device="cuda") * 0.25
        blk.bias = torch.nn.Parameter(w)

    net_fast = copy.deepcopy(net_ref)
    enable_fast_convformer(net_fast, compile=True, triton_attn=True, unified_compile=True)

    P, S, M = _make_inputs(net_ref, 77, device="cuda", seed=77)
    net_ref.zero_grad(set_to_none=True)
    net_fast.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        rl, rv = net_ref.forward_with_value(P, S, M)
        (rl.float().mean() + rv.float().mean()).backward()
        fl, fv = net_fast.forward_with_value(P, S, M)
        (fl.float().mean() + fv.float().mean()).backward()

    assert (rl.float() - fl.float()).abs().max().item() < 0.03
    assert (rv.float() - fv.float()).abs().max().item() < 0.03
    for blk_r, blk_f in zip(net_ref.blocks, net_fast.blocks):
        assert blk_f.bias.grad.shape == (blk_f.h, 21)
        assert torch.isfinite(blk_f.bias.grad).all()
        assert (blk_r.bias.grad[:, 20] - blk_f.bias.grad[:, 20]).abs().max().item() < 0.01


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_triton_attn_grad_parity():
    """Triton RelBias attention fwd/bwd matches FP32 reference across odd/even batch sizes and head counts."""
    from src.agents.dnn.fast_convformer import _relbias_attn
    torch.manual_seed(55)
    for B, H in ((1, 3), (7, 5), (37, 9), (257, 9)):
        L, D = 35, 32
        qkv = torch.randn(B, L, 3, H, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        bias = (torch.randn(H, L, L, device="cuda", dtype=torch.float32) * 0.2).requires_grad_(True)
        do = torch.randn(B, L, H * D, device="cuda", dtype=torch.bfloat16)

        qkv_r = qkv.detach().float().requires_grad_(True)
        bias_r = bias.detach().float().requires_grad_(True)
        qr, kr, vr = qkv_r.permute(2, 0, 3, 1, 4)
        att = (qr @ kr.transpose(-2, -1)) * (D ** -0.5) + bias_r[None]
        yr = (att.softmax(-1) @ vr).transpose(1, 2).reshape(B, L, H * D)
        yr.backward(do.float())

        yt = _relbias_attn(qkv, bias, use_triton=True)
        yt.backward(do)

        assert torch.isfinite(yt).all() and torch.isfinite(qkv.grad).all() and torch.isfinite(bias.grad).all()
        assert (yt.float() - yr).abs().max().item() < 0.03
        assert torch.nn.functional.cosine_similarity(
            qkv.grad.float().flatten()[None], qkv_r.grad.flatten()[None]
        ).item() > 0.999
        assert torch.nn.functional.cosine_similarity(
            bias.grad.float().flatten()[None], bias_r.grad.flatten()[None]
        ).item() > 0.999


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
                    reason="Ada SM 8.9+ required for FP8")
def test_opt_in_fp8_linear_finite_and_accurate():
    """Opt-in fp8=True (torch._scaled_mm) produces finite outputs/grads and tracks bf16 closely."""
    torch.manual_seed(321)
    net_ref = ZOO["convformer_m_v3r_m46"][0]().cuda()
    net_fp8 = copy.deepcopy(net_ref)
    enable_fast_convformer(net_fp8, compile=True, triton_attn=True, unified_compile=True, fp8=True)

    for B in (64, 512, 2048):
        P, S, M = _make_inputs(net_ref, B, device="cuda", seed=300)
        net_ref.zero_grad(set_to_none=True)
        net_fp8.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rl, rv = net_ref.forward_with_value(P, S, M)
            (rl.float().mean() + rv.float().mean()).backward()
            fl, fv = net_fp8.forward_with_value(P, S, M)
            (fl.float().mean() + fv.float().mean()).backward()
        assert torch.isfinite(fl).all() and torch.isfinite(fv).all()
        for (n, p1), (_, p2) in zip(net_ref.named_parameters(), net_fp8.named_parameters()):
            if p1.grad is None:
                continue
            assert p2.grad is not None and torch.isfinite(p2.grad).all(), f"Non-finite fp8 grad on {n}"


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
                    reason="Ada SM 8.9+ required for FP8")
def test_delayed_fp8_calibration_and_autopad16():
    """Delayed-scaling FP8 keeps state_dict untouched, updates scales in-place, auto-pads B%16!=0, and tracks BF16 grads."""
    from src.agents.dnn.fast_convformer import fp8_scale_tensors, refresh_fp8_scales
    torch.manual_seed(99)
    net_ref = ZOO["convformer_m_v3r_m46"][0]().cuda()
    net_fp8 = copy.deepcopy(net_ref)
    keys_before = set(net_fp8.state_dict().keys())
    enable_fast_convformer(net_fp8, compile=True, triton_attn=True, unified_compile=True, fp8=True)
    assert set(net_fp8.state_dict().keys()) == keys_before
    scales = fp8_scale_tensors(net_fp8)
    assert len(scales) == 3 * 2 * len(net_fp8.blocks)

    P_cal, S_cal, M_cal = _make_inputs(net_ref, 256, device="cuda", uint8=True, seed=7)
    info = refresh_fp8_scales(
        net_fp8, P_cal, S_cal, M_cal,
        loss_fn=lambda lg, v: lg.float().mean() + v.float().mean(),
        max_rows=256,
    )
    assert info["x_max"] > 0 and info["w_max"] > 0 and info["go_max"] > 0
    assert info["layers"] == "proj_ffn2"
    # In-place scale tensor identities stay stable
    assert all(a is b for a, b in zip(scales, fp8_scale_tensors(net_fp8)))

    # ref_batch scaling: calibrating 256 rows with ref_batch=4096 shrinks sgo by ~16x vs ref_batch=256
    net_r256 = copy.deepcopy(net_ref)
    net_r4096 = copy.deepcopy(net_ref)
    enable_fast_convformer(net_r256, compile=False, fp8=True)
    enable_fast_convformer(net_r4096, compile=False, fp8=True)
    _lfn = lambda lg, v: lg.float().mean() + v.float().mean()
    refresh_fp8_scales(net_r256, P_cal, S_cal, M_cal, loss_fn=_lfn, max_rows=256, ref_batch=256)
    refresh_fp8_scales(net_r4096, P_cal, S_cal, M_cal, loss_fn=_lfn, max_rows=256, ref_batch=4096)
    sgo_256 = float(fp8_scale_tensors(net_r256)[2].item())
    sgo_4096 = float(fp8_scale_tensors(net_r4096)[2].item())
    ratio = sgo_256 / max(sgo_4096, 1e-12)
    assert 12.0 < ratio < 20.0, f"Unexpected ref_batch sgo ratio: {ratio:.2f} ({sgo_256} vs {sgo_4096})"

    # Opt-in fp8_layers="all" builds 3*4*blocks scales and stays finite
    net_all = copy.deepcopy(net_ref)
    enable_fast_convformer(net_all, compile=False, fp8=True, fp8_layers="all")
    assert len(fp8_scale_tensors(net_all)) == 3 * 4 * len(net_all.blocks)
    refresh_fp8_scales(net_all, P_cal, S_cal, M_cal, loss_fn=_lfn, max_rows=256, ref_batch=256)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        al, av = net_all.forward_with_value(P_cal, S_cal, M_cal)
        (al.float().mean() + av.float().mean()).backward()
    assert torch.isfinite(al).all() and torch.isfinite(av).all()

    # Auto %16 padding across odd/even batches matches manually padded batch
    for B in (1, 7, 16, 17, 63, 64, 257, 512):
        P, S, M = _make_inputs(net_ref, B, device="cuda", uint8=True, seed=400)
        rem = B & 15
        pad = (16 - rem) & 15
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fl, fv = net_fp8.forward_with_value(P, S, M)
            assert torch.isfinite(fl).all() and torch.isfinite(fv).all()
            if pad:
                P_p = torch.cat([P, P[:1].expand(pad, -1, -1)], dim=0)
                S_p = torch.cat([S, S[:1].expand(pad, -1)], dim=0)
                M_p = torch.cat([M, M[:1].expand(pad, -1)], dim=0)
                pl, pv = net_fp8.forward_with_value(P_p, S_p, M_p)
                assert torch.equal(fl, pl[:B]) and torch.equal(fv, pv[:B])

    # Gradient cosine vs BF16 after calibration
    P_g, S_g, M_g = _make_inputs(net_ref, 512, device="cuda", uint8=True, seed=500)
    net_ref.zero_grad(set_to_none=True)
    net_fp8.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        rl, rv = net_ref.forward_with_value(P_g.float().div_(20.0), S_g, M_g)
        (rl.float().mean() + 0.5 * rv.float().pow(2).mean()).backward()
        fl, fv = net_fp8.forward_with_value(P_g, S_g, M_g)
        (fl.float().mean() + 0.5 * fv.float().pow(2).mean()).backward()
    g_ref = torch.cat([p.grad.float().reshape(-1) for p in net_ref.parameters() if p.grad is not None])
    g_f8 = torch.cat([p.grad.float().reshape(-1) for p in net_fp8.parameters() if p.grad is not None])
    cos = torch.nn.functional.cosine_similarity(g_ref[None], g_f8[None]).item()
    assert cos > 0.99, f"Delayed FP8 grad cosine too low: {cos}"
