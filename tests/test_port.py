"""Offline checks of the 4-Spark port on a tiny random model (one GPU, any CUDA card).

Run from the repository root with a python that has torch and safetensors:
    MAGI2_QUANT_REF=/path/to/nvfp4.py python tests/test_port.py
MAGI2_QUANT_REF is the quantiser's own reference script (quantize / dequantize) that ships with the NVFP4 weights
repository; it is not redistributed here. The test builds its tiny packed model with it and checks this port's
decoders against it."""
import importlib.util, json, os, subprocess, sys, tempfile, time
import torch
from safetensors.torch import save_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests"))
if not os.environ.get("MAGI2_QUANT_REF"):
    sys.exit("set MAGI2_QUANT_REF to the quantiser's reference nvfp4.py (see the top of this file)")
spec = importlib.util.spec_from_file_location("refq", os.environ["MAGI2_QUANT_REF"])
refq = importlib.util.module_from_spec(spec); spec.loader.exec_module(refq)

from inference.common.magi2_config import ModelConfig
from inference.infra import attn, nvfp4
from inference.infra.checkpoint import load_model
from inference.model.magi2 import Magi2Transformer

dev = torch.device("cuda")
torch.manual_seed(0)
ok = True
def check(name, cond, detail=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name, detail, flush=True)

# 1. NVFP4 decode: my reference and the fast path against the quantiser's own decoder
w = (torch.randn(3, 256, 128) * 0.05).bfloat16()
packed, block, scale = refq.quantize(w.contiguous())
theirs = refq.dequantize(packed, block, scale).bfloat16()
mine = torch.stack([nvfp4.dequant_reference(packed[i], block[i], scale[i]) for i in range(3)])
check("decode: reference == quantiser's decoder", torch.equal(mine, theirs))
fast = torch.stack([nvfp4.dequant(packed[i].to(dev), block[i].to(dev), scale[i].to(dev)) for i in range(3)]).cpu()
d = (fast.float() - theirs.float()).abs().max().item()
check("decode: GPU path == reference", torch.equal(fast, theirs), f"fast kernel={'yes' if nvfp4._kitchen() else 'no'} maxdiff={d:.3g}")
err = ((theirs.float() - w.float()).norm() / w.float().norm()).item()
print(f"     4-bit weight error on random data: {100*err:.2f} %")

# 2. attention with sinks: fused kernel against the exact chunked one
S, H, G, D, valid = 700, 16, 2, 128, 650
q, k, v = (torch.randn(S, n, D, device=dev).bfloat16() for n in (H, G, G))
sinks = torch.randn(H, device=dev) * 2 + 7
exact = attn._chunked(q, k, v, sinks, valid)
fused = attn._sdpa(q, k, v, sinks, valid)
rel = ((fused - exact).norm() / exact.norm()).item()
check("attention: fused kernel == exact", rel < 5e-3, f"rel diff {rel:.2e}")
from flash_ref import flash_reference
if flash_reference is not None:
    ref = flash_reference(q, k, v, sinks, valid)
    print(f"     vs flash-attn package: fused {((fused-ref).norm()/ref.norm()).item():.2e}, exact {((exact-ref).norm()/ref.norm()).item():.2e}")
nosink = attn._chunked(q, k, v, sinks - 50, valid)
print(f"     sinks matter in this test: {((nosink - exact).norm() / exact.norm()).item():.2f} rel change without them")

# 3. whole model: packed NVFP4 weights against the same weights expanded to bf16 through the release's bf16 path
cfg = dict(num_layers=4, hidden_size=256, head_dim=32, num_heads_q=8, num_heads_kv=4, video_in_channels=48,
           audio_in_channels=64, text_in_channels=80, intermediate_size=256, mm_layers=[0, 3], use_multimodal_rope=True,
           mhc_config=dict(num_stream=4),
           moe_config=dict(num_experts=8, top_k=2, route_scale=5.16, num_heads=4, moe_layers=[1, 2], expert_intermediate_size=128,
                           shared_expert_intermediate_size=128, modality_specific_expert_intermediate_size=128,
                           split_merge_intermediate_size=512))
base = Magi2Transformer(ModelConfig(**cfg))
for name, p in base.named_parameters():
    if "norm" in name: torch.nn.init.normal_(p, 1.0, 0.1)
    elif name.endswith("sinks") or name.endswith("bias"): torch.nn.init.normal_(p, 0.0, 0.5)
    else: torch.nn.init.normal_(p, 0.0, 0.06)
state = {k: v.clone() for k, v in base.state_dict().items()}
qmodel = Magi2Transformer(ModelConfig(**cfg, nvfp4=True, nvfp4_dense=True))
bf, qf = dict(state), {}
for name in qmodel.state_dict():
    for tail, src in ((".qweight", ".weight"), ("_q", "")):
        if name.endswith(tail) and (tail == ".qweight" or ".moe_mlp.W_" in name):
            key = name[: -len(tail)] + src
            w = state[key]
            w3 = w if w.dim() == 3 else w[None]
            p, b, s = refq.quantize(w3.contiguous())
            deq = refq.dequantize(p, b, s).bfloat16().reshape(w.shape)
            bf[key] = deq
            stem = key[: -len(".weight")] if tail == ".qweight" else key
            if w.dim() == 2: p, b, s = p[0], b[0], s[0]
            qf[stem + ".weight"], qf[stem + ".weight_scale"], qf[stem + ".weight_scale_2"] = p, b, s
quantised = {k[: -len(".weight_scale")] for k in qf if k.endswith(".weight_scale")}
for k, v in state.items():
    stem = k[: -len(".weight")] if k.endswith(".weight") else k
    if stem not in quantised and k not in quantised: qf[k] = v
tmp = tempfile.mkdtemp(prefix="magi2test-")
for sub, tensors in (("bf16", bf), ("nvfp4", qf), ("hybrid", qf)):
    os.makedirs(os.path.join(tmp, sub)); save_file({k: v.contiguous() for k, v in tensors.items()}, os.path.join(tmp, sub, "model-00001-of-00001.safetensors"))
# hybrid: a full-precision file of everything but the experts beside the packed shards
save_file({k: v.contiguous() for k, v in bf.items() if ".moe_mlp.W_" not in k}, os.path.join(tmp, "hybrid", "dense-bf16.safetensors"))
m_bf = load_model(ModelConfig(**cfg), os.path.join(tmp, "bf16"), dev)
m_q = load_model(ModelConfig(**cfg), os.path.join(tmp, "nvfp4"), dev)
check("loader: NVFP4 checkpoint detected", m_q.config.nvfp4 and m_q.config.nvfp4_dense and not m_bf.config.nvfp4 and not m_bf.config.nvfp4_dense)
nb = lambda m: sum(t.numel() * t.element_size() for t in m.state_dict().values())
print(f"     in memory: bf16 {nb(m_bf)/2**20:.1f} MiB, packed {nb(m_q)/2**20:.1f} MiB")

L, valid = 128, 120
modality = torch.tensor([0] * 80 + [1] * 16 + [2] * 24 + [2] * 8, device=dev)
x = torch.randn(L, 64, device=dev); text = torch.randn(32, 80, device=dev)
thw = torch.randint(0, 4, (L, 3), device=dev).float()
coords = torch.cat([torch.arange(L, device=dev).float()[:, None] % 7, thw, torch.full((L, 6), 4.0, device=dev)], 1)
tf = torch.randn(L, 64, device=dev)
moes = [m for m in m_q.modules() if hasattr(m, "stackable")]
for m in moes: m.stackable = False  # the release's own loop on both sides: this check is about the loader
outs = {}
for backend in ("chunked", "sdpa"):
    attn._state["backend"] = backend
    outs[backend] = (m_bf(x, text, coords, modality, tf, valid), m_q(x, text, coords, modality, tf, valid))
m_h = load_model(ModelConfig(**cfg), os.path.join(tmp, "hybrid"), dev)
for m in m_h.modules():
    if hasattr(m, "stackable"): m.stackable = False
attn._state["backend"] = "chunked"
hy = m_h(x, text, coords, modality, tf, valid)
check("loader: mixed model (full-precision dense + packed experts)", m_h.config.nvfp4 and not m_h.config.nvfp4_dense and torch.equal(hy, outs["chunked"][1]),
      f"in memory {nb(m_h)/2**20:.1f} MiB, rel diff {((hy - outs['chunked'][1]).norm() / hy.norm()).item():.1e}")
a, b = outs["chunked"]
rel = ((a - b).norm() / a.norm()).item()
check("model: packed NVFP4 == expanded bf16", rel < 2e-3 and torch.isfinite(b).all(), f"rel diff {rel:.2e}, out norm {a.norm().item():.3g}")
rel = ((outs["sdpa"][1] - b).norm() / b.norm()).item()
# A random tiny model amplifies any rounding (hard top-k routing, 4 residual streams): measure how much, with the
# exact kernel on both sides and a bf16-rounding-sized nudge of the attention inputs.
attn._state["backend"] = "chunked"
orig = attn._chunked
attn._BACKENDS["chunked"] = lambda q, k, v, s_, n: orig((q.float() * (1 + 2e-3 * torch.randn_like(q.float()))).to(q.dtype), k, v, s_, n)
nudged = m_q(x, text, coords, modality, tf, valid)
attn._BACKENDS["chunked"] = orig
amp = ((nudged - b).norm() / b.norm()).item()
check("model: fused attention within the model's own rounding sensitivity", rel < 3 * amp, f"fused-vs-exact {rel:.2e}, same-size nudge {amp:.2e}")

# 3a. routed experts: the grouped (batched) path and the release's one-expert-at-a-time loop, each against the
# exact answer (4-bit values and all products in fp32)
for m in moes: m.stackable = True  # (off by default; the test turns it on)
import inference.model.magi2 as M
moe_t = m_q.block.layers[1].mlp.moe_mlp
xt = torch.randn(300, moe_t.num_heads, moe_t.d_head, device=dev).bfloat16()
probs_t, ids_t = moe_t._route(xt)
exact = torch.zeros(300, moe_t.num_heads, moe_t.d_head, device=dev)
fx = moe_t.d_expert
for h in range(moe_t.num_heads):
    for j in range(moe_t.top_k):
        for e in ids_t[h][:, j].unique().tolist():
            rows_e = (ids_t[h][:, j] == e).nonzero().squeeze(1)
            i = h * moe_t.num_experts + e
            wgu = nvfp4.dequant_reference(moe_t.W_gate_up_q[i], moe_t.W_gate_up_b[i], moe_t.W_gate_up_s[i], torch.float32)
            wd = nvfp4.dequant_reference(moe_t.W_down_q[i], moe_t.W_down_b[i], moe_t.W_down_s[i], torch.float32)
            xe = xt[rows_e, h].float()
            y = M.swiglu7_pair(xe @ wgu[:fx].t(), xe @ wgu[fx:].t()) @ wd.t()
            exact[rows_e, h] += y * probs_t[h][rows_e, j][:, None]
err = lambda t: ((t.float() - exact).norm() / exact.norm()).item()
loop_err = err(moe_t._experts(xt, probs_t, ids_t))
worst = 0.0
for rows_budget in (65536, 64, 1):
    M._MOE_GROUP_ROWS = rows_budget
    worst = max(worst, err(moe_t._experts_packed(xt, probs_t, ids_t)))
M._MOE_GROUP_ROWS = 65536
check("experts: grouped path == exact", moe_t.stackable and worst < 1e-2 and worst <= loop_err * 1.05, f"grouped {worst:.2e}, release loop {loop_err:.2e} (error against exact fp32)")

# 3b. four ranks: each loads exactly its quarter of the experts, and the four quarters together compute what one
# rank computes (the MoE layer run by hand with the rank-to-rank exchange replaced by slicing)
from inference.infra import parallel
real_ws, real_rank = parallel.world_size, parallel.rank
moe_full = m_q.block.layers[1].mlp.moe_mlp
E = moe_full.num_experts
xin = torch.randn(96, moe_full.num_heads * moe_full.d_head, device=dev).bfloat16()
want = moe_full(xin)  # grouped path
got = torch.zeros_like(want).view(96, moe_full.num_heads, moe_full.d_head)
slices_ok = True
try:
    parallel.world_size = lambda: 4
    for r in range(4):
        parallel.rank = lambda r=r: r
        m_r = load_model(ModelConfig(**cfg), os.path.join(tmp, "nvfp4"), dev)
        moe = m_r.block.layers[1].mlp.moe_mlp
        lo, hi = moe.head_start * E, (moe.head_start + moe.local_heads) * E
        for n in ("W_gate_up_q", "W_gate_up_b", "W_gate_up_s", "W_down_q", "W_down_b", "W_down_s"):
            u, w = getattr(moe, n), getattr(moe_full, n)[lo:hi]
            slices_ok &= torch.equal(u.view(torch.uint8) if u.dtype == torch.float8_e4m3fn else u, w.view(torch.uint8) if w.dtype == torch.float8_e4m3fn else w)
        heads = xin.view(96, moe.num_heads, moe.d_head)[:, moe.head_start : moe.head_start + moe.local_heads]
        got[:, moe.head_start : moe.head_start + moe.local_heads] = moe._experts_packed(heads, *moe._route(heads))
        del m_r
finally:
    parallel.world_size, parallel.rank = real_ws, real_rank
check("4 ranks: each holds exactly its quarter of the experts", slices_ok)
rel = ((got.view_as(want).float() - want.float()).norm() / want.float().norm()).item()
check("4 ranks: quarters together == one rank", rel < 1e-3, f"rel diff {rel:.2e}")

# 4. the weight server gives the same model as the local files
port = 29791
srv = subprocess.Popen([sys.executable, os.path.join(ROOT, "tools", "wserver.py"), os.path.join(tmp, "nvfp4"), "127.0.0.1", str(port)], stdout=subprocess.DEVNULL)
time.sleep(1.0)
try:
    os.environ["MAGI2_WEIGHTS"] = f"tcp://127.0.0.1:{port}"
    m_r = load_model(ModelConfig(**cfg), "/nonexistent", dev)
    same = all(torch.equal(u.view(torch.uint8) if u.dtype == torch.float8_e4m3fn else u, w.view(torch.uint8) if w.dtype == torch.float8_e4m3fn else w)
               for u, w in zip(m_r.state_dict().values(), m_q.state_dict().values()))
    check("weight server: remote load == local load", same)
finally:
    os.environ.pop("MAGI2_WEIGHTS", None); srv.terminate()
print("ALL PASS" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)
