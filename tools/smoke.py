# Added for the 4-Spark port: a quick check of the cluster exchange, the attention kernel and the 4-bit decoder on
# the real hardware, without loading the model. Run on every rank like the generate stage.
import sys
import time

import torch

from inference.infra import attn, nvfp4, parallel

dev = parallel.init_distributed()
r, ws = parallel.rank(), parallel.world_size()
say = lambda *a: print(f"[smoke r{r}]", *a, flush=True)
t = time.time(); parallel.barrier(); say(f"world {ws}, first barrier {time.time() - t:.1f} s")

# exchange: round trip is the identity, and its speed at a 30K-token video's size
x = torch.randn(1024, 16, 8, device=dev) + r
say("exchange round trip ok:", torch.equal(parallel.head_to_seq(parallel.seq_to_head(x)), x))
rows = int(sys.argv[1]) if len(sys.argv) > 1 else 30720
q = torch.randn(rows // ws, 64, 128, device=dev).bfloat16()
kv = torch.randn(rows // ws, 8, 128, device=dev).bfloat16()
parallel.barrier(); torch.cuda.synchronize(); t = time.time()
for _ in range(3):
    qh = parallel.seq_to_head(q); kh = parallel.seq_to_head(kv); vh = parallel.seq_to_head(kv)
torch.cuda.synchronize(); a2a = (time.time() - t) / 3
say(f"exchange of q/k/v for {rows} tokens: {a2a * 1000:.0f} ms ({(q.numel() + 2 * kv.numel()) * 2 / 2**20 / a2a:.0f} MiB/s out of this rank)")

# attention: fused kernel against the exact one on a small case, then its speed at full size
sinks = torch.randn(qh.shape[1], device=dev) * 2 + 5
n = 2048
exact = attn._chunked(qh[:n], kh[:n], vh[:n], sinks, n - 40)
for name in ("flash", "sdpa"):
    try:
        got = attn._BACKENDS[name](qh[:n], kh[:n], vh[:n], sinks, n - 40)
        say(f"attention {name}: rel diff to exact {((got - exact).norm() / exact.norm()).item():.2e}")
    except Exception as exc:  # noqa: BLE001
        say(f"attention {name}: unavailable ({type(exc).__name__}: {str(exc)[:160]})")
out = attn.attention_with_sinks(qh, kh, vh, sinks, rows - 100)
torch.cuda.synchronize(); t = time.time()
out = attn.attention_with_sinks(qh, kh, vh, sinks, rows - 100)
torch.cuda.synchronize()
say(f"attention at {rows} tokens, {qh.shape[1]} heads: {time.time() - t:.2f} s per layer ({attn._state['backend']}), finite {bool(torch.isfinite(out).all())}")
del out, qh, kh, vh, q, kv

# 4-bit decode: one expert's matrices, fast path against the plain one, and the rate
packed = torch.randint(0, 256, (4096, 256), dtype=torch.uint8, device=dev)
block = torch.randint(0x30, 0x48, (4096, 32), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
scale = torch.tensor(0.01, device=dev)
fast, ref = nvfp4.dequant(packed, block, scale), nvfp4.dequant_reference(packed, block, scale)
torch.cuda.synchronize(); t = time.time()
for _ in range(256):
    w = nvfp4.dequant(packed, block, scale)
torch.cuda.synchronize(); dt = time.time() - t
say(f"4-bit decode: fast kernel {'yes' if nvfp4._kitchen() else 'no'}, equals plain {torch.equal(fast, ref)}, {256 * w.numel() / dt / 1e9:.1f} G weights/s")
x = torch.randn(960, 512, device=dev).bfloat16()
torch.cuda.synchronize(); t = time.time()
for _ in range(256):
    w = nvfp4.dequant(packed, block, scale); y = x @ w[:2048].t(); z = x @ w[2048:].t()
torch.cuda.synchronize()
say(f"256 experts (decode + 2 GEMMs, 960 tokens each): {time.time() - t:.2f} s")
parallel.barrier(); say("done")
