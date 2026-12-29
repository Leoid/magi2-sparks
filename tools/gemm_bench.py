# Added for the 4-Spark port: how fast are the expert layers' matrix products on this GPU, by shape and dtype.
import time
import torch

dev = torch.device("cuda")
def bench(fn, reps=20):
    fn(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(reps): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / reps

print(torch.__version__, torch.cuda.get_device_name(0), flush=True)
d, f2 = 512, 4096
for dtype in (torch.bfloat16, torch.float16, torch.float32):
    w = torch.randn(f2, d, device=dev, dtype=dtype)
    wt = w.t().contiguous()
    for n in (256, 960, 4096, 16384, 65536):
        x = torch.randn(n, d, device=dev, dtype=dtype)
        flops = 2 * n * d * f2
        a = bench(lambda: x @ w.t()); b = bench(lambda: x @ wt); c = bench(lambda: torch.nn.functional.linear(x, w))
        print(f"{str(dtype)[6:]:9s} n={n:6d}: x@w.t() {a*1e3:7.3f} ms ({flops/a/1e12:5.1f} TF)  x@wt {b*1e3:7.3f} ms ({flops/b/1e12:5.1f} TF)  linear {c*1e3:7.3f} ms ({flops/c/1e12:5.1f} TF)", flush=True)
# batched: 64 experts x 1024 tokens
for dtype in (torch.bfloat16, torch.float16):
    X = torch.randn(64, 1024, d, device=dev, dtype=dtype); W = torch.randn(64, f2, d, device=dev, dtype=dtype); Wt = W.transpose(1, 2).contiguous()
    flops = 2 * 64 * 1024 * d * f2
    a = bench(lambda: torch.bmm(X, W.transpose(1, 2)), 5); b = bench(lambda: torch.bmm(X, Wt), 5)
    print(f"{str(dtype)[6:]:9s} bmm 64x1024: transposed view {a*1e3:7.2f} ms ({flops/a/1e12:5.1f} TF)  contiguous {b*1e3:7.2f} ms ({flops/b/1e12:5.1f} TF)", flush=True)
    def loop():
        for i in range(64): X[i] @ Wt[i]
    c = bench(loop, 5); print(f"{str(dtype)[6:]:9s} loop of 64 products: {c*1e3:7.2f} ms ({flops/c/1e12:5.1f} TF)", flush=True)
# the SwiGLU in between, as the release writes it
g = torch.randn(65536, 4096, device=dev).bfloat16()
def swiglu():
    gate, lin = g[:, :2048].float().clamp(max=7.0), g[:, 2048:].float().clamp(-7.0, 7.0)
    return (gate * torch.sigmoid(1.702 * gate) * (lin + 1)).bfloat16()
t = bench(swiglu, 5); print(f"SwiGLU on 65536 rows (release form): {t*1e3:.1f} ms", flush=True)
