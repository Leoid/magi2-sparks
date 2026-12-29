# Added for the 4-Spark port: one routed-expert layer at real size with random weights, release loop against the
# fast path (time for one rank's 4 heads of one layer, and agreement).
import sys, time
import torch
from inference.common.magi2_config import MoEConfig
from inference.model.magi2 import MultiHeadMoE
from inference.infra import kernels

dev = torch.device("cuda"); torch.manual_seed(0)
tokens = int(sys.argv[1]) if len(sys.argv) > 1 else 30737
moe = MultiHeadMoE(8192, MoEConfig(), quant=True).to(dev)
E, heads = moe.num_experts, 4
moe.local_heads, moe.head_start = heads, 0  # as on one of four ranks
with torch.no_grad():
    moe.router.weight.normal_(0, 0.05); moe.router.expert_bias.zero_()
    for n in ("W_gate_up", "W_down"):
        getattr(moe, n + "_q")[: heads * E].random_(0, 256)
        getattr(moe, n + "_b").view(torch.uint8)[: heads * E].random_(0x38, 0x48)
        getattr(moe, n + "_s").fill_(2e-4)
    x = torch.randn(tokens, heads, moe.d_head, device=dev).bfloat16()
    def run(fn):
        torch.cuda.synchronize(); t = time.perf_counter(); y = fn(); torch.cuda.synchronize(); return y, time.perf_counter() - t
    routed, t_route = run(lambda: moe._route(x))
    moe._experts_packed(x[:2000], *moe._route(x[:2000]))  # warm-up (kernel build)
    fast, t_fast = run(lambda: moe._experts_packed(x, *routed))
    fast, t_fast = run(lambda: moe._experts_packed(x, *routed))
    loop, t_loop = run(lambda: moe._experts(x, *routed))
    rel = ((fast.float() - loop.float()).norm() / loop.float().norm()).item()
    print(f"{tokens} tokens, 4 heads: route {t_route:.3f} s, release loop {t_loop:.2f} s, fast path {t_fast:.2f} s (fused kernel {'yes' if kernels._kernel is not None else 'no'}), rel diff {rel:.2e}")
    print(f"per step (36 layers): loop {36 * t_loop:.1f} s, fast {36 * t_fast:.1f} s; peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    _, t_route = run(lambda: moe._route(x)); print(f"route again (warm): {t_route:.3f} s")
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        moe._experts_packed(x, *routed); moe._route(x); torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=16, max_name_column_width=44)[:5200])
