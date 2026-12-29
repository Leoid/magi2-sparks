# Modifications to the MAGI-2 inference code

This repository is an unofficial modification of Sand AI's MAGI-2 inference code, based on
https://github.com/SandAI-org/MAGI-2 at commit `bb7cae9`. It stays under the
[MAGI Model Community License Agreement v1.0](LICENSE). References to Sand AI identify the source and imply no
endorsement.

## Modified files

| File | Change |
|---|---|
| `inference/common/magi2_config.py` | Two flags set by the loader: experts packed, other weights packed. |
| `inference/infra/checkpoint.py` | Rewritten: detects NVFP4 checkpoints, keeps them packed, loads only this rank's expert rows, reads from a folder or from the weight server. |
| `inference/model/magi2.py` | Packed (NVFP4) linear layers and experts, the fast expert path, attention moved to `infra/attn.py`, timing sections. |
| `inference/model/text_encoder.py` | Direct safetensors-to-GPU loader; the host copy is kept only when offloading. |
| `inference/model/ear_vae.py` | flash-attn replaced by plain attention; checkpoint loaded with `weights_only=True`. |
| `inference/model/vae2_2.py` | Checkpoint loaded with `weights_only=True`. |
| `inference/pipeline/pipeline.py` | Stages `encode` / `generate` with a conditions file; per-step timing; rank 0 releases the transformer before the final decode. |
| `inference/pipeline/entry.py` | `--stage`, the conditions path, the "last sample" flag. |
| `inference/utils/logger.py` | Output is flushed. |
| `README.md` | Replaced; the original is kept unchanged as `README-MAGI-2.md`. |

## Added files

| File | Purpose |
|---|---|
| `inference/infra/nvfp4.py` | NVFP4 decoding (plain torch reference and comfy-kitchen's CUDA kernel). |
| `inference/infra/attn.py` | Attention with sinks on torch SDPA, plus an exact chunked version. |
| `inference/infra/source.py` | Safetensors readers: local files and the weight server. |
| `inference/infra/kernels.py` | Fused Triton SwiGLU. |
| `inference/infra/prof.py` | Per-step timing. |
| `configs/magi2-spark.json` | Paths for the packed checkpoint. |
| `tools/wserver.py`, `tools/smoke.py`, `tools/gemm_bench.py`, `tools/moe_bench.py` | Weight server, cluster smoke test, two small benchmarks. |
| `spark/` | Launcher scripts, cluster settings example, a ComfyUI node (`comfy-magi2/`), its two app-mode workflows (`workflows/`) and their generator. |
| `assets/comfyui-app.png` | Screenshot of the text-to-video app. |
| `tests/` | Offline checks on a tiny random model. |
| `assets/spark-shot1.gif`, `assets/spark-shot1.mp4` | A test clip made with this port (model output), and a silent preview of it. |
| `MODIFICATIONS.md` | This file. |

Nothing else was changed.
