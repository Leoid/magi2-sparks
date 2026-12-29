# MAGI-2 on four DGX Sparks (unofficial port)

> **Non-commercial use only.** This repository is a modified copy of Sand AI's MAGI-2 inference code and is covered by
> the [MAGI Model Community License Agreement v1.0](LICENSE), the same as the original. That agreement restricts
> commercial use, redistribution and using the model or its outputs to train other models; read it before you use
> anything here. See [NOTICE](NOTICE). This is not an official Sand AI project and is not endorsed by them.

This is a fork of the official [MAGI-2 inference code](https://github.com/SandAI-org/MAGI-2) (their README is kept as
[README-MAGI-2.md](README-MAGI-2.md)) with the changes I needed to run the 482B video-and-sound model on **four DGX
Spark class machines** (GB10, 128 GB unified memory each) joined by their RoCE link.

It is a draft from one setup. It works on my four machines; I have not tried it anywhere else, and parts of it are
rough. I am sharing it in case it saves someone some time. Corrections are welcome.

[![a 15 s clip made with this port](assets/spark-shot1.gif)](assets/spark-shot1.mp4)

*A 15 s, 896x512, 12.5 fps clip made with this port on four Sparks (all 4-bit weights, one reference image, about
32 minutes of generating). The preview is silent and at half the frame rate; [the clip itself](assets/spark-shot1.mp4)
has sound. It is a fan-made test: the characters belong to their respective owners, and nothing here is affiliated with
or endorsed by them.*

## What it does

The release expects eight large GPUs and the 965 GB bf16 checkpoint. Four Sparks have about 116 GB free each, so:

- **Quantized weights stay packed in memory.** The 4-bit NVFP4 checkpoint is loaded as it is (about 71 GiB per Spark)
  and each weight is expanded only while it is used, with comfy-kitchen's CUDA decoder.
- **Each Spark loads only its quarter of the experts.** The release's expert parallelism is kept, with world size 4.
- **A small weight server.** Only the head Spark needs the checkpoint on disk; the other three read their share over
  the cluster link (`tools/wserver.py`).
- **Attention without the flash-attn package** (no aarch64 build): torch's scaled-dot-product attention, with the
  model's "sink" folded in as one extra key. `MAGI2_ATTN=chunked` is a slow exact version to compare against.
- **Two stages per run.** The Qwen3.5-27B text encoder (52 GB) and the video model do not fit together, so a run loads
  the text encoder, writes the conditions to a file, frees it, then loads the video model.
- **A faster expert path for this GPU.** Plain bf16 matrix products are fast on the GB10 but `torch.bmm` and
  elementwise temporaries are not, so the experts run as a loop of products into one buffer plus one fused Triton
  SwiGLU (`inference/infra/kernels.py`). `MAGI2_MOE=loop` gives the release's own loop.
- **A direct text-encoder loader** (safetensors straight to the GPU), about 30 s instead of about 4 minutes here.
- **Optional mixed precision.** A folder may hold a full-precision file of the non-expert weights beside the 4-bit
  shards (the first file to name a tensor wins). See "Mixed-precision weights" below.
- **A ComfyUI node and two app-mode workflows** (see "ComfyUI app" below).
- **A low-memory stop.** On unified memory, running out can freeze the machine, so the launcher stops the run when any
  Spark falls under 3 GB free.

The list of changed and added files is in [MODIFICATIONS.md](MODIFICATIONS.md).

## Numbers from my machines

Four Sparks through a switch, 16 steps, turbo video decoder, one clip per run.

| Clip | Tokens | Weights | Per step | Generating | Free memory per Spark |
|---|---|---|---|---|---|
| 5 s, 896x512, 12.5 fps | 30,737 | all 4-bit | about 30 s | about 8 min | about 35 GB |
| 5 s, 896x512, 12.5 fps | 30,737 | mixed | about 30 s | about 8 min | 7 to 11 GB |
| 15 s, 896x512, 12.5 fps, one reference image | 94,019 | all 4-bit | about 118 s | about 32 min | 22 to 25 GB |

Add about 1 minute for the text-encoder stage and 2 to 3 minutes to load the video model, on every run.

Not measured: 720p, 25 fps. The mixed model does not fit clips much larger than the first row.

With the release's own expert loop the first row took about 48 s per step.

## What you need

- Four DGX Spark class machines (I use ASUS Ascent GX10) with the RoCE cluster link up, and password-less ssh from
  the head Spark to the other three.
- On every Spark, a Python 3.12 environment with: torch 2.11 (cu130, aarch64), triton 3.6, comfy-kitchen (0.2.39 here,
  with its CUDA backend), diffusers 0.38, safetensors, imageio, imageio-ffmpeg, soundfile. On the head Spark also
  transformers **5.17.0 exactly** (the text encoder checks it) and huggingface-hub below 2. I reused an existing
  ComfyUI environment for torch, triton and comfy-kitchen, so I have no tested requirements file to offer.
- Weights on the head Spark only, in `~/models/magi2/` (or set `MAGI2_CKPT_ROOT`):

```
transformer-nvfp4/   the shards of mesmertech/MAGI-2-NVFP4 (272 GB)
text_encoder/        from sand-ai/MAGI-2 (Qwen3.5-27B, 52 GB)
vae/  turbo_vae/  ear_vae/                      from sand-ai/MAGI-2
base-small/audio_latent_stats.safetensors      from sand-ai/MAGI-2
```

The paths are in `configs/magi2-spark.json`.

## Setup

1. Put this repository at `~/magi2/code` on all four Sparks, and the environment at `~/magi2/venv`.
2. Copy `spark/node.sh` to `~/magi2/node.sh` on all four, and `spark/magi2.sh` to `~/magi2.sh` on the head Spark.
3. Copy `spark/cluster.conf.example` to `~/magi2/cluster.conf` on all four and fill in your addresses, ssh targets and
   RoCE device names.

The scripts in `spark/` were made configurable for this repository after my own runs, which used fixed addresses. The
configurable version passes a syntax check but I have not run it yet; I will update this line when I have.

## Use

On the head Spark:

```bash
~/magi2.sh gen "A red fox trots across fresh snow at dawn ..." --seconds 5 --res 540p --fps 12.5 --seed 42
~/magi2.sh batch samples.json     # same fields as the release's --samples, including reference_groups
~/magi2.sh status
~/magi2.sh stop
```

Clips land in `~/magi2/output`, logs in `~/magi2/logs`. Environment switches: `MAGI2_MODEL` (folder name under the
weights root), `MAGI2_REUSE=1` (reuse saved text features), `MAGI2_PROFILE=1` (per-step timing), `MAGI2_MOE=loop`,
`MAGI2_FUSED=0`, `MAGI2_TE_DIRECT=0`, `MAGI2_MIN_FREE_GB`, `MAGI2_NEED_GB`.

Prompt enhancement is off (`--no-enhance`); it needs an outside LLM. The upstream README explains that the model was
trained on long structured captions, and in my tests writing the prompt in that format by hand (see
`assets/sample_000.txt`) made a large difference. Reference images work through `reference_groups` in a samples file.

## ComfyUI app

![the MAGI-2 text-to-video app in ComfyUI](assets/comfyui-app.png)

`spark/comfy-magi2/` is a ComfyUI node that runs `~/magi2.sh` and returns the clip. It does not load MAGI-2 into
ComfyUI; ComfyUI only has to run on the head Spark.

1. Copy `spark/comfy-magi2/` into ComfyUI's `custom_nodes/` and restart ComfyUI.
2. Copy the two files in [`spark/workflows/`](spark/workflows) into `user/default/workflows/` of your ComfyUI, or open
   them from the workflow menu: "MAGI-2 Text to video" and "MAGI-2 Image to video". They open in app mode, one simple
   screen each (prompt, seconds, resolution, frame rate, shape, weights, seed). `spark/mkmagi.py` regenerates them.

The node and the apps come from my own ComfyUI (0.42.3), which also hosts another multi-Spark model, so treat them as
an example to adapt. I use them daily with my own save node; the copy here uses the stock SaveVideo node instead. With
that change the workflow opens in app mode without node errors (the screenshot), but I have not yet run a clip through
it.

## Mixed-precision weights

`DAGroup-PKU/RBA-MAGI-2-NVFP4` ships one 37 GB file, `model-00001-of-00037.safetensors`, with every non-expert weight
in full precision. Put hard links to it and to the 4-bit shards in one folder:

```bash
cd ~/models/magi2 && mkdir transformer-hybrid
ln rba-dense/model-00001-of-00037.safetensors transformer-hybrid/dense-bf16.safetensors
for f in transformer-nvfp4/model-*.safetensors; do ln "$f" transformer-hybrid/; done
```

`node.sh` uses `transformer-hybrid` by default; set `MAGI2_MODEL=transformer-nvfp4` for the all-4-bit model. The mixed
model takes about 96 GiB per Spark, which leaves room only for small clips. I have not yet made a clean side-by-side to
say how much better it looks.

## Checks

`tests/test_port.py` runs on one CUDA card with a tiny random model: the packed decoders against the quantiser's own
reference, the fused attention against the exact one, the fast expert path against the release's loop, four ranks
against one, and the weight server against a local load. `tools/smoke.py` checks the cluster link, attention and the
decoder on the four Sparks before a real run.

## Limits and loose ends

- One clip at a time, and nothing else can hold memory on the Sparks while it runs.
- Every run pays the loading time again; there is no service that keeps the model loaded.
- 4-bit weights are not the original model. I cannot compare against the full-precision checkpoint here.
- Tested with one seed of a few prompts, not with any benchmark.

## Credits

- [Sand AI](https://github.com/SandAI-org/MAGI-2) for MAGI-2 and its inference code.
- [mesmertech/MAGI-2-NVFP4](https://huggingface.co/mesmertech/MAGI-2-NVFP4) for the 4-bit weights.
- [DAGroup-PKU/RBA-MAGI-2-NVFP4](https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4) for the full-precision
  non-expert file.
- comfy-kitchen for the NVFP4 decoder.

The port was written with a lot of help from Claude.

Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved, for the original materials. Modified files are marked in
[MODIFICATIONS.md](MODIFICATIONS.md).
