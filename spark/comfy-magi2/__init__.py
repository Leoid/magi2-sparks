"""MAGI-2 on four Sparks, as one ComfyUI node (ComfyUI runs on the head Spark).

The node does not load MAGI-2 into ComfyUI: it runs ~/magi2.sh, which starts MAGI-2's own processes on the four Sparks,
and hands the finished clip back as a VIDEO. ComfyUI's own models are unloaded first, because MAGI-2 needs the memory.

Optional, and specific to my setup: the same ComfyUI also hosts the multi-Spark MiniMax H3 nodes (~/h3). If that kit
is present, its four-Spark group is closed and its workers are stopped for the run and started again afterwards.
Without it those steps do nothing.
"""
import logging
import os
import re
import subprocess
import sys
import time

import numpy as np
from PIL import Image

import comfy.model_management as mm
import comfy.utils
from comfy_api.latest import ComfyExtension, InputImpl, io

HOME = os.path.expanduser("~")
MAGI = os.path.join(HOME, "magi2")
H3_NODE = os.path.join(HOME, "h3", "h3_node.sh")


def _workers() -> tuple[str, ...]:
    """The ssh targets of the three other Sparks, from ~/magi2/cluster.conf (WORKERS="a b c")."""
    try:
        text = open(os.path.join(MAGI, "cluster.conf")).read()
    except OSError:
        return ()
    hit = re.search(r'^WORKERS="?([^"#\n]*)', text, re.M)
    return tuple(hit.group(1).split()) if hit else ()


WORKERS = _workers()
STEP = re.compile(r"\[magi2\] step (\d+)/(\d+)")


def _sh(cmd: str, timeout: int = 120) -> str:
    return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout).stdout.strip()


def _release_h3() -> None:
    """Free the Sparks' memory of H3: its group, ComfyUI's loaded models, and the worker processes."""
    for name, module in list(sys.modules.items()):
        if name.endswith("minimax_sp.sp_group") or name == "sp_group":
            group = module.active_group()
            if group is not None:
                logging.info("[magi2] closing the H3 four-Spark group")
                group.shutdown()
    mm.unload_all_models()
    mm.cleanup_models()
    mm.soft_empty_cache()
    if os.path.isfile(H3_NODE):
        for host in WORKERS:
            _sh(f"ssh -o ConnectTimeout=8 {host} '~/h3/h3_node.sh stop' </dev/null")


def _restart_h3_workers() -> None:
    if not os.path.isfile(H3_NODE):
        return
    for rank, host in enumerate(WORKERS, 1):
        out = _sh(f"ssh -o ConnectTimeout=8 {host} '~/h3/h3_node.sh start worker {rank}' </dev/null")
        logging.info("[magi2] H3 worker back: %s", out.splitlines()[-1] if out else host)


WEIGHTS = {
    "Mixed precision (best quality)": "transformer-hybrid",
    "All 4-bit (for 720p, 25 fps or long clips)": "transformer-nvfp4",
}


class MAGI2Generate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MAGI2Generate",
            display_name="MAGI-2 video with sound (4 Sparks)",
            category="video",
            description="Makes a clip with sound with MAGI-2 on the four Sparks. Connect a picture to start the clip "
            "from it. Other models are unloaded while this runs.",
            inputs=[
                io.String.Input("prompt", multiline=True, default="", tooltip="What happens in the clip, and what is heard."),
                io.Float.Input("seconds", default=5.0, min=2.0, max=15.0, step=0.5),
                io.Combo.Input("resolution", options=["540p", "720p"], tooltip="720p takes several times longer."),
                io.Combo.Input("frame_rate", options=["12.5", "25"], tooltip="25 fps doubles the work."),
                io.Combo.Input("shape", options=["16:9", "9:16", "4:3", "3:4", "1:1", "21:9"]),
                io.Combo.Input("weights", options=list(WEIGHTS), tooltip="Mixed precision keeps attention and routing "
                               "exact and leaves little memory: it is for 540p at 12.5 fps. All 4-bit fits bigger clips."),
                io.Int.Input("seed", default=42, min=0, max=2**31 - 1, control_after_generate=True),
                io.Image.Input("first_frame", optional=True, tooltip="Optional: the clip starts from this picture."),
            ],
            outputs=[io.Video.Output("video")],
        )

    @classmethod
    def execute(cls, prompt, seconds, resolution, frame_rate, shape, weights, seed, first_frame=None) -> io.NodeOutput:
        if not prompt.strip():
            raise ValueError("MAGI-2 needs a prompt")
        name = "magi2-" + time.strftime("%Y%m%d-%H%M%S")
        cmd = [os.path.join(HOME, "magi2.sh"), "gen", prompt.strip(), "--seconds", str(seconds), "--res", resolution,
               "--fps", frame_rate, "--ar", shape, "--seed", str(seed), "--name", name]
        if first_frame is not None:
            path = os.path.join(MAGI, "run", name + ".png")
            Image.fromarray((first_frame[0, ..., :3].clamp(0, 1) * 255).round().byte().cpu().numpy().astype(np.uint8)).save(path)
            cmd += ["--image", path]
        _release_h3()
        bar, lines = None, []
        env = dict(os.environ, MAGI2_MODEL=WEIGHTS[weights])
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
        try:
            for line in proc.stdout:
                line = line.rstrip()
                lines.append(line)
                logging.info(line)
                hit = STEP.search(line)
                if hit:
                    bar = bar or comfy.utils.ProgressBar(int(hit.group(2)))
                    bar.update_absolute(int(hit.group(1)))
                if mm.processing_interrupted():
                    raise mm.InterruptProcessingException()
            code = proc.wait()
        except BaseException:
            _sh(os.path.join(HOME, "magi2.sh") + " stop")
            proc.wait()
            raise
        finally:
            _restart_h3_workers()
        video = os.path.join(MAGI, "output", name + ".mp4")
        if code != 0 or not os.path.isfile(video):
            stopped = [line for line in lines if "[magi2] stopped:" in line]
            raise RuntimeError("MAGI-2 failed: " + " | ".join(stopped or lines[-4:]))
        return io.NodeOutput(InputImpl.VideoFromFile(video))


class MAGI2Extension(ComfyExtension):
    async def get_node_list(self):
        return [MAGI2Generate]


async def comfy_entrypoint() -> ComfyExtension:
    return MAGI2Extension()
