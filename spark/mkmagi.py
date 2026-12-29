# Writes the two MAGI-2 "app mode" workflows (one simple screen each) into ComfyUI's workflow folder.
# Run with any python3:  python3 spark/mkmagi.py <ComfyUI base directory>/user/default/workflows
import json, os, sys, uuid
W = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/ComfyUI/user/default/workflows")
PROMPT_T = "Describe the scene, the action, the camera move and the sound."
PROMPT_I = "Describe what happens after this first frame: the action, the camera move and the sound."

def widget(name, typ, label=None):
    w = {"name": name, "type": typ, "widget": {"name": name}, "link": None}
    if label: w["label"] = label
    return w

def build(name, image):
    wid = str(uuid.uuid4())
    gen = {"id": 1, "type": "MAGI2Generate", "pos": [420, 120], "size": [460, 420], "flags": {}, "order": 1, "mode": 0,
           "inputs": [widget("prompt", "STRING", "Prompt"),
                      widget("seconds", "FLOAT", "Clip length in seconds (2 to 15)"),
                      widget("resolution", "COMBO", "Resolution (720p is much slower and needs the 4-bit weights)"),
                      widget("frame_rate", "COMBO", "Frames per second (25 is smoother and slower)"),
                      widget("shape", "COMBO", "Shape"),
                      widget("weights", "COMBO", "Weights (mixed precision is the best; use 4-bit for 720p or 25 fps)"),
                      widget("seed", "INT", "Seed (change it for a different take)"),
                      {"name": "first_frame", "type": "IMAGE", "shape": 7, "link": 2 if image else None}],
           "outputs": [{"name": "video", "type": "VIDEO", "links": [1]}],
           "properties": {"Node name for S&R": "MAGI2Generate"},
           "widgets_values": [PROMPT_I if image else PROMPT_T, 5.0, "540p", "12.5", "16:9",
                              "Mixed precision (best quality)", 42, "randomize"]}
    save = {"id": 2, "type": "SaveVideo", "pos": [940, 120], "size": [640, 520], "flags": {}, "order": 2, "mode": 0,
            "inputs": [{"name": "video", "type": "VIDEO", "link": 1}, widget("filename_prefix", "STRING"),
                       widget("format", "COMBO"), widget("codec", "COMBO")],
            "outputs": [],
            "properties": {"Node name for S&R": "SaveVideo"}, "widgets_values": ["video/MAGI2", "auto", "auto"]}
    nodes, links = [gen, save], [[1, 1, 0, 2, 0, "VIDEO"]]
    fields = []
    if image:
        load = {"id": 3, "type": "LoadImage", "pos": [60, 120], "size": [320, 360], "flags": {}, "order": 0, "mode": 0,
                "inputs": [widget("image", "COMBO", "First frame"), widget("upload", "IMAGEUPLOAD")],
                "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [2]}, {"name": "MASK", "type": "MASK", "links": None}],
                "properties": {"Node name for S&R": "LoadImage"}, "widgets_values": ["fox_first.png", "image"]}
        nodes.insert(0, load); links.append([2, 3, 0, 1, 7, "IMAGE"])
        fields.append((3, "image", "First frame"))
    fields += [(1, "prompt", "Prompt"), (1, "seconds", "Clip length in seconds (2 to 15)"),
               (1, "resolution", "Resolution (720p is much slower and needs the 4-bit weights)"),
               (1, "frame_rate", "Frames per second (25 is smoother and slower)"), (1, "shape", "Shape"),
               (1, "weights", "Weights (mixed precision is the best; use 4-bit for 720p or 25 fps)"),
               (1, "seed", "Seed (change it for a different take)")]
    d = {"id": wid, "revision": 0, "last_node_id": 3, "last_link_id": 2, "nodes": nodes, "links": links, "groups": [],
         "definitions": {"subgraphs": []}, "config": {},
         "extra": {"linearMode": True, "linearData": {"inputs": [["%s:%s:%s" % (wid, n, w), label] for n, w, label in fields], "outputs": [2]}},
         "version": 0.4}
    json.dump(d, open(os.path.join(W, name + ".app.json"), "w"))
    print("wrote", name + ".app.json")

build("MAGI-2 Text to video", False)
build("MAGI-2 Image to video", True)
