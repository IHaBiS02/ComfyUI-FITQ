#!/usr/bin/env python3
"""4-way MOSS-Image SnapRef benchmark (BF16 vs INT8-RTN vs INT8-LDLQ vs FITQ-LDLQ).

Follows the official SnapRef Moss workflow:
  - SnapRefMossAdvanced (snapref_moss_v1_pre1.safetensors, strength=1.0, fidelity=1.0)
  - SkipLayerGuidanceDiTSimple (single_layers="22", start=0.0, end=1.0)
  - 1024x1024, euler/simple, CFG 4.0, 20 steps
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

FITQ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT_DIR = os.path.dirname(FITQ_DIR)
COMFY_DIR = os.path.join(ROOT_DIR, "ComfyUI")
OPT_DIR = os.path.join(ROOT_DIR, "rtx3050-comfy-opt")

sys.path.insert(0, os.path.join(FITQ_DIR, "tests"))
from bench_dit_e2e import compare_imgs

POS_PROMPT = (
    "rating:general, 1girl, solo, sitting at an outdoor sunny cafe holding a cup of tea, "
    "smiling gently, afternoon sunlight, warm bokeh background, upper body"
)
NEG_PROMPT = "nsfw, worst quality, low quality, bad anatomy, watermark, text, jpeg artifact"

WORKER = r"""
import importlib.util, json, os, statistics, sys, time

sys.argv = ["main.py", "--use-ck-attention", "--feature-flag", "rtx3050_opt"]
sys.path.insert(0, os.environ["COMFY_DIR"])
sys.path.insert(0, os.environ["FITQ_DIR"])
os.environ.setdefault("SNAPREF_MOSS_NO_DOWNLOAD", "1")

import numpy as np
from PIL import Image
import torch
import comfy.options
comfy.options.enable_args_parsing()
import comfy.model_management as mm
import comfy.sample
import comfy.sd
import comfy.utils
from comfy_extras.nodes_slg import SkipLayerGuidanceDiTSimple

def _load_pkg(name, pkg_dir):
    sp = importlib.util.spec_from_file_location(
        name, os.path.join(pkg_dir, "__init__.py"), submodule_search_locations=[pkg_dir]
    )
    mod = importlib.util.module_from_spec(sp)
    sys.modules[name] = mod
    sp.loader.exec_module(mod)
    return mod

_load_pkg("comfyui_fitq_ext", os.environ["FITQ_DIR"])
if os.path.isdir(os.environ["OPT_DIR"]):
    _load_pkg("rtx3050_comfy_opt", os.environ["OPT_DIR"])

def read_vm_hwm_gib():
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    return 0.0

cfg = json.loads(os.environ["BENCH_SPEC"])
t_all0 = time.perf_counter()

t_clip0 = time.perf_counter()
clip = comfy.sd.load_clip(ckpt_paths=[cfg["clip_path"]], clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
with torch.inference_mode():
    positive = clip.encode_from_tokens_scheduled(clip.tokenize(cfg["pos_prompt"]))
    negative = clip.encode_from_tokens_scheduled(clip.tokenize(cfg["neg_prompt"]))
torch.cuda.synchronize()
clip_s = time.perf_counter() - t_clip0
del clip
mm.unload_all_models()
mm.soft_empty_cache()

t_ml0 = time.perf_counter()
model = comfy.sd.load_diffusion_model(cfg["model_path"])
model_load_s = time.perf_counter() - t_ml0

sd_vae = comfy.utils.load_torch_file(cfg["vae_path"])
vae = comfy.sd.VAE(sd=sd_vae)
ref_pil = Image.open(cfg["ref_png"]).convert("RGB")
ref_t = torch.from_numpy(np.asarray(ref_pil, dtype=np.float32) / 255.0).unsqueeze(0)

srm_mod = _load_pkg("snapref_moss_custom", os.path.join(os.environ["COMFY_DIR"], "custom_nodes", "ComfyUI-SnapRef-Moss"))
node = srm_mod.NODE_CLASS_MAPPINGS["SnapRefMossAdvanced"]()
(model,) = node.apply(
    model=model, vae=vae, adapter=cfg["adapter"],
    image_1=ref_t, strength=1.0, fidelity=1.0, background="auto",
)
# Official SnapRef Moss SkipLayerGuidanceDiTSimple on single layer 22
(model,) = SkipLayerGuidanceDiTSimple.execute(
    model=model, start_percent=0.0, end_percent=1.0, double_layers="", single_layers="22"
)
del vae
mm.unload_all_models()
mm.soft_empty_cache()

w, h = cfg["w"], cfg["h"]
latent_img = torch.zeros([1, 128, h // 16, w // 16], device=mm.intermediate_device())
latent_img = comfy.sample.fix_empty_latent_channels(model, latent_img)
noise = comfy.sample.prepare_noise(latent_img, cfg["seed"], None)

marks = []
def cb(step, x0, x, total_steps):
    torch.cuda.synchronize()
    marks.append(time.perf_counter())

torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()
ts0 = time.perf_counter()
samples = comfy.sample.sample(
    model, noise, cfg["steps"], cfg["cfg"],
    cfg["sampler"], cfg["scheduler"],
    positive, negative, latent_img,
    denoise=1.0, disable_noise=False, start_step=None, last_step=None,
    force_full_denoise=False, noise_mask=None, callback=cb,
    disable_pbar=True, seed=cfg["seed"],
)
torch.cuda.synchronize()
ksampler_s = time.perf_counter() - ts0
peak_vram_alloc_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
peak_vram_resv_mib = torch.cuda.max_memory_reserved() / (1024 * 1024)

per_step = []
prev = ts0
for m in marks:
    per_step.append(m - prev)
    prev = m

del model
mm.unload_all_models()
mm.soft_empty_cache()

t_vae0 = time.perf_counter()
vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(cfg["vae_path"]))
with torch.inference_mode():
    decoded = vae.decode(samples)
torch.cuda.synchronize()
vae_s = time.perf_counter() - t_vae0

img_t = decoded[0]
if img_t.ndim == 4:
    img_t = img_t[0]
arr = (img_t.clamp(0.0, 1.0).float().cpu().numpy() * 255.0).round().astype(np.uint8)
Image.fromarray(arr).save(os.environ["OUT_PNG"])

steady_steps = per_step[1:] if len(per_step) > 2 else per_step
res = {
    "file_gib": round(os.path.getsize(cfg["model_path"]) / (1024 ** 3), 3),
    "total_e2e_s": round(time.perf_counter() - t_all0, 2),
    "clip_s": round(clip_s, 2),
    "model_load_s": round(model_load_s, 2),
    "ksampler_s": round(ksampler_s, 2),
    "step0_s": round(per_step[0], 3) if per_step else 0.0,
    "steady_s_it": round(statistics.median(steady_steps), 3) if steady_steps else 0.0,
    "vae_s": round(vae_s, 2),
    "peak_ram_gib": round(read_vm_hwm_gib(), 2),
    "peak_vram_alloc_mib": round(peak_vram_alloc_mib, 0),
    "peak_vram_resv_mib": round(peak_vram_resv_mib, 0),
    "png": os.environ["OUT_PNG"],
}
print("SNAPREF_MOSS_JSON:" + json.dumps(res), flush=True)
"""


def main():
    out_dir = os.path.join(FITQ_DIR, "results", "08_moss_snapref")
    os.makedirs(out_dir, exist_ok=True)
    ref_src = os.path.join(FITQ_DIR, "results", "06_moss_int8convrot_ldlq", "moss_bf16.png")
    ref_dst = os.path.join(out_dir, "00_reference_character.png")
    shutil.copy2(ref_src, ref_dst)

    base = {
        "clip_path": os.path.join(COMFY_DIR, "models/text_encoders/qwen3.5_9b_w4a8_gptq.safetensors"),
        "vae_path": os.path.join(COMFY_DIR, "models/vae/flux2-vae.safetensors"),
        "adapter": "snapref_moss_v1_pre1.safetensors",
        "ref_png": ref_dst,
        "w": 1024,
        "h": 1024,
        "steps": 20,
        "cfg": 4.0,
        "sampler": "euler",
        "scheduler": "simple",
        "pos_prompt": POS_PROMPT,
        "neg_prompt": NEG_PROMPT,
        "seed": 20261212,
    }

    models = [
        ("bf16", os.path.join(COMFY_DIR, "models/diffusion_models/moss_image_sft_bf16.safetensors")),
        ("int8_rtn", os.path.join(COMFY_DIR, "models/diffusion_models/moss_image_sft_int8_convrot.safetensors")),
        ("int8_ldlq", os.path.join(FITQ_DIR, "models_out/moss_image_sft-int8convrot-ldlq.safetensors")),
        ("fitq_balanced_ldlq", os.path.join(FITQ_DIR, "models_out/moss_image_sft-fitq-balanced-ldlq.safetensors")),
    ]

    results = {"settings": {k: base[k] for k in ("w", "h", "steps", "cfg", "sampler", "scheduler", "seed", "adapter")}, "runs": {}, "diffs_vs_bf16": {}}
    for label, mpath in models:
        spec = dict(base, model_path=mpath)
        png = os.path.join(out_dir, f"moss_snapref_{label}.png")
        env = os.environ.copy()
        env["COMFY_DIR"] = COMFY_DIR
        env["FITQ_DIR"] = FITQ_DIR
        env["OPT_DIR"] = OPT_DIR
        env["BENCH_SPEC"] = json.dumps(spec)
        env["OUT_PNG"] = png
        proc = subprocess.run([sys.executable, "-c", WORKER], env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Worker failed ({label}):\n{proc.stderr[-2500:]}\n{proc.stdout[-800:]}")
        lines = [l for l in proc.stdout.splitlines() if l.startswith("SNAPREF_MOSS_JSON:")]
        if not lines:
            raise RuntimeError(f"No JSON output ({label}):\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")
        r = json.loads(lines[-1].split("SNAPREF_MOSS_JSON:", 1)[1])
        results["runs"][label] = r
        print(
            f"[moss+SnapRef:{label:18s}] size={r['file_gib']:.2f}GiB | KSampler={r['ksampler_s']:6.2f}s "
            f"(steady={r['steady_s_it']:.3f}s/it) | E2E={r['total_e2e_s']:6.2f}s | "
            f"RAM={r['peak_ram_gib']:.2f}GiB | VRAM={r['peak_vram_alloc_mib']:.0f}MiB",
            flush=True,
        )

    bf16_png = results["runs"]["bf16"]["png"]
    for label, _ in models[1:]:
        d = compare_imgs(results["runs"][label]["png"], bf16_png)
        results["diffs_vs_bf16"][label] = d
        print(f"  [DIFF {label:18s} vs bf16] PSNR={d['psnr_db']:.2f} dB | WinSSIM={d['win_ssim']:.4f} | MAE={d['mae_255']:.2f}/255", flush=True)

    out_json = os.path.join(out_dir, "moss_snapref_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
