#!/usr/bin/env python3
"""End-to-end ComfyUI benchmark for FITQ vs BF16 / INT8-ConvRot (+ SnapRef Anima & SnapRef Moss).

Runs isolated subprocesses with both comfyui-fitq and rtx3050-comfy-opt loaded
(zero edits to ComfyUI core), measuring:
  - File size (GiB)
  - Model load time, KSampler time, steady-state median s/it, VAE decode time, E2E time
  - Peak RAM (VmHWM GiB) & Peak VRAM (allocated MiB)
  - Image quality metrics: PSNR (dB), 11x11 Windowed SSIM, Global SSIM, MAE (/255)
  - SnapRef Anima (`snapref_v2a.safetensors`) & SnapRef Moss (`snapref_moss_v1_pre1.safetensors`)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

FITQ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT_DIR = os.path.dirname(FITQ_DIR)
COMFY_DIR = os.path.join(ROOT_DIR, "ComfyUI")
OPT_DIR = os.path.join(ROOT_DIR, "rtx3050-comfy-opt")

POS_PROMPT = (
    "masterpiece, best quality, 1girl, silver hair, purple eyes, detailed anime illustration, "
    "wearing an elegant dark blue evening dress, standing in a moonlit cathedral hall with "
    "stained glass windows, soft cinematic rim lighting, volumetric dust motes, intricate details"
)
NEG_PROMPT = "worst quality, low quality, blurry, bad anatomy, watermark, text, signature"
SNAPREF_PROMPT = (
    "masterpiece, best quality, 1girl, detailed anime illustration, smiling at a sunny outdoor cafe, "
    "holding a cup of tea, soft afternoon sunlight, warm bokeh background"
)

WORKER_CODE = r"""
import importlib.util, json, os, statistics, sys, time

argv = ["main.py", "--use-ck-attention"]
if os.environ.get("USE_RTX3050_OPT", "1") == "1":
    argv.extend(["--feature-flag", "rtx3050_opt"])
sys.argv = argv
sys.path.insert(0, os.environ["COMFY_DIR"])
sys.path.insert(0, os.environ["FITQ_DIR"])

import numpy as np
from PIL import Image
import torch
import comfy.options
comfy.options.enable_args_parsing()
import comfy.model_management as mm
import comfy.sample
import comfy.sd
import comfy.utils

def _load_pkg(name, pkg_dir):
    sp = importlib.util.spec_from_file_location(
        name, os.path.join(pkg_dir, "__init__.py"), submodule_search_locations=[pkg_dir]
    )
    mod = importlib.util.module_from_spec(sp)
    sys.modules[name] = mod
    sp.loader.exec_module(mod)
    return mod

# Load comfyui-fitq (registers FITQLayout + QUANT_ALGOS["fitq"])
_load_pkg("comfyui_fitq_ext", os.environ["FITQ_DIR"])

# Load rtx3050-comfy-opt if requested
if os.environ.get("USE_RTX3050_OPT", "1") == "1" and os.path.isdir(os.environ["OPT_DIR"]):
    _load_pkg("rtx3050_comfy_opt", os.environ["OPT_DIR"])

def read_vm_hwm_gib():
    hwm_kb = 0
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    hwm_kb = int(line.split()[1])
                    break
    except OSError:
        pass
    return hwm_kb / (1024.0 * 1024.0)

cfg = json.loads(os.environ["BENCH_SPEC"])
kind = cfg["kind"]
t_all0 = time.perf_counter()

t_clip0 = time.perf_counter()
clip_type = getattr(comfy.sd.CLIPType, cfg["clip_type"])
clip = comfy.sd.load_clip(ckpt_paths=[cfg["clip_path"]], clip_type=clip_type)
with torch.inference_mode():
    positive = clip.encode_from_tokens_scheduled(clip.tokenize(cfg["pos_prompt"]))
    negative = clip.encode_from_tokens_scheduled(clip.tokenize(cfg["neg_prompt"]))
torch.cuda.synchronize()
clip_s = time.perf_counter() - t_clip0

# Keep clip only if SnapRef Anima needs it
need_clip_for_snapref = bool(cfg.get("snapref_mode") == "anima")
if not need_clip_for_snapref:
    del clip
    mm.unload_all_models()
    mm.soft_empty_cache()

t_ml0 = time.perf_counter()
model = comfy.sd.load_diffusion_model(cfg["model_path"])
model_load_s = time.perf_counter() - t_ml0

vae = None
snapref_mode = cfg.get("snapref_mode")
if snapref_mode:
    sd_vae = comfy.utils.load_torch_file(cfg["vae_path"])
    vae = comfy.sd.VAE(sd=sd_vae)
    ref_pil = Image.open(cfg["ref_png"]).convert("RGB")
    ref_t = torch.from_numpy(np.asarray(ref_pil, dtype=np.float32) / 255.0).unsqueeze(0)
    if snapref_mode == "anima":
        sr_mod = _load_pkg("snapref_custom", os.path.join(os.environ["COMFY_DIR"], "custom_nodes", "snapref"))
        node = sr_mod.NODE_CLASS_MAPPINGS["SnapRef"]()
        (model,) = node.apply(
            model=model, clip=clip, vae=vae, adapter=cfg["snapref_adapter"],
            image=ref_t, mode="character", strength=1.0, fidelity=1.0,
            ref_in_uncond=False, ref_megapixels=1.0,
        )
        del clip, vae
        vae = None
        mm.unload_all_models()
        mm.soft_empty_cache()
    elif snapref_mode == "moss":
        srm_mod = _load_pkg("snapref_moss_custom", os.path.join(os.environ["COMFY_DIR"], "custom_nodes", "ComfyUI-SnapRef-Moss"))
        node = srm_mod.NODE_CLASS_MAPPINGS["SnapRefMossAdvanced"]()
        (model,) = node.apply(
            model=model, vae=vae, adapter=cfg["snapref_adapter"],
            image_1=ref_t, strength=1.0, fidelity=1.0, background="auto",
        )
        del vae
        vae = None
        mm.unload_all_models()
        mm.soft_empty_cache()

w, h = cfg["w"], cfg["h"]
if kind == "moss":
    latent_img = torch.zeros([1, 128, h // 16, w // 16], device=mm.intermediate_device())
else:
    latent_img = torch.zeros([1, 4, h // 8, w // 8], device=mm.intermediate_device())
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
if vae is None:
    sd_vae = comfy.utils.load_torch_file(cfg["vae_path"])
    vae = comfy.sd.VAE(sd=sd_vae)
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
print("FITQ_E2E_JSON:" + json.dumps(res), flush=True)
"""


def compare_imgs(path_a: str, path_b: str) -> dict:
    a = np.asarray(Image.open(path_a).convert("RGB"), dtype=np.float64)
    b = np.asarray(Image.open(path_b).convert("RGB"), dtype=np.float64)
    diff = np.abs(a - b)
    mse = float(np.mean((a - b) ** 2))
    mae = float(np.mean(diff))
    psnr = float("inf") if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ta = torch.from_numpy(a.transpose(2, 0, 1)).unsqueeze(0).float()
    tb = torch.from_numpy(b.transpose(2, 0, 1)).unsqueeze(0).float()
    mu1 = F.avg_pool2d(ta, 11, stride=1, padding=5)
    mu2 = F.avg_pool2d(tb, 11, stride=1, padding=5)
    s1_sq = F.avg_pool2d(ta * ta, 11, stride=1, padding=5) - mu1 * mu1
    s2_sq = F.avg_pool2d(tb * tb, 11, stride=1, padding=5) - mu2 * mu2
    s12 = F.avg_pool2d(ta * tb, 11, stride=1, padding=5) - mu1 * mu2
    w_ssim = float((((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1**2 + mu2**2 + c1) * (s1_sq + s2_sq + c2))).mean().item())
    return {
        "psnr_db": round(psnr, 2) if math.isfinite(psnr) else 999.0,
        "win_ssim": round(w_ssim, 4),
        "mae_255": round(mae, 2),
    }


def run_one(spec: dict, out_png: str, use_opt: bool = True) -> dict:
    env = os.environ.copy()
    env["COMFY_DIR"] = COMFY_DIR
    env["FITQ_DIR"] = FITQ_DIR
    env["OPT_DIR"] = OPT_DIR
    env["USE_RTX3050_OPT"] = "1" if use_opt else "0"
    env["BENCH_SPEC"] = json.dumps(spec)
    env["OUT_PNG"] = out_png
    proc = subprocess.run([sys.executable, "-c", WORKER_CODE], env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Worker failed ({out_png}):\n{proc.stderr[-2500:]}\n{proc.stdout[-800:]}")
    lines = [l for l in proc.stdout.splitlines() if l.startswith("FITQ_E2E_JSON:")]
    if not lines:
        raise RuntimeError(f"No JSON output from worker:\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")
    return json.loads(lines[-1].split("FITQ_E2E_JSON:", 1)[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["anima", "moss", "krea2"], required=True)
    ap.add_argument("--fitq-model", required=True)
    ap.add_argument("--fitq-label", default="fitq")
    ap.add_argument("--ref-model", required=True, help="Baseline model path (BF16 or INT8-ConvRot)")
    ap.add_argument("--ref-label", default="baseline")
    ap.add_argument("--extra-model", default="", help="Optional second baseline (e.g., INT8-ConvRot)")
    ap.add_argument("--extra-label", default="int8")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--snapref", action="store_true", help="Also test SnapRef Anima / SnapRef Moss")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    models_te = os.path.join(COMFY_DIR, "models/text_encoders")
    models_vae = os.path.join(COMFY_DIR, "models/vae")

    if args.arch == "anima":
        base = {
            "kind": "anima",
            "clip_path": os.path.join(models_te, "qwen_3_06b_base.safetensors"),
            "clip_type": "STABLE_DIFFUSION",
            "vae_path": os.path.join(models_vae, "qwen_image_vae.safetensors"),
            "w": 896, "h": 1152, "steps": args.steps or 20, "cfg": 4.0,
            "sampler": "er_sde", "scheduler": "simple",
            "pos_prompt": POS_PROMPT, "neg_prompt": NEG_PROMPT, "seed": args.seed,
        }
    elif args.arch == "moss":
        base = {
            "kind": "moss",
            "clip_path": os.path.join(models_te, "qwen3.5_9b_w4a8_gptq.safetensors"),
            "clip_type": "MOSS_IMAGE",
            "vae_path": os.path.join(models_vae, "flux2-vae.safetensors"),
            "w": 1024, "h": 1024, "steps": args.steps or 16, "cfg": 2.5,
            "sampler": "er_sde", "scheduler": "simple",
            "pos_prompt": POS_PROMPT, "neg_prompt": NEG_PROMPT, "seed": args.seed,
        }
    else:
        base = {
            "kind": "krea2",
            "clip_path": os.path.join(models_te, "qwen3vl_4b_int8_convrot.safetensors"),
            "clip_type": "KREA2",
            "vae_path": os.path.join(models_vae, "qwen_image_vae.safetensors"),
            "w": 1024, "h": 1024, "steps": args.steps or 8, "cfg": 1.0,
            "sampler": "euler", "scheduler": "simple",
            "pos_prompt": POS_PROMPT, "neg_prompt": NEG_PROMPT, "seed": args.seed,
        }

    runs = [(args.ref_label, args.ref_model), (args.fitq_label, args.fitq_model)]
    if args.extra_model:
        runs.insert(1, (args.extra_label, args.extra_model))

    results = {"arch": args.arch, "runs": {}, "diffs": {}}
    for label, mpath in runs:
        spec = dict(base, model_path=mpath)
        png = os.path.join(args.out_dir, f"{args.arch}_{label}.png")
        r = run_one(spec, png)
        results["runs"][label] = r
        print(
            f"[{args.arch}:{label:10s}] size={r['file_gib']:.2f}GiB | KSampler={r['ksampler_s']:5.2f}s "
            f"(steady={r['steady_s_it']:.3f}s/it) | E2E={r['total_e2e_s']:5.2f}s | "
            f"RAM={r['peak_ram_gib']:.2f}GiB | VRAM={r['peak_vram_alloc_mib']:.0f}MiB",
            flush=True,
        )

    for label, _ in runs:
        if label != args.ref_label:
            d = compare_imgs(results["runs"][label]["png"], results["runs"][args.ref_label]["png"])
            results["diffs"][f"{label}_vs_{args.ref_label}"] = d
            print(f"  [DIFF {label} vs {args.ref_label}] PSNR={d['psnr_db']:.2f} dB | WinSSIM={d['win_ssim']:.4f} | MAE={d['mae_255']:.2f}/255", flush=True)

    if args.snapref and args.arch in ("anima", "moss"):
        ref_png = results["runs"][args.ref_label]["png"]
        adapter = "snapref_v2a.safetensors" if args.arch == "anima" else "snapref_moss_v1_pre1.safetensors"
        sr_steps = 16 if args.arch == "anima" else 14
        sr_runs = [(args.extra_label if args.extra_model else args.ref_label, args.extra_model or args.ref_model), (args.fitq_label, args.fitq_model)]
        results["snapref"] = {}
        for label, mpath in sr_runs:
            spec = dict(
                base,
                model_path=mpath,
                steps=sr_steps,
                w=768 if args.arch == "moss" else 896,
                h=768 if args.arch == "moss" else 1152,
                pos_prompt=SNAPREF_PROMPT,
                snapref_mode=args.arch,
                snapref_adapter=adapter,
                ref_png=ref_png,
            )
            png = os.path.join(args.out_dir, f"{args.arch}_snapref_{label}.png")
            r = run_one(spec, png)
            results["snapref"][label] = r
            print(
                f"[{args.arch}+SnapRef:{label:8s}] KSampler={r['ksampler_s']:5.2f}s "
                f"(steady={r['steady_s_it']:.3f}s/it) | RAM={r['peak_ram_gib']:.2f}GiB | VRAM={r['peak_vram_alloc_mib']:.0f}MiB",
                flush=True,
            )
        base_sr_label = sr_runs[0][0]
        d_sr = compare_imgs(results["snapref"][args.fitq_label]["png"], results["snapref"][base_sr_label]["png"])
        results["diffs"][f"snapref_{args.fitq_label}_vs_{base_sr_label}"] = d_sr
        print(f"  [SNAPREF DIFF {args.fitq_label} vs {base_sr_label}] PSNR={d_sr['psnr_db']:.2f} dB | WinSSIM={d_sr['win_ssim']:.4f} | MAE={d_sr['mae_255']:.2f}/255", flush=True)

    out_json = os.path.join(args.out_dir, f"{args.arch}_e2e_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
