#!/usr/bin/env python3
"""Generate sample image or audio+video MP4 and measure E2E metrics for MiniMax-H3 / H3-Image.

Runs a single checkpoint (BF16, INT8-ConvRot, or FITQ) inside real ComfyUI `torch.inference_mode()`,
saves a browser-playable `.mp4` (H.264 + 32 kHz stereo AAC audio for Video) or `.webp` (for Image),
and optionally computes PSNR & 11x11 Windowed SSIM against a BF16 reference output.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import wave

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

FITQ_DIR = Path(__file__).resolve().parents[1]
if str(FITQ_DIR) not in sys.path:
    sys.path.insert(0, str(FITQ_DIR))

DEFAULT_VIDEO_PROMPT = (
    "Cinematic shot of a golden retriever puppy running happily across a sunlit green meadow "
    "with wildflowers swaying in a gentle breeze, warm afternoon sunlight, crisp natural details, "
    "cheerful barking and soft wind rustling through the grass."
)
DEFAULT_IMAGE_PROMPT = (
    "Detailed editorial portrait of a silver-haired woman in a dark navy wool coat standing inside "
    "a sunlit glass conservatory filled with botanical plants, soft rim lighting, crisp textures, "
    "shallow depth of field, natural color grading."
)
DEFAULT_NEG = "worst quality, low quality, blurry, distorted, watermark, text"


def _resolve_comfy_dir(explicit: Path | None) -> Path:
    candidates = []
    if explicit is not None:
        candidates.append(explicit)
    if os.environ.get("COMFY_DIR"):
        candidates.append(Path(os.environ["COMFY_DIR"]))
    if FITQ_DIR.parent.name == "custom_nodes":
        candidates.append(FITQ_DIR.parent.parent)
    candidates.append(FITQ_DIR.parent / "ComfyUI")
    for c in candidates:
        if (c / "comfy").is_dir():
            return c
    raise FileNotFoundError(f"ComfyUI directory not found (checked {candidates})")


def _frame_metrics(a_u8: np.ndarray, b_u8: np.ndarray) -> tuple[float, float, float]:
    """Return (psnr_db, win_ssim, mae_255) for two [H, W, 3] uint8 RGB frames."""
    a = a_u8.astype(np.float64)
    b = b_u8.astype(np.float64)
    mse = float(np.mean((a - b) ** 2))
    mae = float(np.mean(np.abs(a - b)))
    psnr = 999.0 if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    ta = torch.from_numpy(a.transpose(2, 0, 1)).unsqueeze(0).float()
    tb = torch.from_numpy(b.transpose(2, 0, 1)).unsqueeze(0).float()
    mu1 = F.avg_pool2d(ta, 11, stride=1, padding=5)
    mu2 = F.avg_pool2d(tb, 11, stride=1, padding=5)
    s1 = F.avg_pool2d(ta * ta, 11, stride=1, padding=5) - mu1 * mu1
    s2 = F.avg_pool2d(tb * tb, 11, stride=1, padding=5) - mu2 * mu2
    s12 = F.avg_pool2d(ta * tb, 11, stride=1, padding=5) - mu1 * mu2
    ssim = float((((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1**2 + mu2**2 + c1) * (s1 + s2 + c2))).mean().item())
    return psnr, ssim, mae


def _write_wav(path: Path, audio_t: torch.Tensor, sample_rate: int = 32000) -> None:
    """Write [1, C, S] or [C, S] float audio tensor in [-1, 1] to 16-bit PCM WAV."""
    wav = audio_t.detach().float().cpu()
    if wav.ndim == 3:
        wav = wav[0]
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    if wav.ndim != 2 or wav.shape[0] not in (1, 2):
        raise ValueError(f"Expected audio shape [C, S] with C in (1, 2), got {tuple(wav.shape)}")
    # [C, S] -> [S, C]
    pcm = (wav.clamp(-1.0, 1.0).numpy().T * 32767.0).round().astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(pcm.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _find_libx264_ffmpeg() -> str:
    candidates: list[str] = []
    sys_ff = shutil.which("ffmpeg")
    if sys_ff:
        candidates.append(sys_ff)
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        if ff and ff not in candidates:
            candidates.append(ff)
    except Exception:
        pass
    for exe in candidates:
        try:
            out = subprocess.check_output([exe, "-hide_banner", "-encoders"], text=True, stderr=subprocess.DEVNULL)
            if "libx264" in out:
                return exe
        except Exception:
            continue
    if candidates:
        return candidates[0]
    raise RuntimeError("Neither system ffmpeg nor imageio-ffmpeg is available for MP4 export")


def _encode_mp4_pyav(frames_u8: np.ndarray, out_mp4: Path, *, fps: int = 24, audio_wav: Path | None = None) -> None:
    """Fallback H.264 (+ optional AAC) MP4 muxer via PyAV (ships with ComfyUI)."""
    import av

    t, h, w, _ = frames_u8.shape
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ain = av.open(str(audio_wav), mode="r") if (audio_wav is not None and audio_wav.is_file()) else None
    try:
        with av.open(str(out_mp4), mode="w") as container:
            vstream = container.add_stream("libx264", rate=fps)
            vstream.width = w
            vstream.height = h
            vstream.pix_fmt = "yuv420p"
            vstream.options = {"crf": "18", "preset": "medium"}

            astream = None
            in_a = None
            resampler = None
            if ain is not None and len(ain.streams.audio) > 0:
                in_a = ain.streams.audio[0]
                layout_name = "mono" if in_a.channels == 1 else "stereo"
                astream = container.add_stream("aac", rate=in_a.rate, layout=layout_name)
                astream.bit_rate = 192000
                resampler = av.AudioResampler(format="fltp", layout=layout_name, rate=in_a.rate)

            for i in range(t):
                vf = av.VideoFrame.from_ndarray(frames_u8[i], format="rgb24")
                for pkt in vstream.encode(vf):
                    container.mux(pkt)
            for pkt in vstream.encode():
                container.mux(pkt)

            if astream is not None and in_a is not None and resampler is not None:
                for frame in ain.decode(in_a):
                    for rf in resampler.resample(frame):
                        rf.pts = None
                        for pkt in astream.encode(rf):
                            container.mux(pkt)
                for pkt in astream.encode():
                    container.mux(pkt)
    finally:
        if ain is not None:
            ain.close()


def _encode_mp4(frames_u8: np.ndarray, out_mp4: Path, *, fps: int = 24, audio_wav: Path | None = None) -> None:
    """Encode [T, H, W, 3] uint8 frames (+ optional WAV audio) to H.264 MP4."""
    try:
        ffmpeg = _find_libx264_ffmpeg()
    except RuntimeError:
        _encode_mp4_pyav(frames_u8, out_mp4, fps=fps, audio_wav=audio_wav)
        return

    t, h, w, c = frames_u8.shape
    assert c == 3, f"Expected RGB frames, got {frames_u8.shape}"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "pipe:0",
    ]
    if audio_wav is not None and audio_wav.is_file():
        cmd.extend(["-i", str(audio_wav), "-c:a", "aac", "-b:a", "192k", "-shortest"])
    cmd.extend([
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
        "-movflags", "+faststart",
        str(out_mp4),
    ])
    proc = subprocess.run(cmd, input=frames_u8.tobytes(), capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {proc.stderr.decode(errors='replace')}")


def _load_comfy_and_fitq(comfy_dir: Path) -> None:
    # Keep default PyTorch SDPA (avoid --use-ck-attention so BF16 ref eval stays pure BF16).
    sys.argv = ["main.py"]
    if str(comfy_dir) not in sys.path:
        sys.path.insert(0, str(comfy_dir))
    import comfy.options
    comfy.options.enable_args_parsing()
    # Register FITQLayout + QUANT_ALGOS["fitq"]
    sp = importlib.util.spec_from_file_location(
        "comfyui_fitq_ext", str(FITQ_DIR / "__init__.py"), submodule_search_locations=[str(FITQ_DIR)]
    )
    mod = importlib.util.module_from_spec(sp)
    sys.modules["comfyui_fitq_ext"] = mod
    sp.loader.exec_module(mod)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate E2E sample image/video & benchmark MiniMax-H3 / H3-Image.")
    ap.add_argument("--kind", choices=["video", "image"], required=True)
    ap.add_argument("--comfy-dir", type=Path, default=None)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--clip", type=Path, required=True)
    ap.add_argument("--vae", type=Path, required=True, help="Video VAE (for video) or Image VAE (for image)")
    ap.add_argument("--audio-vae", type=Path, default=None, help="Optional MiniMax-H3 audio VAE (for video+audio MP4)")
    ap.add_argument("--out", type=Path, required=True, help="Output .mp4 (video) or .webp (image)")
    ap.add_argument("--preview-out", type=Path, default=None, help="Optional keyframe .webp output (for video)")
    ap.add_argument("--ref-frames", type=Path, default=None,
                    help="Optional .npz of BF16 reference frames (writes if --save-ref-frames, compares otherwise)")
    ap.add_argument("--save-ref-frames", action="store_true", help="Save decoded frames to --ref-frames as BF16 baseline")
    ap.add_argument("--cond-cache", type=Path, default=None, help="Optional .pt cache for encoded prompt conditioning")
    ap.add_argument("--stats-json", type=Path, required=True, help="Output JSON for E2E timing, VRAM, PSNR/WinSSIM")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--frames", type=int, default=73, help="Video frames (17k+5 grid at 24fps; 73 ~= 3s)")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--sampler", default=None, help="Sampler name (default: euler for image, res_multistep for video)")
    ap.add_argument("--cfg", type=float, default=0.0, help="CFG scale (0 = arch default: 1.0 image, 1.0 video BasicGuider)")
    ap.add_argument("--seed", type=int, default=20261212)
    args = ap.parse_args()

    comfy_dir = _resolve_comfy_dir(args.comfy_dir)
    _load_comfy_and_fitq(comfy_dir)

    import comfy.model_management as mm
    import comfy.sample
    import comfy.sd
    import comfy.utils

    prompt = args.prompt or (DEFAULT_VIDEO_PROMPT if args.kind == "video" else DEFAULT_IMAGE_PROMPT)
    width = args.width or (768 if args.kind == "video" else 2048)
    height = args.height or (512 if args.kind == "video" else 2048)
    steps = args.steps or (20 if args.kind == "video" else 6)
    sampler = args.sampler or ("res_multistep" if args.kind == "video" else "euler")
    cfg = args.cfg if args.cfg > 0 else 1.0

    # 1. Encode or load cached conditioning safely (weights_only=True + schema & prompt verification)
    cond_loaded = False
    if args.cond_cache is not None and args.cond_cache.is_file():
        try:
            cond_obj = torch.load(args.cond_cache, map_location="cpu", weights_only=True)
        except Exception as exc:
            print(f"WARNING: Ignoring conditioning cache {args.cond_cache} ({exc}); regenerating.", file=sys.stderr)
            cond_obj = None
        if (
            isinstance(cond_obj, dict)
            and cond_obj.get("prompt") == prompt
            and isinstance(cond_obj.get("positive"), list)
            and isinstance(cond_obj.get("negative"), list)
        ):
            positive, negative = cond_obj["positive"], cond_obj["negative"]
            cond_loaded = True
    if not cond_loaded:
        clip = comfy.sd.load_clip(ckpt_paths=[str(args.clip)], clip_type=comfy.sd.CLIPType.MINIMAX)
        with torch.inference_mode():
            positive = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
            negative = clip.encode_from_tokens_scheduled(clip.tokenize(DEFAULT_NEG))
        del clip
        mm.unload_all_models()
        mm.soft_empty_cache()
        if args.cond_cache is not None:
            args.cond_cache.parent.mkdir(parents=True, exist_ok=True)
            tmp_c = args.cond_cache.parent / f".{args.cond_cache.name}.tmp"
            torch.save({"prompt": prompt, "positive": positive, "negative": negative}, tmp_c)
            os.replace(tmp_c, args.cond_cache)

    # 2. Load diffusion model OUTSIDE torch.inference_mode() so weight scales stay normal tensors,
    #    then run KSampler inside torch.inference_mode() (matching real ComfyUI).
    t_ml0 = time.perf_counter()
    model = comfy.sd.load_diffusion_model(str(args.model))
    model_load_s = time.perf_counter() - t_ml0

    if args.kind == "image":
        latent_img = torch.zeros([1, 24, 1, height // 16, width // 16], device=mm.intermediate_device())
        latent_img = comfy.sample.fix_empty_latent_channels(model, latent_img)
    else:
        from comfy_extras.nodes_minimax_h3 import EmptyMiniMaxH3LatentAV
        latent_img = EmptyMiniMaxH3LatentAV.execute(width, height, args.frames).result[0]["samples"]

    noise = comfy.sample.prepare_noise(latent_img, args.seed, None)
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    ts0 = time.perf_counter()
    with torch.inference_mode():
        samples = comfy.sample.sample(
            model, noise, steps, cfg, sampler, "simple",
            positive, negative, latent_img,
            denoise=1.0, disable_noise=False, disable_pbar=True, seed=args.seed,
        )
    if use_cuda:
        torch.cuda.synchronize()
    ksampler_s = time.perf_counter() - ts0
    peak_vram_gib = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda else 0.0

    del model
    mm.unload_all_models()
    mm.soft_empty_cache()

    def _load_vae(path: Path):
        sd, meta = comfy.utils.load_torch_file(str(path), return_metadata=True)
        return comfy.sd.VAE(sd=sd, metadata=meta)

    # 3. Decode VAE (video+audio or image)
    t_vae0 = time.perf_counter()
    if args.kind == "video":
        if getattr(samples, "is_nested", False):
            video_lat, audio_lat = samples.unbind()
        else:
            video_lat, audio_lat = samples, None

        vae_vid = _load_vae(args.vae)
        with torch.inference_mode():
            vid_dec = vae_vid.decode(video_lat)
        del vae_vid
        mm.unload_all_models()
        mm.soft_empty_cache()

        # vid_dec is [1, T, H, W, 3] or [T, H, W, 3]
        if vid_dec.ndim == 5:
            vid_dec = vid_dec[0]
        frames_u8 = (vid_dec.clamp(0.0, 1.0).float().cpu().numpy() * 255.0).round().astype(np.uint8)

        with tempfile.TemporaryDirectory() as td:
            wav_path = None
            if audio_lat is not None and args.audio_vae is not None and args.audio_vae.is_file():
                vae_aud = _load_vae(args.audio_vae)
                with torch.inference_mode():
                    # comfy.sd.VAE.decode returns [B, L, C]; move channels back to [B, C, L] (matches nodes_audio.py:107)
                    aud_dec = vae_aud.decode(audio_lat).movedim(-1, 1)
                sr = int(getattr(vae_aud, "audio_sample_rate", 32000))
                del vae_aud
                mm.unload_all_models()
                mm.soft_empty_cache()
                wav_path = Path(td) / "audio.wav"
                _write_wav(wav_path, aud_dec, sample_rate=sr)
            _encode_mp4(frames_u8, args.out, fps=24, audio_wav=wav_path)

        if args.preview_out is not None:
            args.preview_out.parent.mkdir(parents=True, exist_ok=True)
            mid = frames_u8[len(frames_u8) // 2]
            Image.fromarray(mid).save(args.preview_out, quality=90)
    else:
        vae_img = _load_vae(args.vae)
        with torch.inference_mode():
            img_dec = vae_img.decode(samples)
        del vae_img
        mm.unload_all_models()
        mm.soft_empty_cache()
        t_img = img_dec[0]
        while t_img.ndim > 3:
            t_img = t_img[0]
        frame = (t_img.clamp(0.0, 1.0).float().cpu().numpy() * 255.0).round().astype(np.uint8)
        frames_u8 = frame[None, ...]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frame).save(args.out, quality=92)
    vae_s = time.perf_counter() - t_vae0

    # 4. Reference frame save or metric comparison (sample up to 8 evenly spaced frames for fast SSIM)
    psnr_db = None
    win_ssim = None
    mae_255 = None
    idx_sub = np.linspace(0, len(frames_u8) - 1, min(8, len(frames_u8))).round().astype(int)
    sub_frames = frames_u8[idx_sub]

    if args.ref_frames is not None:
        if args.save_ref_frames:
            args.ref_frames.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.ref_frames, frames=sub_frames)
        elif args.ref_frames.is_file():
            ref_sub = np.load(args.ref_frames)["frames"]
            n_cmp = min(len(sub_frames), len(ref_sub))
            psnrs, ssims, maes = [], [], []
            for i in range(n_cmp):
                p, s, m = _frame_metrics(sub_frames[i], ref_sub[i])
                psnrs.append(p)
                ssims.append(s)
                maes.append(m)
            psnr_db = round(float(np.mean(psnrs)), 2)
            win_ssim = round(float(np.mean(ssims)), 4)
            mae_255 = round(float(np.mean(maes)), 2)

    stats = {
        "kind": args.kind,
        "model": args.model.name,
        "file_gib": round(args.model.stat().st_size / (1024 ** 3), 3),
        "width": int(frames_u8.shape[2]),
        "height": int(frames_u8.shape[1]),
        "num_frames": int(frames_u8.shape[0]),
        "steps": steps,
        "sampler": sampler,
        "cfg": cfg,
        "seed": args.seed,
        "model_load_s": round(model_load_s, 2),
        "ksampler_s": round(ksampler_s, 2),
        "s_per_it": round(ksampler_s / max(1, steps), 3),
        "vae_s": round(vae_s, 2),
        "peak_vram_gib": round(peak_vram_gib, 2),
        "psnr_db": psnr_db,
        "win_ssim": win_ssim,
        "mae_255": mae_255,
        "sample_file": args.out.name,
        "preview_file": args.preview_out.name if args.preview_out is not None else None,
    }
    args.stats_json.parent.mkdir(parents=True, exist_ok=True)
    args.stats_json.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print("EVAL_JSON:" + json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
