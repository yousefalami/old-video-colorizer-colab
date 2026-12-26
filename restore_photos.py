#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
restore_photos.py  -  Restore old digital photos (low resolution, JPEG damage,
burnt/dead pixels, blur, faded or black-and-white colors).

Author : Yousef Alami
GitHub : https://github.com/yousefalami

Pipeline (each step can be switched off):
  1. Burnt-pixel removal  : finds single bright/dark pixels and repairs them.
                            Optional hand-drawn mask <name>_mask.png (white = damage).
  2. JPEG cleanup         : FBCNN (AI, does not invent faces). Fallback: OpenCV denoise.
  3. Upscale              : Real-ESRGAN x2 / x4. Fallback: Lanczos resize.
  4. Face restore (--faces)    : CodeFormer, blended softly so the identity stays.
  5. Colorize (--colorize)     : DDColor. Only the color (a,b channels) is used,
                                 the original brightness (L channel) is kept,
                                 so faces and details are not changed.
  6. Light contrast (--enhance): gentle CLAHE on brightness only.

Examples:
  python3 restore_photos.py ./old_photos
  python3 restore_photos.py ./old_photos -o ./out --scale 4 --faces --colorize
  python3 restore_photos.py photo.jpg --save-steps
  python3 restore_photos.py --check
"""

import argparse
import math
import os
import ssl
import sys
import time
import traceback
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image, ImageOps

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_MODELS_DIR = Path.home() / ".cache" / "photo_restore" / "models"

MODELS = {
    "fbcnn": (
        "fbcnn_color.pth",
        "https://github.com/jiaxi-jiang/FBCNN/releases/download/v1.0/fbcnn_color.pth",
    ),
    "esrgan_x4": (
        "RealESRGAN_x4plus.pth",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    ),
    "esrgan_x2": (
        "RealESRGAN_x2plus.pth",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
    ),
    "codeformer": (
        "codeformer.pth",
        "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
    ),
    "ddcolor": (
        "ddcolor_paper_tiny.pth",
        "https://huggingface.co/piddnad/DDColor-models/resolve/main/ddcolor_paper_tiny.pth",
    ),
    # the large DDColor models (912 MB each): better colors, slower
    "ddcolor_modelscope": (
        "ddcolor_modelscope.pth",
        "https://huggingface.co/piddnad/DDColor-models/resolve/main/ddcolor_modelscope.pth",
    ),
    "ddcolor_artistic": (
        "ddcolor_artistic.pth",
        "https://huggingface.co/piddnad/DDColor-models/resolve/main/ddcolor_artistic.pth",
    ),
    "ddcolor_paper": (
        "ddcolor_paper.pth",
        "https://huggingface.co/piddnad/DDColor-models/resolve/main/ddcolor_paper.pth",
    ),
    "yunet": (
        "face_detection_yunet_2023mar.onnx",
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    ),
}

# Standard 5-point face template for a 512x512 aligned face (same as CodeFormer/GFPGAN).
# Order: eye (left in image), eye (right in image), nose, mouth corner (left), mouth corner (right)
FACE_TEMPLATE_512 = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.1936],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)


def log(msg):
    print(msg, flush=True)


# --------------------------------------------------------------------------
# Download helpers
# --------------------------------------------------------------------------
def download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        import certifi

        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    log(f"    downloading {dest.name} ...")
    with urllib.request.urlopen(req, context=ctx, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = shown = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            step = done * 10 // total if total else 0
            if step > shown:  # one line per 10 %: readable in notebooks and log files
                shown = step
                log(f"    {step * 10}%  ({done / 1e6:.0f}/{total / 1e6:.0f} MB)")
    tmp.replace(dest)


def model_path(key, models_dir, override=None):
    if override:
        p = Path(override).expanduser()
        if not p.exists():
            raise RuntimeError(f"Model file not found: {p}")
        return p
    fname, url = MODELS[key]
    p = models_dir / fname
    if p.exists() and p.stat().st_size > 100_000:
        return p
    try:
        download(url, p)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(
            f"Could not download {fname}: {e}\n"
            f"    Download it by hand from:\n    {url}\n"
            f"    and put it in this folder: {models_dir}"
        )
    return p


def run_desc(desc, patch, torch, device, dtype, in_ch):
    """Run a spandrel model on an HxWx3 RGB float image. Models that want ONE channel (DDColor takes a
    gray image of shape 1x1xHxW) get the luminance; a 1-channel result is turned into 3 channels."""
    x = patch
    if in_ch == 1 and x.ndim == 3 and x.shape[2] == 3:
        x = (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2])[..., None]
    t = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).unsqueeze(0).to(device=device, dtype=dtype)
    with torch.inference_mode():
        out = desc(t)
    if isinstance(out, (tuple, list)):
        out = out[0]
    out = out.squeeze(0).float().clamp(0, 1).cpu().numpy().transpose(1, 2, 0)  # not clamp_(): inference tensors are read-only
    if out.shape[2] == 1:
        out = np.repeat(out, 3, axis=2)
    elif out.shape[2] != 3:
        raise RuntimeError(f"unexpected model output with {out.shape[2]} channels")
    return np.ascontiguousarray(out)


# --------------------------------------------------------------------------
# AI model backend (torch + spandrel). Everything here is optional.
# --------------------------------------------------------------------------
_EXTRA_ARCHES = None  # True/False once checked


def register_extra_arches():
    """DDColor (colorize) and CodeFormer (faces) are NOT in the base spandrel package but in
    spandrel_extra_arches, which must be installed AND registered. Without this they fail with
    UnsupportedModelError."""
    global _EXTRA_ARCHES
    if _EXTRA_ARCHES is not None:
        return _EXTRA_ARCHES
    try:
        from spandrel import MAIN_REGISTRY
        from spandrel_extra_arches import EXTRA_REGISTRY
    except ImportError:
        _EXTRA_ARCHES = False
        return False
    try:
        MAIN_REGISTRY.add(*EXTRA_REGISTRY)
    except Exception:  # noqa: BLE001  (already registered)
        pass
    _EXTRA_ARCHES = True
    return True


NEEDS_EXTRA = {"ddcolor", "ddcolor_modelscope", "ddcolor_artistic", "ddcolor_paper", "codeformer"}


class Backend:
    def __init__(self, device_name, models_dir, threads=None):
        self.ok = False
        self.reason = ""
        self.models_dir = models_dir
        self.cache = {}
        try:
            import torch
            import spandrel  # noqa: F401

            self.extra = register_extra_arches()
            self.torch = torch
            if threads:
                torch.set_num_threads(threads)
            self.device = self._pick_device(device_name)
            self.ok = True
        except Exception as e:  # noqa: BLE001
            self.reason = f"{type(e).__name__}: {e}"

    def _pick_device(self, name):
        torch = self.torch
        if name == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            mps = getattr(torch.backends, "mps", None)
            if mps is not None and mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        return torch.device(name)

    def get(self, key, override=None):
        """Load a model and return an object with: fn, scale, multiple, minimum."""
        if not self.ok:
            raise RuntimeError(f"torch/spandrel not available ({self.reason})")
        if key in self.cache:
            return self.cache[key]
        from spandrel import ModelLoader

        path = model_path(key, self.models_dir, override)
        if key in NEEDS_EXTRA and not register_extra_arches():
            raise RuntimeError(f"{key} needs the package spandrel_extra_arches:  pip install spandrel_extra_arches")
        desc = ModelLoader().load_from_file(str(path))
        desc.to(self.device)
        desc.eval()
        sr = getattr(desc, "size_requirements", None)
        multiple = int(getattr(sr, "multiple_of", 1) or 1)
        minimum = int(getattr(sr, "minimum", 0) or 0)
        scale = int(getattr(desc, "scale", 1) or 1)
        torch, device = self.torch, self.device

        in_ch = int(getattr(desc, "input_channels", 3) or 3)

        def fn(patch):  # patch: float32 HxWx3, RGB, 0..1  ->  float32 HxWx3, RGB, 0..1
            return run_desc(desc, patch, torch, device, torch.float32, in_ch)

        mf = SimpleNamespace(fn=fn, scale=scale, multiple=multiple, minimum=minimum)
        self.cache[key] = mf
        return mf


# --------------------------------------------------------------------------
# Tiled model runner (keeps RAM low on a laptop CPU)
# --------------------------------------------------------------------------
def _run_padded(mf, patch):
    h, w = patch.shape[:2]
    m = max(1, mf.multiple)
    th = int(math.ceil(max(h, mf.minimum) / m) * m)
    tw = int(math.ceil(max(w, mf.minimum) / m) * m)
    if th != h or tw != w:
        patch = np.pad(patch, ((0, th - h), (0, tw - w), (0, 0)), mode="symmetric")
    out = mf.fn(patch)
    return out[: h * mf.scale, : w * mf.scale]


def apply_model(mf, img, tile=256, overlap=16, progress_name=""):
    """img: float32 HxWx3 (0..1). Returns float32 (H*scale)x(W*scale)x3."""
    h, w = img.shape[:2]
    s = mf.scale
    if tile <= 0 or (h <= tile and w <= tile):
        return _run_padded(mf, img)
    if tile <= 2 * overlap:
        raise ValueError("tile must be bigger than 2*overlap")
    step = tile - 2 * overlap
    out = np.zeros((h * s, w * s, 3), np.float32)
    ys = list(range(0, h, step))
    xs = list(range(0, w, step))
    total = len(ys) * len(xs)
    n = 0
    for y in ys:
        for x in xs:
            y0, y1 = max(y - overlap, 0), min(y + step + overlap, h)
            x0, x1 = max(x - overlap, 0), min(x + step + overlap, w)
            res = _run_padded(mf, img[y0:y1, x0:x1])
            ih, iw = min(step, h - y), min(step, w - x)
            cy, cx = (y - y0) * s, (x - x0) * s
            out[y * s : (y + ih) * s, x * s : (x + iw) * s] = res[cy : cy + ih * s, cx : cx + iw * s]
            n += 1
            if progress_name:
                print(f"\r    {progress_name}: tile {n}/{total}", end="", flush=True)
    if progress_name:
        print()
    return out


def check_output(out, ref, tol, name):
    """Safety check: reject broken model output (NaN, wrong range, completely different image)."""
    if not np.isfinite(out).all():
        raise RuntimeError(f"{name}: output contains NaN")
    if ref.shape[:2] != out.shape[:2]:
        ref = cv2.resize(ref, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_CUBIC)
    diff = float(np.abs(out - ref).mean())
    if diff > tol:
        raise RuntimeError(f"{name}: output looks wrong (mean difference {diff:.3f} > {tol})")


def to_f32(img_u8):
    return img_u8.astype(np.float32) / 255.0


def to_u8(img_f32):
    return np.clip(img_f32 * 255.0 + 0.5, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# Stage 1: burnt pixels + manual mask
# --------------------------------------------------------------------------
def remove_spikes(img, thr=60, passes=2):
    """Repair isolated pixels that are much brighter/darker than ALL 8 neighbours.
    Works per color channel, so colored hot pixels are found too."""
    k = np.ones((3, 3), np.uint8)
    k[1, 1] = 0
    out = img.copy()
    total = 0
    for _ in range(passes):
        mask = np.zeros(out.shape[:2], np.uint8)
        for c in range(3):
            ch = out[..., c]
            nmax = cv2.dilate(ch, k).astype(np.int16)
            nmin = cv2.erode(ch, k).astype(np.int16)
            c16 = ch.astype(np.int16)
            bad = (c16 > nmax + thr) | (c16 < nmin - thr)
            mask[bad] = 255
        n = int(cv2.countNonZero(mask))
        if n == 0:
            break
        total += n
        out = cv2.inpaint(out, mask, 2, cv2.INPAINT_TELEA)
    return out, total


def apply_manual_mask(img, mask_file):
    m = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise RuntimeError(f"Cannot read mask: {mask_file}")
    if m.shape[:2] != img.shape[:2]:
        m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    m = (m > 127).astype(np.uint8) * 255
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    return cv2.inpaint(img, m, 5, cv2.INPAINT_TELEA), int(cv2.countNonZero(m))


# --------------------------------------------------------------------------
# Stage 2: JPEG cleanup
# --------------------------------------------------------------------------
def fix_jpeg(img_u8, backend, tile):
    if backend.ok:
        try:
            mf = backend.get("fbcnn")
            f = to_f32(img_u8)
            out = apply_model(mf, f, tile=max(tile, 1024), overlap=32, progress_name="JPEG cleanup")
            check_output(out, f, 0.12, "FBCNN")
            return to_u8(out), "FBCNN"
        except Exception as e:  # noqa: BLE001
            log(f"    ! FBCNN failed, using OpenCV denoise instead: {e}")
    return cv2.fastNlMeansDenoisingColored(img_u8, None, 3, 3, 5, 15), "OpenCV denoise"


# --------------------------------------------------------------------------
# Stage 3: upscale
# --------------------------------------------------------------------------
def upscale(img_u8, scale, backend, tile):
    if scale == 1:
        return img_u8, "none"
    h, w = img_u8.shape[:2]
    if backend.ok:
        try:
            mf = backend.get("esrgan_x4" if scale == 4 else "esrgan_x2")
            f = to_f32(img_u8)
            out = apply_model(mf, f, tile=tile, overlap=16, progress_name="Upscale")
            if mf.scale != scale:  # safety: model scale differs from requested
                out = cv2.resize(out, (w * scale, h * scale), interpolation=cv2.INTER_LANCZOS4)
            check_output(out, f, 0.15, "Real-ESRGAN")
            return to_u8(out), f"Real-ESRGAN x{scale}"
        except Exception as e:  # noqa: BLE001
            log(f"    ! Real-ESRGAN failed, using Lanczos resize instead: {e}")
    return cv2.resize(img_u8, (w * scale, h * scale), interpolation=cv2.INTER_LANCZOS4), "Lanczos"


# --------------------------------------------------------------------------
# Stage 4: faces (optional, soft blend to keep identity)
# --------------------------------------------------------------------------
def detect_faces_yunet(img_rgb, model_file, thr=0.5, max_side=1280):
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    s = min(1.0, max_side / max(h, w))
    small = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else bgr
    det = cv2.FaceDetectorYN.create(str(model_file), "", (small.shape[1], small.shape[0]), thr, 0.3, 5000)
    _, faces = det.detect(small)
    if faces is None:
        return []
    return [(f[4:14].reshape(5, 2).astype(np.float32) / s) for f in faces]


def _face_mask_512():
    m = np.zeros((512, 512), np.float32)
    cv2.ellipse(m, (256, 270), (185, 225), 0, 0, 360, 1.0, -1)
    return cv2.GaussianBlur(m, (0, 0), 22)


def restore_faces(img_u8, landmarks_list, face_fn, blend=0.4):
    """face_fn: float32 512x512x3 RGB (0..1) -> same. Returns (image, number_of_faces_done)."""
    out = to_f32(img_u8)
    h, w = out.shape[:2]
    mask512 = _face_mask_512()
    done = 0
    for lm in landmarks_list:
        M, _ = cv2.estimateAffinePartial2D(lm, FACE_TEMPLATE_512, method=cv2.LMEDS)
        if M is None:
            continue
        scale_to_crop = math.hypot(M[0, 0], M[1, 0])
        if scale_to_crop < 0.9:
            log("    - face is already bigger than 512 px, skipped (it is sharp enough)")
            continue
        crop = cv2.warpAffine(out, M, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        crop = np.clip(crop, 0, 1).astype(np.float32)
        try:
            restored = face_fn(crop)
            check_output(restored, crop, 0.2, "CodeFormer")
        except Exception as e:  # noqa: BLE001
            log(f"    ! face skipped: {e}")
            continue
        inv = cv2.invertAffineTransform(M)
        back = cv2.warpAffine(restored, inv, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        alpha = cv2.warpAffine(mask512, inv, (w, h), flags=cv2.INTER_LINEAR)[..., None] * float(blend)
        out = out * (1 - alpha) + back * alpha
        done += 1
    return to_u8(out), done


def faces_stage(img_u8, backend, models_dir, blend, det_thr):
    if not backend.ok:
        log("    ! faces skipped: torch/spandrel is not installed")
        return img_u8, 0
    try:
        yunet = model_path("yunet", models_dir)
        marks = detect_faces_yunet(img_u8, yunet, det_thr)
        if not marks:
            log("    no face found (try --face-det-thr 0.3)")
            return img_u8, 0
        mf = backend.get("codeformer")
        return restore_faces(img_u8, marks, mf.fn, blend)
    except Exception as e:  # noqa: BLE001
        log(f"    ! faces stage failed: {e}")
        return img_u8, 0


# --------------------------------------------------------------------------
# Stage 5: colorize (keeps original brightness)
# --------------------------------------------------------------------------
def merge_color(img_u8, colorized_small_u8, strength=1.0):
    """Take only the a,b color channels from the colorized image, keep L of the original."""
    h, w = img_u8.shape[:2]
    lab_small = cv2.cvtColor(colorized_small_u8, cv2.COLOR_RGB2LAB)
    ab = cv2.resize(lab_small[..., 1:], (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    ab = 128.0 + (ab - 128.0) * float(strength)
    lab = cv2.cvtColor(img_u8, cv2.COLOR_RGB2LAB)
    lab[..., 1:] = np.clip(ab + 0.5, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def colorize_stage(img_u8, backend, strength, override=None):
    if not backend.ok:
        log("    ! colorize skipped: torch/spandrel is not installed")
        return img_u8, False
    try:
        mf = backend.get("ddcolor", override)
        small = cv2.resize(img_u8, (512, 512), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        gray3 = np.stack([gray] * 3, axis=-1)
        out = mf.fn(to_f32(gray3))
        if not np.isfinite(out).all():
            raise RuntimeError("output contains NaN")
        return merge_color(img_u8, to_u8(out), strength), True
    except Exception as e:  # noqa: BLE001
        log(f"    ! colorize failed: {e}")
        return img_u8, False


# --------------------------------------------------------------------------
# Stage 6: light contrast
# --------------------------------------------------------------------------
def enhance(img_u8, clip=1.5):
    lab = cv2.cvtColor(img_u8, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------
def load_rgb(path):
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    if im.mode in ("I;16", "I;16B", "I;16L", "I"):
        arr = np.array(im, dtype=np.float32)
        arr = arr / 256.0 if arr.max() > 255 else arr
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        return np.stack([arr] * 3, axis=-1)
    if "A" in im.mode or im.mode == "P":
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return np.array(im.convert("RGB"))


def save_rgb(path, img_u8, jpg_quality=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img_u8).save(path)
    if jpg_quality:
        Image.fromarray(img_u8).save(path.with_suffix(".jpg"), quality=jpg_quality, subsampling=0)


def collect_files(inp, outdir):
    p = Path(inp).expanduser()
    if p.is_file():
        return [p]
    if not p.is_dir():
        raise SystemExit(f"Input not found: {p}")
    files = []
    for f in sorted(p.iterdir()):
        if not f.is_file() or f.suffix.lower() not in IMAGE_EXTS:
            continue
        if f.stem.endswith("_mask") or f.stem.endswith("_restored"):
            continue
        files.append(f)
    return files


# --------------------------------------------------------------------------
# Main pipeline for one image
# --------------------------------------------------------------------------
def process_image(path, args, backend, outdir):
    t0 = time.time()
    log(f"\n== {path.name}")
    img = load_rgb(path)
    h, w = img.shape[:2]
    log(f"    size: {w}x{h}")
    if max(h, w) * args.scale > 12000:
        log("    ! output will be very large. Use --scale 2 or 1 if you run out of memory.")

    steps_dir = outdir / "steps"

    def step(name, arr):
        if args.save_steps:
            save_rgb(steps_dir / f"{path.stem}_{name}.png", arr)

    # 1. burnt pixels + manual mask
    if not args.no_despike:
        img, n = remove_spikes(img, args.spike_thr)
        log(f"    1. burnt pixels fixed: {n}")
    mask_file = path.with_name(path.stem + "_mask.png")
    if mask_file.exists():
        img, n = apply_manual_mask(img, mask_file)
        log(f"    1. manual mask used ({n} pixels)")
    step("1_cleaned", img)

    # 2. JPEG cleanup
    if not args.no_jpeg_fix:
        img, how = fix_jpeg(img, backend, args.tile)
        log(f"    2. JPEG cleanup: {how}")
        step("2_jpegfix", img)

    # 3. upscale
    img, how = upscale(img, args.scale, backend, args.tile)
    log(f"    3. upscale: {how} -> {img.shape[1]}x{img.shape[0]}")
    step("3_upscaled", img)

    # 4. faces
    if args.faces:
        img, n = faces_stage(img, backend, backend.models_dir, args.face_blend, args.face_det_thr)
        log(f"    4. faces restored: {n} (blend {args.face_blend})")
        step("4_faces", img)

    # 5. colorize
    if args.colorize:
        img, ok = colorize_stage(img, backend, args.color_strength, args.colorize_model)
        log(f"    5. colorize: {'DDColor' if ok else 'skipped'}")
        step("5_color", img)

    # 6. contrast
    if args.enhance:
        img = enhance(img)
        log("    6. contrast: CLAHE")

    out_file = outdir / f"{path.stem}_restored.png"
    save_rgb(out_file, img, 95 if args.jpg else None)
    log(f"    saved: {out_file}   ({time.time() - t0:.0f}s)")


def run_check(backend, models_dir):
    log(f"python : {sys.version.split()[0]}")
    log(f"opencv : {cv2.__version__}")
    log(f"numpy  : {np.__version__}")
    if backend.ok:
        log(f"torch  : {backend.torch.__version__}  (device: {backend.device})")
        try:
            import spandrel

            log(f"spandrel: {getattr(spandrel, '__version__', 'installed')}")
            log("spandrel_extra_arches (needed for DDColor + CodeFormer): " + ("OK" if register_extra_arches() else "NOT INSTALLED -> pip install spandrel_extra_arches"))
        except Exception:  # noqa: BLE001
            pass
    else:
        log(f"torch/spandrel: NOT available -> {backend.reason}")
        log("   (the script still works with OpenCV only: no AI upscale, faces or colors)")
    log(f"models folder: {models_dir}")
    for key, (fname, _) in MODELS.items():
        p = models_dir / fname
        log(f"   {fname:36s} {'found' if p.exists() else 'will be downloaded when needed'}")
    has_yunet = hasattr(cv2, "FaceDetectorYN")
    log(f"opencv face detector (YuNet): {'yes' if has_yunet else 'NO (--faces will not work)'}")


def build_parser():
    p = argparse.ArgumentParser(
        description="Restore old digital photos (JPEG damage, burnt pixels, low resolution, color).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("input", nargs="?", help="image file or folder of images")
    p.add_argument("-o", "--output", help="output folder (default: <input folder>/restored)")
    p.add_argument("--scale", type=int, choices=[1, 2, 4], default=2, help="upscale factor (1 = no upscale)")
    p.add_argument("--faces", action="store_true", help="restore faces with CodeFormer (soft blend)")
    p.add_argument("--face-blend", type=float, default=0.4, help="0 = original face, 1 = fully restored face")
    p.add_argument("--face-det-thr", type=float, default=0.5, help="face detector threshold (lower finds more faces)")
    p.add_argument("--colorize", action="store_true", help="colorize black-and-white/sepia photos (DDColor)")
    p.add_argument("--color-strength", type=float, default=1.0, help="0 = no color, 1 = full color")
    p.add_argument("--colorize-model", help="path to a DDColor .pth file (if auto download fails)")
    p.add_argument("--enhance", action="store_true", help="light contrast improvement")
    p.add_argument("--no-despike", action="store_true", help="skip burnt pixel removal")
    p.add_argument("--spike-thr", type=int, default=60, help="burnt pixel sensitivity (lower = more pixels fixed)")
    p.add_argument("--no-jpeg-fix", action="store_true", help="skip JPEG cleanup")
    p.add_argument("--tile", type=int, default=256, help="tile size for the AI upscaler (smaller = less RAM, 0 = off)")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")
    p.add_argument("--threads", type=int, default=None, help="CPU threads for torch (default: all)")
    p.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR), help="where model files are stored")
    p.add_argument("--jpg", action="store_true", help="also save a high-quality JPG")
    p.add_argument("--save-steps", action="store_true", help="save the result of every step (for comparing)")
    p.add_argument("--check", action="store_true", help="show installed libraries and models, then exit")
    return p


def main():
    args = build_parser().parse_args()
    models_dir = Path(args.models_dir).expanduser()
    backend = Backend(args.device, models_dir, args.threads or os.cpu_count())

    if args.check:
        run_check(backend, models_dir)
        return
    if not args.input:
        build_parser().error("input is required (a file or a folder)")

    inp = Path(args.input).expanduser()
    outdir = Path(args.output).expanduser() if args.output else (inp if inp.is_dir() else inp.parent) / "restored"
    files = collect_files(inp, outdir)
    if not files:
        raise SystemExit("No images found.")

    if not backend.ok:
        log(f"NOTE: torch/spandrel not available ({backend.reason}).")
        log("      Using OpenCV only: no AI upscale, no faces, no colorize. Run with --check for help.\n")
    log(f"{len(files)} image(s) -> {outdir}")

    failed = 0
    for f in files:
        try:
            process_image(f, args, backend, outdir)
        except Exception:  # noqa: BLE001
            failed += 1
            log(f"    ERROR in {f.name}:")
            traceback.print_exc()
    log(f"\nDone. {len(files) - failed} ok, {failed} failed.")


if __name__ == "__main__":
    main()
