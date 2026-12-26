#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
restore_video.py  -  Restore a LONG old video in independent PARTS.

Author : Yousef Alami
GitHub : https://github.com/yousefalami

Idea: every session / computer processes ONE range of the video ("from 10 to 20 minutes")
and produces ONE finished file  parts/part_f00017982-f00035964.mp4  that already contains its own
audio. The name and the tags inside the file say exactly which frames it holds. Later, join_parts.py
joins all parts (from any number of sessions / computers / people) and checks that nothing is missing or doubled.

Why the join is safe for sound:
  * parts are cut on exact FRAME numbers (frame = round(time * fps)), so two neighbouring parts
    always meet exactly, whoever made them;
  * every part has exactly the frames of its range (checked), so the video length is exact;
  * the final video gets the audio from the ORIGINAL file in one piece (never from the parts), so the
    audio is untouched and cannot drift.

Commands
  info    video information (to choose your ranges)
  cfr     make a constant-frame-rate copy (only needed if 'info' says so; the notebook does it by itself)
  test    process a few seconds: speed estimate + before/after pictures (do this first)
  status  what is finished, what is unfinished or running, what comes next
  part    process one range:   --from 10 --to 20      (see time formats below)
          WITHOUT --from/--to (= auto) it finds out by itself where the work stopped:
            1. an unfinished range (e.g. the session ended in the middle) is continued, piece by piece;
            2. otherwise the first part of the video nobody has done yet is taken, --auto-minutes long.
          Several sessions that write into the SAME output folder (shared Drive folder) never take the same
          range: a range being worked on carries a lock with a heartbeat; a range whose owner shows no sign
          of life for --lock-minutes counts as abandoned and is continued by the next run.

Time formats:  10 = minute 10 | 10.5 = 10.5 minutes | 10:30 = 10 min 30 s | 1:05:00 = 1 h 5 min | end = end of video
               f17982 = exactly frame number 17982 (join_parts.py prints missing ranges like this)

Built-in processing (each step optional), in this order for every frame:
  1. --descratch : removes thin vertical scratches/dust that appear in ONE frame only
                   (a pixel is changed only if it is thin, long, vertical AND different from the
                   same place in the previous and next frame). Scratches that stay in the same place
                   for 2 or more frames are NOT removed, and a thin vertical object that moves fast
                   can be mistaken for a scratch: always check the red overlay of the test command.
  2. --colorize  : DDColor. Only the color is taken, the original brightness is kept.
                   Color is smoothed over time (no flicker) and reset at scene cuts.
  3. --scale 2|4 : Real-ESRGAN upscale, mixed with a plain resize (--sr-blend) to invent less texture.
Or use your own tool for each piece:  --custom-cmd "python tool.py -i {input} -o {output}"

Examples
  python3 restore_video.py info video.mp4 -o ./out
  python3 restore_video.py test video.mp4 -o ./out --at-minute 5 --colorize --descratch
  python3 restore_video.py part video.mp4 -o ./out --from 0 --to 20 --colorize --descratch
  python3 join_parts.py ./all_parts --audio-from video.mp4 -o final.mp4

Use the same processing options for every part (the file tags contain a fingerprint, join_parts.py warns).
"""

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

try:
    import restore_photos as rp  # noqa: E402
except ImportError:
    sys.exit("restore_photos.py must be in the same folder as restore_video.py")

PART_TAG = "RESTORE_PART v1"


def log(msg=""):
    print(msg, flush=True)


# ==========================================================================
# ffmpeg / ffprobe helpers
# ==========================================================================
_FFMPEG_VER = None


def ffmpeg_version():
    global _FFMPEG_VER
    if _FFMPEG_VER is None:
        try:
            out = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout
            m = re.search(r"ffmpeg version [^\d]*(\d+)\.(\d+)", out)
            _FFMPEG_VER = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
        except FileNotFoundError:
            sys.exit("ffmpeg is not installed.")
    return _FFMPEG_VER


def passthrough_args():
    """Do not let ffmpeg duplicate/drop frames while decoding."""
    major, minor = ffmpeg_version()
    if major > 5 or (major == 5 and minor >= 1):
        return ["-fps_mode", "passthrough"]
    return ["-vsync", "0"]


def _frac(s):
    try:
        f = Fraction(str(s))
        return f if f > 0 else None
    except Exception:  # noqa: BLE001
        return None


def _float(s):
    try:
        return float(s)
    except Exception:  # noqa: BLE001
        return None


def _ffprobe(args):
    r = subprocess.run(["ffprobe", "-v", "error"] + args, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("ffprobe failed: " + r.stderr.strip())
    return r.stdout


def probe(video):
    j = json.loads(
        _ffprobe(
            [
                "-select_streams", "v:0",
                "-show_entries",
                "stream=width,height,sample_aspect_ratio,r_frame_rate,avg_frame_rate,nb_frames,duration,start_time"
                ":stream_tags=rotate:stream_side_data=rotation:format=duration,start_time",
                "-of", "json", str(video),
            ]
        )
    )
    if not j.get("streams"):
        raise RuntimeError("No video stream found.")
    s, f = j["streams"][0], j.get("format", {})
    fps = _frac(s.get("r_frame_rate")) or _frac(s.get("avg_frame_rate"))
    if not fps:
        raise RuntimeError("Cannot read the frame rate.")
    avg = _frac(s.get("avg_frame_rate"))
    vfr = bool(avg and abs(float(avg) - float(fps)) / float(fps) > 0.01)
    dur = float(s.get("duration") or f.get("duration") or 0)
    nb = int(s["nb_frames"]) if str(s.get("nb_frames", "")).isdigit() else 0
    if nb <= 0:
        try:
            j2 = json.loads(_ffprobe(["-count_packets", "-select_streams", "v:0",
                                       "-show_entries", "stream=nb_read_packets", "-of", "json", str(video)]))
            nb = int(j2["streams"][0]["nb_read_packets"])
        except Exception:  # noqa: BLE001
            nb = 0
    if nb <= 0:
        nb = int(round(dur * float(fps)))
    vs, cs = _float(s.get("start_time")), _float(f.get("start_time")) or 0.0
    vrel = (vs - cs) if vs is not None else 0.0  # where the first video frame is, inside the container timeline
    if abs(vrel) < 1e-4:
        vrel = 0.0
    audio = bool(_ffprobe(["-select_streams", "a:0", "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(video)]).strip())
    real = _float(s.get("duration"))
    if real and nb > 0 and abs(nb / float(fps) - real) > max(0.25, 2.0 / float(fps)):
        vfr = True  # the frames do not fill the duration evenly
    w, h = int(s["width"]), int(s["height"])
    sar = _frac(str(s.get("sample_aspect_ratio", "")).replace(":", "/")) or Fraction(1)
    # phone videos: ffmpeg turns the picture while decoding, the header still has the unturned size
    rot = _float((s.get("tags") or {}).get("rotate")) or 0.0
    for sd in s.get("side_data_list") or []:
        rot = _float(sd.get("rotation")) or rot
    if int(round(abs(rot))) % 180 == 90:
        w, h, sar = h, w, 1 / sar
    return {
        "w": w, "h": h, "sar": sar, "fps": fps, "frames": nb,
        "duration": dur or nb / float(fps), "vfr": vfr, "audio": audio, "vrel": vrel,
    }


def count_frames(path):
    j = json.loads(_ffprobe(["-count_packets", "-select_streams", "v:0",
                              "-show_entries", "stream=nb_read_packets", "-of", "json", str(path)]))
    return int(j["streams"][0]["nb_read_packets"])


def stream_duration(path, sel):
    try:
        j = json.loads(_ffprobe(["-select_streams", sel, "-show_entries", "stream=duration", "-of", "json", str(path)]))
        return _float(j["streams"][0].get("duration"))
    except Exception:  # noqa: BLE001
        return None


def fmt_ts(frame, fps):
    s = int(round(frame / float(fps)))
    return f"{s // 3600}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def fps_str(fps):
    return f"{fps.numerator}/{fps.denominator}"


_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫،", "01234567890123456789.,")


def parse_time(text):
    """'10' -> 600 s (minutes!), '10.5' -> 630 s, '10:30' -> 630 s, '1:05:00' -> 3900 s, 'end' -> None.
    Persian/Arabic digits are accepted."""
    t = str(text).strip().lower().translate(_DIGITS).replace(",", ".")
    if t in ("", "end", "e", "the end", "آخر"):
        return None
    try:
        parts = [Fraction(p.strip()) for p in t.split(":")]
    except (ValueError, ZeroDivisionError):
        raise ValueError(f"cannot understand the time {text!r}. Use 10, 10.5, 10:30, 1:05:00 or end")
    if len(parts) == 1:
        return parts[0] * 60
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    raise ValueError(f"cannot understand the time {text!r}")


def time_to_frame(seconds, fps):
    return int(seconds * fps + Fraction(1, 2))  # round half up (same rule on every machine)


def parse_point(text, fps):
    """A point in the video as a FRAME number. Accepts times (see parse_time), 'end' (-> None) or 'f17982'
    (an exact frame number; join_parts.py prints missing ranges in this form)."""
    t = str(text).strip().lower().translate(_DIGITS)
    m = re.fullmatch(r"f\s*(\d+)", t)
    if m:
        return int(m.group(1))
    sec = parse_time(t)
    return None if sec is None else time_to_frame(sec, fps)


def resolve_range(a, info):
    fps, total = info["fps"], info["frames"]
    try:
        f0, f1 = parse_point(a.t_from, fps), parse_point(a.t_to, fps)
    except ValueError as e:
        sys.exit("ERROR: " + str(e))
    start = 0 if f0 is None else f0
    end = total if f1 is None else f1
    if start >= total:
        sys.exit(f"ERROR: --from {a.t_from} is after the end of the video ({fmt_ts(total, fps)}).")
    if end > total:
        log(f"NOTE: --to {a.t_to} is after the end of the video; using the end ({fmt_ts(total, fps)}).")
        end = total
    if end <= start:
        sys.exit("ERROR: --to must be after --from.")
    return start, end


# ==========================================================================
# Scratch / dust removal (temporal + spatial, conservative)
# ==========================================================================
def descratch(prev, cur, nxt, width=3, min_len=25, thr=20):
    """Return (clean_frame, mask or None).  Handles scratches/dust that exist in a single frame.
    A pixel is replaced ONLY when it is
    (a) a thin bright/dark vertical line (thinner than 2*width+1 px, at least min_len px tall) and
    (b) different from the median of previous/current/next frame by >= thr.
    Replacement = that temporal median (the clean background)."""
    p = cur if prev is None else prev
    n = cur if nxt is None else nxt
    med = np.maximum(np.minimum(p, cur), np.minimum(np.maximum(p, cur), n))
    diff = np.abs(cur.astype(np.int16) - med.astype(np.int16)).max(axis=2)
    if int(diff.max()) < thr:
        return cur, None
    g = cv2.cvtColor(cur, cv2.COLOR_RGB2GRAY)
    k = np.ones((1, 2 * int(width) + 1), np.uint8)
    bright = cv2.subtract(g, cv2.morphologyEx(g, cv2.MORPH_OPEN, k))
    dark = cv2.subtract(cv2.morphologyEx(g, cv2.MORPH_CLOSE, k), g)
    cand = (np.maximum(bright, dark) > thr).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8))
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((int(min_len), 1), np.uint8))
    mask = (cand > 0) & (diff >= thr)
    if not mask.any():
        return cur, None
    mask = cv2.dilate(mask.astype(np.uint8), np.ones((1, 3), np.uint8)) > 0
    out = cur.copy()
    out[mask] = med[mask]
    return out, mask


# ==========================================================================
# Models (GPU) - the heavy parts
# ==========================================================================
class VideoBackend(rp.Backend):
    """rp.Backend + optional fp16 for the upscaler + cudnn autotune."""

    def __init__(self, device_name, models_dir, threads=None):
        super().__init__(device_name, models_dir, threads)
        if self.ok and self.device.type == "cuda":
            self.torch.backends.cudnn.benchmark = True

    def get_model(self, key, half=False):
        if not self.ok:
            raise RuntimeError(f"torch/spandrel not available ({self.reason})")
        ck = (key, "half" if half else "float")
        if ck in self.cache:
            return self.cache[ck]
        if not half:
            self.cache[ck] = self.get(key)
            return self.cache[ck]
        from spandrel import ModelLoader

        torch, device = self.torch, self.device
        rp.register_extra_arches()
        desc = ModelLoader().load_from_file(str(rp.model_path(key, self.models_dir)))
        desc.to(device)
        desc.eval()
        use_half = device.type == "cuda" and bool(getattr(desc, "supports_half", False))
        if use_half:
            desc.half()
        dtype = torch.float16 if use_half else torch.float32
        sr = getattr(desc, "size_requirements", None)

        in_ch = int(getattr(desc, "input_channels", 3) or 3)

        def fn(patch):
            return rp.run_desc(desc, patch, torch, device, dtype, in_ch)

        mf = SimpleNamespace(fn=fn, scale=int(getattr(desc, "scale", 1) or 1),
                             multiple=int(getattr(sr, "multiple_of", 1) or 1),
                             minimum=int(getattr(sr, "minimum", 0) or 0), half=use_half)
        self.cache[ck] = mf
        return mf


COLOR_MODELS = ("tiny", "modelscope", "artistic", "paper")


def color_model_key(name):
    """DDColor checkpoints: tiny (220 MB, fast) or the large ones (912 MB): modelscope = best general choice
    (recommended by the DDColor authors for images outside ImageNet), artistic = trained without the
    colorfulness loss (fewer odd color blocks), paper = the model of the paper."""
    return "ddcolor" if name in (None, "", "tiny") else f"ddcolor_{name}"


def scene_signature(gray):
    """Small, blurred, brightness- and contrast-normalised thumbnail. Comparing two of them finds real scene
    cuts but ignores the flicker of old film, grain, scratches and ordinary camera / object motion."""
    t = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    t = cv2.GaussianBlur(t, (0, 0), 2.0)
    return (t - t.mean()) / (t.std() + 2.0)


class Processor:
    """Per-frame processing. Keeps the smoothed color between frames."""

    def __init__(self, a, backend):
        self.a, self.backend = a, backend
        self.color_mf = self.up_mf = None
        self.ab = self.prev_g = None
        self.reset_stats()

    def reset_stats(self):
        self.stats = {"chroma_sum": 0.0, "frames": 0, "scratch_px": 0, "cuts": 0}

    def load(self):
        a = self.a
        if a.colorize:
            self.color_mf = self.backend.get_model(color_model_key(a.color_model), half=False)
        if a.scale > 1:
            self.up_mf = self.backend.get_model("esrgan_x4" if a.scale == 4 else "esrgan_x2", half=a.fp16)

    # ---- color -----------------------------------------------------------
    def _color_state(self, img):
        a = self.a
        small = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        out = self.color_mf.fn(rp.to_f32(np.stack([gray] * 3, axis=-1)))
        if not np.isfinite(out).all():
            raise RuntimeError("colorizer produced NaN")
        ab = cv2.cvtColor(rp.to_u8(out), cv2.COLOR_RGB2LAB)[..., 1:].astype(np.float32)
        g = scene_signature(gray)
        cut = self.prev_g is not None and float(np.abs(g - self.prev_g).mean()) > 0.7 * a.cut_threshold / 25.0
        if cut:
            self.stats["cuts"] += 1
        if self.ab is None or cut or a.color_smooth <= 0:
            self.ab = ab
        else:
            self.ab = a.color_smooth * self.ab + (1.0 - a.color_smooth) * ab
        self.prev_g = g

    def _apply_color(self, img):
        h, w = img.shape[:2]
        ab = cv2.resize(self.ab, (w, h), interpolation=cv2.INTER_CUBIC)
        ab = 128.0 + (ab - 128.0) * float(self.a.color_strength)
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        lab[..., 1:] = np.clip(ab + 0.5, 0, 255).astype(np.uint8)
        self.stats["chroma_sum"] += float(np.abs(self.ab - 128.0).mean())
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    # ---- upscale ---------------------------------------------------------
    def _upscale(self, img):
        a = self.a
        h, w = img.shape[:2]
        f = rp.to_f32(img)
        tile = a.tile if a.tile >= 0 else (0 if h * w <= 1280 * 720 else 512)
        out = rp.apply_model(self.up_mf, f, tile=tile, overlap=16)
        rp.check_output(out, f, 0.2, "upscaler")
        s = a.scale
        if out.shape[0] != h * s or out.shape[1] != w * s:
            out = cv2.resize(out, (w * s, h * s), interpolation=cv2.INTER_LANCZOS4)
        if a.sr_blend < 1.0:
            plain = cv2.resize(f, (w * s, h * s), interpolation=cv2.INTER_LANCZOS4)
            out = out * float(a.sr_blend) + plain * (1.0 - float(a.sr_blend))
        return rp.to_u8(out)

    def upscale(self, img):
        try:
            return self._upscale(img)
        except Exception as e:  # noqa: BLE001
            if getattr(self.up_mf, "half", False):
                log(f"    ! fp16 upscaler failed ({e}); switching to fp32")
                self.up_mf = self.backend.get_model("esrgan_x4" if self.a.scale == 4 else "esrgan_x2", half=False)
                return self._upscale(img)
            raise

    # ---- one frame -------------------------------------------------------
    def process(self, prev, cur, nxt, emit=True):
        a = self.a
        img, mask = cur, None
        if a.descratch:
            img, mask = descratch(prev, cur, nxt, a.scratch_width, a.scratch_len, a.scratch_thr)
            if emit and mask is not None:
                self.stats["scratch_px"] += int(mask.sum())
        if a.colorize:
            self._color_state(img)
            if emit:
                img = self._apply_color(img)
        if not emit:
            return None, mask
        if a.scale > 1:
            img = self.upscale(img)
        self.stats["frames"] += 1
        return img, mask


def preflight(a, backend, proc):
    """Fail BEFORE spending hours: load every model and run it once."""
    if a.custom_cmd:
        return
    need_ai = a.colorize or a.scale > 1
    if need_ai:
        if not backend.ok:
            sys.exit(f"ERROR: torch/spandrel not available: {backend.reason}\n   Install them (see --help).")
        log(f"device: {backend.device}")
        if backend.device.type == "cpu" and not a.allow_cpu:
            sys.exit("ERROR: no GPU found. On CPU one minute of video can take hours.\n"
                     "   Change the runtime to GPU, or add --allow-cpu if you really want that.")
    try:
        proc.load()
        dummy = (np.linspace(0, 255, 96 * 128 * 3).reshape(96, 128, 3)).astype(np.uint8)
        proc.process(None, dummy, None, emit=True)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit("ERROR: a model failed to load/run (details above). Nothing was processed.")
    proc.ab = proc.prev_g = None
    proc.reset_stats()
    log("models OK")


# ==========================================================================
# Frame I/O through ffmpeg pipes
# ==========================================================================
def _read_exact(f, n):
    buf = bytearray(n)
    mv, got = memoryview(buf), 0
    while got < n:
        r = f.readinto(mv[got:])
        if not r:
            break
        got += r
    return buf if got == n else None


def seek_seconds(info, frame):
    """Container time to seek to so that decoding starts exactly at `frame` (half a frame earlier)."""
    return max(0.0, info["vrel"] + (frame - 0.5) / float(info["fps"]))


class Reader:
    def __init__(self, src, info, first, count):
        self.w, self.h = info["w"], info["h"]
        cmd = ["ffmpeg", "-v", "error", "-nostdin"]
        if first > 0:
            cmd += ["-ss", f"{seek_seconds(info, first):.6f}"]
        cmd += ["-i", str(src), "-map", "0:v:0", "-an", "-sn", "-dn", "-frames:v", str(count)]
        cmd += passthrough_args() + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        self.err = tempfile.TemporaryFile()
        self.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=self.err)
        self.n = 0

    def read(self):
        buf = _read_exact(self.p.stdout, self.w * self.h * 3)
        if buf is None:
            return None
        self.n += 1
        return np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3)

    def close(self):
        try:
            self.p.stdout.close()
        except Exception:  # noqa: BLE001
            pass
        self.p.wait()
        self.err.seek(0)
        msg = self.err.read().decode(errors="replace").strip()
        self.err.close()
        return msg


class Encoder:
    def __init__(self, out_file, w, h, fps, a, sar=Fraction(1)):
        self.w, self.h = w, h
        gop = max(1, int(round(float(fps) * 2)))
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{w}x{h}", "-r", fps_str(fps), "-i", "-",
               "-vf", "scale=out_color_matrix=bt709:out_range=tv" + (f",setsar={sar.numerator}/{sar.denominator}" if sar != 1 else ""),
               "-c:v", "libx264", "-preset", a.preset, "-crf", str(a.crf), "-pix_fmt", "yuv420p",
               "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
               "-g", str(gop), "-an", str(out_file)]
        self.err = tempfile.TemporaryFile()
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=self.err)

    def write(self, img):
        try:
            self.p.stdin.write(np.ascontiguousarray(img).data)
        except (BrokenPipeError, OSError):
            self.p.wait()
            raise RuntimeError("encoder stopped: " + self.close_msg())

    def close_msg(self):
        self.err.seek(0)
        return self.err.read().decode(errors="replace").strip()[-800:]

    def close(self):
        try:
            self.p.stdin.close()
        except Exception:  # noqa: BLE001
            pass
        rc = self.p.wait()
        msg = self.close_msg()
        self.err.close()
        if rc != 0:
            raise RuntimeError("encoder failed: " + msg)


# ==========================================================================
# Processing one range of frames -> one mp4 (video only)
# ==========================================================================
def process_range(a, info, src, proc, start, end, out_file, label="", samples=None, sample_at=()):
    total, fps = info["frames"], info["fps"]
    n_out = end - start
    use_ctx = a.colorize or a.descratch
    pre = min(a.preroll, start) if use_ctx else 0
    first = start - pre
    lookahead = 1 if (a.descratch and end < total) else 0
    reader = Reader(src, info, first, pre + n_out + lookahead)
    ow, oh = (info["w"] * a.scale) // 2 * 2, (info["h"] * a.scale) // 2 * 2
    enc = Encoder(out_file, ow, oh, fps, a, info["sar"])
    t0, last_print, written = time.time(), time.time(), 0
    t_emit0 = None
    last_img = None
    try:
        prev, cur = None, reader.read()
        nxt = reader.read() if cur is not None else None
        k = 0
        while cur is not None and k < pre + n_out:
            if k == pre:
                proc.reset_stats()
                t_emit0 = time.time()
            img, mask = proc.process(prev, cur, nxt, emit=(k >= pre))
            if k >= pre:
                if img.shape[0] != oh or img.shape[1] != ow:
                    img = img[:oh, :ow]
                enc.write(img)
                last_img = img
                if samples is not None and (k - pre) in sample_at:
                    samples[k - pre] = (cur.copy(), img.copy(), None if mask is None else mask.copy())
                written += 1
                if time.time() - last_print > 30:
                    el = time.time() - t_emit0
                    log(f"    {label} {written}/{n_out} frames  {written / max(el, 1e-6):.2f} fps  "
                        f"ETA {(n_out - written) / max(written / max(el, 1e-6), 1e-6) / 60:.1f} min")
                    last_print = time.time()
            prev, cur = cur, nxt
            nxt = reader.read() if cur is not None else None
            k += 1
        # The header of many files counts one or a few frames more at the very END than the decoder delivers.
        # Only there (last piece of the video, at most half a second) the last frame is repeated, so the
        # frame count - and with it the sound - stays exact.
        missing = n_out - written
        if end == total and last_img is not None and 0 < missing <= max(12, int(float(fps) / 2)):
            for _ in range(missing):
                enc.write(last_img)
            written += missing
            log(f"    note: the last {missing} frame(s) of the video could not be decoded; the last frame was repeated")
    finally:
        rmsg = reader.close()
    enc.close()
    if written < n_out:
        log(f"    ! {label}: only {written} of {n_out} frames could be read. {rmsg[-300:]}")
    s = proc.stats
    el = time.time() - (t_emit0 or t0)
    return {
        "frames": written, "seconds": round(time.time() - t0, 1), "emit_seconds": round(el, 1),
        "fps": round(written / max(el, 1e-6), 3),
        "chroma": round(s["chroma_sum"] / max(s["frames"], 1), 2) if a.colorize else None,
        "scratch_px": s["scratch_px"], "cuts": s["cuts"],
    }


def run_custom(a, info, src, start, end, out_file, workdir):
    """Cut the exact range, let YOUR command process it, normalize the result."""
    w = Path(workdir) / "custom"
    shutil.rmtree(w, ignore_errors=True)
    w.mkdir(parents=True)
    cut, res = w / "in.mp4", w / "out.mp4"
    n, fps = end - start, info["fps"]
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y"]
    if start > 0:
        cmd += ["-ss", f"{seek_seconds(info, start):.6f}"]
    cmd += ["-i", str(src), "-map", "0:v:0", "-an", "-sn", "-frames:v", str(n)] + passthrough_args()
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "0", "-pix_fmt", "yuv420p", str(cut)]
    t0 = time.time()
    subprocess.run(cmd, check=True)
    user_cmd = a.custom_cmd.format(input=shlex.quote(str(cut)), output=shlex.quote(str(res)), workdir=shlex.quote(str(w)))
    log(f"    custom command: {user_cmd}")
    p = subprocess.Popen(user_cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print("    | " + line.rstrip(), flush=True)
    if p.wait() != 0 or not res.exists():
        raise RuntimeError("custom command failed or did not create the output file")
    try:
        ofps = _frac(_ffprobe(["-select_streams", "v:0", "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", str(res)]).strip())
        if ofps and abs(float(ofps) - float(fps)) / float(fps) > 0.01:
            log(f"    WARNING: your tool changed the frame rate ({float(fps):.3f} -> {float(ofps):.3f}). Frames are duplicated/dropped "
                "to match the original, so the audio stays in sync, but check the result.")
    except Exception:  # noqa: BLE001
        pass
    norm = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(res), "-map", "0:v:0", "-an",
            "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2,scale=out_color_matrix=bt709:out_range=tv",
            "-c:v", "libx264", "-preset", a.preset, "-crf", str(a.crf), "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            "-r", fps_str(fps), "-g", str(max(1, int(round(float(fps) * 2)))), str(out_file)]
    subprocess.run(norm, check=True)
    got = count_frames(out_file)
    if got != n:
        raise RuntimeError(f"your command changed the number of frames: expected {n}, got {got}. "
                           "Every piece must keep its frame count (and frame rate), otherwise the audio goes out of sync.")
    shutil.rmtree(w, ignore_errors=True)
    return {"frames": got, "seconds": round(time.time() - t0, 1), "emit_seconds": round(time.time() - t0, 1),
            "fps": round(got / max(time.time() - t0, 1e-6), 3), "chroma": None, "scratch_px": 0, "cuts": 0}


# ==========================================================================
# Settings fingerprint, work folders
# ==========================================================================
def settings_dict(a):
    keys = ["scale", "colorize", "color_smooth", "color_strength", "cut_threshold", "descratch",
            "scratch_width", "scratch_len", "scratch_thr", "sr_blend", "crf", "custom_cmd"]
    return {k: getattr(a, k, None) for k in keys}


def _settings_for_hash(a):
    d = settings_dict(a)
    m = getattr(a, "color_model", "tiny")
    if a.colorize and m not in (None, "", "tiny"):
        d["color_model"] = m
    return d


def settings_hash(a):
    return hashlib.md5(json.dumps(_settings_for_hash(a), sort_keys=True).encode()).hexdigest()[:8]


def default_workdir(a):
    if a.work_dir:
        p = Path(a.work_dir)
    elif Path("/content").exists():
        p = Path("/content/work")
    else:
        p = Path(tempfile.gettempdir()) / "restore_video_work"
    p.mkdir(parents=True, exist_ok=True)
    return p


def prepare_source(a, workdir):
    src = Path(a.video).expanduser()
    if not src.exists():
        sys.exit(f"ERROR: video not found: {src}")
    if not a.local_copy:
        return src
    dst = workdir / ("src_" + src.name)
    size = src.stat().st_size
    if dst.exists() and dst.stat().st_size == size:
        return dst
    if shutil.disk_usage(workdir).free < size * 1.5 + 5e9:
        log("WARNING: not enough local disk for a local copy, reading from the original path.")
        return src
    log(f"copying the video to local disk ({size / 1e9:.1f} GB, once per session) ...")
    t0 = time.time()
    shutil.copyfile(src, dst)
    log(f"   done in {time.time() - t0:.0f}s")
    return dst


def open_video(a):
    workdir = default_workdir(a)
    src = prepare_source(a, workdir)
    return workdir, src, probe(src)


def make_cfr(src, dst):
    """Copy of a variable-frame-rate video with a constant frame rate (same length, sound copied)."""
    info = probe(src)
    fps = min(info["fps"], Fraction(60))
    dst = Path(dst)
    tmp = dst.with_name(dst.stem + ".tmp" + dst.suffix)
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(src), "-map", "0:v:0", "-map", "0:a:0?",
                        "-vf", f"fps={fps_str(fps)}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "12",
                        "-pix_fmt", "yuv420p", "-c:a", "copy", str(tmp)], capture_output=True, text=True)
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        sys.exit("ERROR: could not convert to a constant frame rate:\n" + r.stderr[-800:])
    os.replace(tmp, dst)


def cmd_cfr(a):
    src, dst = Path(a.video).expanduser(), Path(a.output).expanduser()
    if not src.exists():
        sys.exit(f"ERROR: video not found: {src}")
    if not probe(src)["vfr"]:
        log("constant frame rate: nothing to do")
        return
    if dst.exists():
        log(f"using the existing constant-frame-rate copy: {dst}")
        return
    log("variable frame rate: making a constant-frame-rate copy (needed for exact sound) ...")
    make_cfr(src, dst)
    log(f"done: {dst}   (use this file instead of the original everywhere)")


def refuse_vfr(info, a):
    if info["vfr"]:
        sys.exit("ERROR: this video has a variable frame rate, the sound would go out of sync.\n"
                 f"   Convert it first:  python3 restore_video.py cfr {a.video} -o video_cfr.mkv\n"
                 "   and then use video_cfr.mkv instead of the original everywhere (also for --audio-from).")


def print_info(info):
    fps = info["fps"]
    log(f"video   : {info['w']}x{info['h']}  {float(fps):.3f} fps  {info['frames']} frames  "
        f"{fmt_ts(info['frames'], fps)} long  audio: {'yes' if info['audio'] else 'no'}")
    if info["vfr"]:
        log("WARNING: variable frame rate video. Convert it first:  python3 restore_video.py cfr VIDEO -o video_cfr.mkv")
    if abs(info["vrel"]) > 1e-4:
        log(f"note    : the video starts {info['vrel']:+.3f}s from the start of the file (handled automatically)")


def cmd_info(a):
    _, _, info = open_video(a)
    print_info(info)
    log("\nwhole video  =  --from 0 --to end")
    log("example     =  --from 10 --to 20   (minutes 10 ... 20)      or   --from 1:05:00 --to end")


# ==========================================================================
# Sub-chunks of a part (so a part can be continued after a disconnect)
# ==========================================================================
def sub_paths(pdir, i):
    return pdir / f"sub_{i:04d}.mp4", pdir / f"sub_{i:04d}.json"


def quick_frames(path):
    """Number of frames of a finished mp4 (header first, packets as fallback). -1 if the file is damaged."""
    try:
        j = json.loads(_ffprobe(["-select_streams", "v:0", "-show_entries", "stream=nb_frames", "-of", "json", str(path)]))
        nb = j["streams"][0].get("nb_frames")
        if str(nb).isdigit() and int(nb) > 0:
            return int(nb)
        return count_frames(path)
    except Exception:  # noqa: BLE001
        return -1


def read_sub(pdir, i, s, e):
    """The finished piece i, or None. A piece only counts if its file really has the right number of frames."""
    mp4, js = sub_paths(pdir, i)
    if not mp4.exists() or not js.exists():
        return None
    try:
        d = json.loads(js.read_text())
    except Exception:  # noqa: BLE001
        return None
    if not (d.get("complete") and d.get("start") == s and d.get("end") == e):
        return None
    got = quick_frames(mp4)
    if got != e - s:
        log(f"   piece {i + 1}: the saved file is damaged ({got} frames instead of {e - s}); it will be made again")
        return None
    return d


def check_part_plan(pdir, info, a, start, end, chunk_frames):
    new = {"frames": info["frames"], "fps": fps_str(info["fps"]), "w": info["w"], "h": info["h"],
           "start": start, "end": end, "chunk_frames": chunk_frames, "settings": _settings_for_hash(a)}
    p = pdir / "plan.json"
    if not p.exists():
        p.write_text(json.dumps(new, indent=1))
        return
    old = json.loads(p.read_text())
    diff = [k for k in new if old.get(k) != new[k]]
    if diff and not any(pdir.glob("sub_*.json")):
        # nothing of this range was finished yet -> simply start it again with the new settings
        log("note: this range was started earlier with other settings, but no piece was finished; starting it with the current settings")
        for f in pdir.glob("sub_*"):
            f.unlink(missing_ok=True)
        p.write_text(json.dumps(new, indent=1))
        return
    if diff:
        det = "\n".join(f"   {k}: earlier {old.get(k)!r}, now {new[k]!r}" for k in diff)
        sys.exit("ERROR: this range was already started with different settings or a different video:\n" + det
                 + "\n   Use the same settings, or add --redo to start this range again from zero.")


def build_part(a, info, src, workdir, pdir, subs, start, end, name, parts_dir):
    """Join the sub-chunks, add the exact slice of the original audio, write tags, verify, publish."""
    fps, n = info["fps"], end - start
    lst = workdir / f"{name}_concat.txt"
    with open(lst, "w") as f:
        for i, (s, e) in enumerate(subs):
            p = str(sub_paths(pdir, i)[0].resolve()).replace("'", "'\\''")
            dur = float(Fraction(e - s) / fps)
            f.write(f"file '{p}'\nduration {dur:.6f}\n")
    local = workdir / f"{name}.mp4"
    comment = f"{PART_TAG};start={start};end={end};total={info['frames']};fps={fps_str(fps)};settings={settings_hash(a)}"
    dur_part = float(Fraction(n) / fps)
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", str(lst)]
    maps, codec = ["-map", "0:v:0"], ["-c:v", "copy"]
    if info["audio"]:
        t0 = max(0.0, info["vrel"] + float(Fraction(start) / fps))
        cmd += ["-ss", f"{t0:.6f}", "-t", f"{dur_part:.6f}", "-i", str(src)]
        maps += ["-map", "1:a:0"]
        codec += ["-c:a", "aac", "-b:a", "256k"]
    cmd += maps + codec + ["-metadata", f"comment={comment}", "-movflags", "+faststart", str(local)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("could not build the part: " + r.stderr[-800:])
    got = count_frames(local)
    if got != n:
        raise RuntimeError(f"the part has {got} frames, expected {n}")
    if info["audio"]:
        vd, ad = stream_duration(local, "v:0"), stream_duration(local, "a:0")
        if vd and ad and abs(vd - ad) > 0.1:
            log(f"   note: audio and video of this part differ by {ad - vd:+.3f}s (the final join uses the original audio anyway)")
    parts_dir.mkdir(parents=True, exist_ok=True)
    dst = parts_dir / f"{name}.mp4"
    tmp = dst.with_suffix(".part")
    shutil.copyfile(local, tmp)
    if tmp.stat().st_size != local.stat().st_size:
        raise RuntimeError("copy to the output folder is incomplete (Drive problem?)")
    os.replace(tmp, dst)
    local.unlink(missing_ok=True)
    return dst, got


# ==========================================================================
# Where did the work stop?  finished parts, unfinished ranges, who is working now
# ==========================================================================
RANGE_NAME = re.compile(r"part_f(\d+)-f(\d+)")
LOCK_FILE = "lock.json"
HOST = socket.gethostname()


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except Exception:  # noqa: BLE001
        return True
    return True


def read_lock(pdir):
    try:
        return json.loads((Path(pdir) / LOCK_FILE).read_text())
    except Exception:  # noqa: BLE001
        return None


def lock_state(lk, active_seconds, now=None):
    """'none' (no lock) | 'self' | 'active' (somebody is working on it right now) | 'stale' (abandoned)."""
    if not lk:
        return "none"
    now = time.time() if now is None else now
    host, _, pid = str(lk.get("owner", "")).rpartition(":")
    if host == HOST and pid.isdigit():
        if int(pid) == os.getpid():
            return "self"
        if not _pid_alive(int(pid)):
            return "stale"
    return "active" if now - float(lk.get("heartbeat", 0)) < active_seconds else "stale"


class RangeLock:
    """Marks a range as 'being processed' and refreshes a heartbeat every 30 s. Another session (another person
    on a shared Drive folder) then does not start the same range, and a range whose heartbeat stopped is
    recognised as abandoned and can be continued.  If two sessions start the same range at the same moment
    (Drive shows changes made by other sessions with a delay), the one that started LATER backs off."""

    def __init__(self, pdir, start, end):
        self.path = Path(pdir) / LOCK_FILE
        self.start, self.end, self.t0 = start, end, time.time()
        self.owner = f"{HOST}:{os.getpid()}"
        self.ev, self.th = threading.Event(), None

    def other(self):
        """Owner of a fresh lock in OUR lock file that has the right to the range (started earlier), else None."""
        cur = read_lock(self.path.parent)
        if cur and cur.get("owner") != self.owner and lock_state(cur, 90) == "active":
            if (float(cur.get("started", 0)), str(cur["owner"])) < (self.t0, self.owner):
                return cur["owner"]
        return None

    def write(self):
        try:
            if not self.path.parent.exists() or self.other():
                return
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"owner": self.owner, "heartbeat": time.time(),
                                       "started": self.t0, "start": self.start, "end": self.end}))
            os.replace(tmp, self.path)
        except Exception:  # noqa: BLE001
            pass

    def _beat(self):
        while not self.ev.wait(30):
            self.write()

    def __enter__(self):
        self.write()
        self.th = threading.Thread(target=self._beat, daemon=True)
        self.th.start()
        return self

    def __exit__(self, *exc):
        self.ev.set()
        if self.th:
            self.th.join(timeout=5)
        try:
            cur = read_lock(self.path.parent)
            if not cur or cur.get("owner") == self.owner:
                self.path.unlink()
        except Exception:  # noqa: BLE001
            pass
        return False


def rival(lock, out, info, a, name):
    """A session that has the older claim on (part of) our range, or None.  Called a little after the start and after every piece."""
    o = lock.other()
    if o:
        return f"{o} (same range)"
    for r in scan_state(out, info, a)["inprog"]:
        if r["name"] == name or r["lock"] != "active" or not (r["start"] < lock.end and lock.start < r["end"]):
            continue
        if (float(r.get("started") or 0), str(r["owner"])) < (lock.t0, lock.owner):
            return f"{r['owner']} ({fmt_ts(r['start'], info['fps'])} - {fmt_ts(r['end'], info['fps'])})"
    return None


def scan_state(out, info, a, now=None):
    """Looks into the output folder: finished parts and unfinished ranges (with progress and lock state)."""
    now = time.time() if now is None else now
    parts_dir, work_dir = Path(out) / "parts", Path(out) / "work"
    active_s = float(a.lock_minutes) * 60
    finished = []
    if parts_dir.exists():
        for f in sorted(parts_dir.glob("part_f*-f*.mp4")):
            m = re.fullmatch(r"part_f(\d+)-f(\d+)\.mp4", f.name)
            if m and int(m.group(2)) > int(m.group(1)):
                h = None
                try:
                    h = json.loads(f.with_suffix(".json").read_text()).get("settings_hash")
                except Exception:  # noqa: BLE001
                    pass
                finished.append({"start": int(m.group(1)), "end": int(m.group(2)), "name": f.stem, "hash": h})
    fin_names = {x["name"] for x in finished}
    inprog = []
    if work_dir.exists():
        for d in sorted(work_dir.iterdir()):
            m = RANGE_NAME.fullmatch(d.name)
            if not (d.is_dir() and m) or d.name in fin_names:
                continue
            s, e = int(m.group(1)), int(m.group(2))
            plan = None
            try:
                plan = json.loads((d / "plan.json").read_text())
            except Exception:  # noqa: BLE001
                pass
            cf = int(plan["chunk_frames"]) if plan and plan.get("chunk_frames") else 0
            subs = [(x, min(x + cf, e)) for x in range(s, e, cf)] if cf else []
            done = 0
            for i, (x, y) in enumerate(subs):
                mp4, js = sub_paths(d, i)
                try:
                    j = json.loads(js.read_text())
                    if j.get("complete") and j.get("start") == x and j.get("end") == y and mp4.exists():
                        done += 1
                except Exception:  # noqa: BLE001
                    pass
            lk = read_lock(d)
            plan_ok = bool(plan) and plan.get("start") == s and plan.get("end") == e
            same_video = plan_ok and plan.get("frames") == info["frames"] and plan.get("fps") == fps_str(info["fps"]) \
                and plan.get("w") == info["w"] and plan.get("h") == info["h"]
            inprog.append({
                "name": d.name, "start": s, "end": e, "pieces": len(subs), "done": done, "plan_ok": plan_ok,
                "same_video": same_video, "settings_ok": bool(plan_ok and plan.get("settings") == _settings_for_hash(a)),
                "chunk_frames": cf, "lock": lock_state(lk, active_s, now),
                "age": (now - float(lk["heartbeat"])) if lk and "heartbeat" in lk else None,
                "owner": (lk or {}).get("owner"), "started": (lk or {}).get("started"),
            })
    return {"finished": finished, "inprog": inprog}


def _overlap(a_, b_):
    return a_[0] < b_[1] and b_[0] < a_[1]


def _merge(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def _gaps(claimed, total):
    gaps, cur = [], 0
    for s, e in _merge(claimed):
        if s > cur:
            gaps.append((cur, s))
        cur = max(cur, e)
    if cur < total:
        gaps.append((cur, total))
    return gaps


def _auto_end(start, limit, auto_frames):
    """End of a new range: auto_frames long, never beyond `limit`; a small remainder is added instead of leaving a tiny part."""
    end = min(start + auto_frames, limit)
    if 0 < limit - end < 0.15 * auto_frames:
        end = limit
    return end


def plan_next(info, st, auto_frames):
    """What should the next run do?  action: resume | new | wait | done."""
    fps, total = info["fps"], info["frames"]
    fin = [(x["start"], x["end"]) for x in st["finished"]]
    act = [(r["start"], r["end"]) for r in st["inprog"] if r["lock"] in ("active", "self")]
    resum = []
    for r in sorted(st["inprog"], key=lambda r: r["start"]):
        rg = (r["start"], r["end"])
        if r["lock"] in ("active", "self") or not r["plan_ok"] or any(_overlap(rg, q) for q in fin + act):
            continue
        if any(_overlap(rg, (q["start"], q["end"])) for q in resum):
            continue
        resum.append(r)
    if resum:
        r = resum[0]
        txt = (f"continue the unfinished range {fmt_ts(r['start'], fps)} - {fmt_ts(r['end'], fps)} "
               f"({r['done']} of {r['pieces']} pieces are already done)")
        return {"action": "resume", "start": r["start"], "end": r["end"], "gap_end": r["end"], "text": txt, "rec": r}
    gaps = _gaps(fin + act, total)
    if gaps:
        gs, ge = gaps[0]
        end = _auto_end(gs, ge, auto_frames)
        txt = f"start a new range {fmt_ts(gs, fps)} - {fmt_ts(end, fps)}"
        return {"action": "new", "start": gs, "end": end, "gap_end": ge, "text": txt}
    if act:
        return {"action": "wait", "text": "every remaining range is being processed by another session right now; "
                                          "nothing for this session to start. Check again later."}
    return {"action": "done", "text": "everything is finished - all frames are covered. Now join the parts (join_parts.py)."}


def describe_state(info, st, plan, a):
    fps, total = info["fps"], info["frames"]
    h = settings_hash(a)
    fin = sorted(st["finished"], key=lambda x: x["start"])
    covered = sum(e - s for s, e in _merge([[x["start"], x["end"]] for x in fin]))
    log(f"\nvideo: {total} frames ({fmt_ts(total, fps)});  finished: {covered} frames = {100.0 * covered / max(total, 1):.1f}%")
    log(f"FINISHED PARTS ({len(fin)}):" + ("  none" if not fin else ""))
    for x in fin:
        warn = "" if not x["hash"] or x["hash"] == h else f"   <-- made with DIFFERENT settings ({x['hash']}, now {h})"
        log(f"   {fmt_ts(x['start'], fps)} - {fmt_ts(x['end'], fps)}   ({x['end'] - x['start']} frames){warn}")
    finished_rg = [(x["start"], x["end"]) for x in fin]
    if st["inprog"]:
        log("UNFINISHED / RUNNING:")
    for r in sorted(st["inprog"], key=lambda r: r["start"]):
        rg = (r["start"], r["end"])
        if r["lock"] in ("active", "self"):
            state = f"RUNNING NOW by {r['owner']} (last sign of life {r['age'] / 60:.0f} min ago)"
        elif any(_overlap(rg, q) for q in finished_rg):
            state = "obsolete (frames are already finished by another part) - the work folder can be deleted"
        elif not r["plan_ok"]:
            state = "no plan file - nothing usable"
        else:
            state = "stopped, can be continued" + ("" if r["settings_ok"] else "   <-- different settings than now!")
            if not r["same_video"]:
                state += "   <-- other video!"
        log(f"   {fmt_ts(r['start'], fps)} - {fmt_ts(r['end'], fps)}   {r['done']}/{r['pieces']} pieces   {state}")
    claimed = finished_rg + [(r["start"], r["end"]) for r in st["inprog"]
                             if r["lock"] in ("active", "self") or (r["plan_ok"] and not any(_overlap((r["start"], r["end"]), q) for q in finished_rg))]
    gaps = _gaps(claimed, total)
    log("NOT STARTED: " + ("none" if not gaps else ", ".join(f"{fmt_ts(g0, fps)} - {fmt_ts(g1, fps)}" for g0, g1 in gaps)))
    log("NEXT: " + plan["text"])


def is_auto(x):
    return str(x).strip().lower() in ("", "auto", "a")


def decide_range(a, info, st):
    """-> (start, end, mode) or None when there is nothing to do.  Handles 'auto' (continue where the work stopped)."""
    fps, total = info["fps"], info["frames"]
    auto_frames = max(1, int(round(float(a.auto_minutes) * 60 * float(fps))))
    if is_auto(a.t_from):
        nxt = plan_next(info, st, auto_frames)
        log("AUTO: " + nxt["text"])
        if nxt["action"] in ("done", "wait"):
            return None
        if nxt["action"] == "resume":
            if not is_auto(a.t_to):
                log("note: --to is ignored; an unfinished range is continued exactly as it was planned")
            return nxt["start"], nxt["end"], "resume"
        start, end = nxt["start"], nxt["end"]
        if not is_auto(a.t_to):
            try:
                f1 = parse_point(a.t_to, fps)
            except ValueError as e:
                sys.exit("ERROR: " + str(e))
            want = total if f1 is None else f1
            end = min(want, nxt["gap_end"])
            if end < want:
                log(f"note: --to was shortened to {fmt_ts(end, fps)} because the frames after it are already taken")
            if end <= start:
                sys.exit(f"ERROR: --to must be after {fmt_ts(start, fps)} (where the automatic mode starts)")
        return start, end, "new"
    try:
        f0 = parse_point(a.t_from, fps)
        f1 = None if is_auto(a.t_to) else parse_point(a.t_to, fps)
    except ValueError as e:
        sys.exit("ERROR: " + str(e))
    start = 0 if f0 is None else f0
    if start >= total:
        sys.exit(f"ERROR: --from {a.t_from} is after the end of the video ({fmt_ts(total, fps)}).")
    if is_auto(a.t_to):
        claimed = [(x["start"], x["end"]) for x in st["finished"]] + \
                  [(r["start"], r["end"]) for r in st["inprog"] if r["lock"] in ("active", "self")]
        nxt_start = min([s for s, e in claimed if s > start] + [total])
        end = _auto_end(start, nxt_start, auto_frames)
        log(f"AUTO: --to chosen as {fmt_ts(end, fps)} ({a.auto_minutes:g} minutes, or up to the next taken range)")
    else:
        end = total if f1 is None else f1
        if end > total:
            log(f"NOTE: --to {a.t_to} is after the end of the video; using the end ({fmt_ts(total, fps)}).")
            end = total
    if end <= start:
        sys.exit("ERROR: --to must be after --from.")
    return start, end, "explicit"


def cmd_status(a):
    out = Path(a.output).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    a.local_copy = False
    _, _, info = open_video(a)
    print_info(info)
    fps = info["fps"]
    st = scan_state(out, info, a)
    auto_frames = max(1, int(round(float(a.auto_minutes) * 60 * float(fps))))
    plan = plan_next(info, st, auto_frames)
    describe_state(info, st, plan, a)
    if a.json_out:
        cover = _merge([[x["start"], x["end"]] for x in st["finished"]])
        res = {"action": plan["action"], "text": plan["text"],
               "from": f"f{plan['start']}" if "start" in plan else None,
               "to": f"f{plan['end']}" if "end" in plan else None,
               "total": info["frames"], "finished_frames": sum(e - s for s, e in cover)}
        Path(a.json_out).write_text(json.dumps(res))


# ==========================================================================
# The part command
# ==========================================================================
def cmd_part(a):
    out = Path(a.output).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    workdir, src, info = open_video(a)
    print_info(info)
    refuse_vfr(info, a)
    fps = info["fps"]
    st = scan_state(out, info, a)
    h_now = settings_hash(a)
    odd = [x for x in st["finished"] if x["hash"] and x["hash"] != h_now]
    if odd:
        log(f"WARNING: {len(odd)} finished part(s) in this folder were made with DIFFERENT settings than now "
            f"(e.g. {odd[0]['name']}: {odd[0]['hash']}, now {h_now}). The join will refuse such a mix.")
    decided = decide_range(a, info, st)
    if decided is None:
        return
    start, end, mode = decided
    n = end - start
    name = f"part_f{start:08d}-f{end:08d}"
    parts_dir = out / "parts"
    final = parts_dir / f"{name}.mp4"
    log(f"\nPART: {fmt_ts(start, fps)} - {fmt_ts(end, fps)}   frames {start} ... {end - 1}   ({n} frames)")
    log(f"settings fingerprint: {h_now}   (must be the same in every session)")
    pdir = out / "work" / name
    if a.redo:
        shutil.rmtree(pdir, ignore_errors=True)
        final.unlink(missing_ok=True)
        st = scan_state(out, info, a)
    if final.exists():
        side = parts_dir / f"{name}.json"
        try:
            old_hash = json.loads(side.read_text()).get("settings_hash")
        except Exception:  # noqa: BLE001
            old_hash = None
        if old_hash and old_hash != h_now:
            log(f"WARNING: this part was made with DIFFERENT settings (fingerprint {old_hash}, now {h_now}).")
        log(f"already finished: {final}\n(use --redo to make it again)")
        return
    # a range that overlaps a finished part is a mistake (two parts must never share frames)
    for x in st["finished"]:
        if x["start"] < end and start < x["end"]:
            sys.exit(f"ERROR: this range overlaps the finished part {x['name']}.mp4 "
                     f"({fmt_ts(x['start'], fps)} - {fmt_ts(x['end'], fps)}).\n"
                     "   Two parts must not share frames. Choose a range that starts where the other ends "
                     "(or leave From empty = automatic), or delete that part file first.")
    # another session is working on (part of) this range right now
    for r in st["inprog"]:
        if r["lock"] == "active" and r["start"] < end and start < r["end"] and not a.ignore_lock:
            sys.exit(f"ERROR: another session is working on {fmt_ts(r['start'], fps)} - {fmt_ts(r['end'], fps)} right now "
                     f"({r['owner']}, last sign of life {r['age'] / 60:.0f} min ago).\n"
                     "   Take another range (From empty = automatic). If you are sure that session is dead, add --ignore-lock "
                     f"or wait {a.lock_minutes:g} minutes.")
    # the plan of an earlier run of exactly this range decides the piece size (so a resume is always consistent)
    chunk_frames = max(1, int(round(a.chunk_seconds * float(fps))))
    try:
        old_plan = json.loads((pdir / "plan.json").read_text())
        if old_plan.get("chunk_frames"):
            chunk_frames = int(old_plan["chunk_frames"])
    except Exception:  # noqa: BLE001
        pass
    subs = [(s, min(s + chunk_frames, end)) for s in range(start, end, chunk_frames)]
    pdir.mkdir(parents=True, exist_ok=True)
    check_part_plan(pdir, info, a, start, end, chunk_frames)
    with RangeLock(pdir, start, end) as lock:
        if a.settle_seconds > 0:
            log(f"claiming the range, waiting {a.settle_seconds:g}s to see whether another session claimed it at the same moment ...")
            time.sleep(a.settle_seconds)
        who = rival(lock, out, info, a, name)
        if who:
            sys.exit(f"BACKING OFF: {who} claimed this range before us. Nothing was changed.\n"
                     "   Run again (From empty = automatic) to get another range.")
        todo = [i for i, (s, e) in enumerate(subs) if read_sub(pdir, i, s, e) is None]
        log(f"{len(subs)} pieces of about {chunk_frames / float(fps):g}s, {len(subs) - len(todo)} already done, {len(todo)} to do"
            + (f"   -> continuing at piece {todo[0] + 1}" if todo and len(todo) < len(subs) else ""))
        backend = VideoBackend(a.device, Path(a.models_dir).expanduser(), a.threads)
        proc = Processor(a, backend)
        if todo:
            preflight(a, backend, proc)
        t_session, last = time.time(), None
        for n_done, i in enumerate(todo):
            if a.stop_after_minutes and last is not None and (time.time() - t_session) + last > a.stop_after_minutes * 60:
                log(f"\nstopping: the next piece would not finish inside {a.stop_after_minutes:g} minutes.\n"
                    "Run again (From empty = automatic): the finished pieces are kept and this range is continued.")
                return
            s, e = subs[i]
            log(f"\n== piece {i + 1}/{len(subs)}  ({fmt_ts(s, fps)} - {fmt_ts(e, fps)}, {e - s} frames)")
            local = workdir / f"{name}_sub_{i:04d}.mp4"
            t0 = time.time()
            try:
                if a.custom_cmd:
                    stats = run_custom(a, info, src, s, e, local, workdir)
                else:
                    proc.ab = proc.prev_g = None
                    stats = process_range(a, info, src, proc, s, e, local, label=f"piece {i + 1}")
                if stats["frames"] != e - s:
                    raise RuntimeError(f"wrong frame count: {stats['frames']} instead of {e - s}")
                mp4, js = sub_paths(pdir, i)
                part_tmp = mp4.with_suffix(".tmp")
                shutil.copyfile(local, part_tmp)
                if part_tmp.stat().st_size != local.stat().st_size:
                    raise RuntimeError("copy to the output folder is incomplete (Drive problem?)")
                os.replace(part_tmp, mp4)
                js.write_text(json.dumps(dict(stats, start=s, end=e, complete=True), indent=1))
                local.unlink(missing_ok=True)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                sys.exit(f"ERROR in piece {i + 1}. Stopped. Finished pieces are kept: run again (From empty = automatic) to continue.")
            last = time.time() - t0
            who = rival(lock, out, info, a, name)
            if who:
                sys.exit(f"BACKING OFF: {who} has an older claim on this range. The pieces made so far are kept.\n"
                         "   Run again (From empty = automatic) to get another range.")
            extra = ""
            if stats.get("chroma") is not None:
                extra = f"  color strength {stats['chroma']}"
                if stats["chroma"] < 2:
                    extra += "  <-- WARNING: almost no color. Check the colorizer!"
            if a.descratch:
                extra += f"  scratch pixels fixed {stats['scratch_px']}"
            if a.colorize:
                extra += f"  scene cuts {stats['cuts']}"
            log(f"   done in {last / 60:.1f} min ({stats['fps']:.2f} fps){extra}")
            left = len(todo) - n_done - 1
            if left:
                log(f"   about {left * last / 60:.0f} min left for this part")
        log("\njoining the pieces, adding the audio ...")
        try:
            dst, got = build_part(a, info, src, workdir, pdir, subs, start, end, name, parts_dir)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            sys.exit("ERROR while building the part. The pieces are kept; run again to continue.")
        (parts_dir / f"{name}.json").write_text(json.dumps(
            {"start": start, "end": end, "frames": got, "total": info["frames"], "fps": fps_str(fps),
             "settings": _settings_for_hash(a), "settings_hash": h_now}, indent=1))
        if not a.keep_chunks:
            shutil.rmtree(pdir, ignore_errors=True)
    log(f"\nPART DONE: {dst}   (settings fingerprint {h_now})")
    log(f"   {fmt_ts(start, fps)} - {fmt_ts(end, fps)}   {got} frames   audio: {'yes' if info['audio'] else 'no'}")
    try:
        nxt = plan_next(info, scan_state(out, info, a), max(1, int(round(float(a.auto_minutes) * 60 * float(fps)))))
        log("NEXT: " + nxt["text"])
    except Exception:  # noqa: BLE001
        pass
    log("   When all parts exist (from all sessions, in one folder):")
    log("   python3 join_parts.py <folder with all parts> --audio-from <original video> -o final.mp4")


def cmd_test(a):
    out = Path(a.output).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    workdir, src, info = open_video(a)
    print_info(info)
    fps = info["fps"]
    try:
        t0 = parse_time(a.at_minute)
    except ValueError as e:
        sys.exit("ERROR: " + str(e))
    start = min(max(0, time_to_frame(t0 or 0, fps)), max(0, info["frames"] - 1))
    end = min(info["frames"], start + max(2, int(round(a.seconds * float(fps)))))
    backend = VideoBackend(a.device, Path(a.models_dir).expanduser(), a.threads)
    proc = Processor(a, backend)
    preflight(a, backend, proc)
    prev_dir = out / "previews"
    prev_dir.mkdir(exist_ok=True)
    tag = "at" + re.sub(r"[^0-9a-z.]+", "-", str(a.at_minute).strip().lower().translate(_DIGITS)) + "min"
    local = workdir / f"preview_{tag}.mp4"
    n = end - start
    log(f"\ntest slice: frames {start}-{end - 1} ({n} frames, {fmt_ts(start, fps)})")
    samples = {}
    if a.custom_cmd:
        stats = run_custom(a, info, src, start, end, local, workdir)
    else:
        stats = process_range(a, info, src, proc, start, end, local, label="test",
                              samples=samples, sample_at=(0, n // 2, n - 1))
    shutil.copyfile(local, prev_dir / f"preview_{tag}.mp4")
    for off, (before, after, mask) in samples.items():
        base = prev_dir / f"{tag}_{off:05d}"
        cv2.imwrite(str(base) + "_before.png", cv2.cvtColor(before, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(base) + "_after.png", cv2.cvtColor(after, cv2.COLOR_RGB2BGR))
        if mask is not None:
            ov = before.copy()
            ov[mask] = (255, 0, 0)
            cv2.imwrite(str(base) + "_scratches_red.png", cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))
    spf = stats["emit_seconds"] / max(stats["frames"], 1)
    log(f"\nresult : {stats['fps']:.2f} frames/second")
    if stats.get("chroma") is not None:
        log(f"         color strength {stats['chroma']} (0 = gray)" + ("   <-- WARNING: almost no color!" if stats["chroma"] < 2 else ""))
    if a.descratch:
        log(f"         scratch pixels fixed in this slice: {stats['scratch_px']} (see *_scratches_red.png in the previews folder)")
    log(f"estimate: 1 minute of video ~ {60 * float(fps) * spf / 60:.1f} min of work,  the whole video ~ {info['frames'] * spf / 3600:.1f} h")
    log(f"          in a 2.5 h session you can do about {150 / max(60 * float(fps) * spf / 60, 1e-6):.0f} minutes of video")
    log(f"preview saved in: {prev_dir}")


# ==========================================================================
# CLI
# ==========================================================================
def build_parser():
    p = argparse.ArgumentParser(description="Restore a long old video in independent parts.",
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    base = argparse.ArgumentParser(add_help=False)
    base.add_argument("video", help="the original video file")
    base.add_argument("-o", "--output", required=True, help="output folder of THIS session/computer")
    base.add_argument("--work-dir", help="local temp folder (default /content/work on Colab)")
    base.add_argument("--local-copy", action="store_true", help="copy the video to local disk first (faster seeking on Drive)")

    proc = argparse.ArgumentParser(add_help=False)
    proc.add_argument("--descratch", action="store_true", help="remove thin vertical scratches/dust that appear in ONE frame (see the test command preview)")
    proc.add_argument("--scratch-width", type=int, default=3, help="max scratch width in px")
    proc.add_argument("--scratch-len", type=int, default=25, help="min scratch height in px")
    proc.add_argument("--scratch-thr", type=int, default=20, help="contrast threshold (higher = fewer pixels touched)")
    proc.add_argument("--colorize", action="store_true", help="colorize with DDColor (brightness of the original is kept)")
    proc.add_argument("--color-model", choices=COLOR_MODELS, default="tiny",
                      help="DDColor model: tiny (fast) | modelscope (best general quality) | artistic | paper  (large ones: 912 MB, slower)")
    proc.add_argument("--color-smooth", type=float, default=0.8, help="0 = no smoothing, 0.8 = stable colors over time")
    proc.add_argument("--color-strength", type=float, default=1.0, help="0 = gray, 1 = full color")
    proc.add_argument("--cut-threshold", type=float, default=25.0, help="scene-cut sensitivity for color reset (lower = more cuts)")
    proc.add_argument("--scale", type=int, choices=[1, 2, 4], default=2, help="upscale factor (1 = none)")
    proc.add_argument("--sr-blend", type=float, default=0.6, help="1 = pure AI upscale, lower = mix with plain resize")
    proc.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True, help="half precision upscaler on GPU")
    proc.add_argument("--tile", type=int, default=-1, help="upscaler tile size, -1 = automatic, 0 = whole frame")
    proc.add_argument("--preroll", type=int, default=24, help="frames before a piece used to warm up colors/scratch context")
    proc.add_argument("--crf", type=int, default=16, help="video quality (lower = better, bigger)")
    proc.add_argument("--preset", default="veryfast", help="x264 speed preset")
    proc.add_argument("--custom-cmd", help='your own tool for each piece, e.g. "python tool.py -i {input} -o {output}" '
                      '({input} {output} {workdir} are filled in; write {{ }} for literal braces). It must keep the frame count.')
    proc.add_argument("--device", default="auto", help="auto, cpu, cuda")
    proc.add_argument("--threads", type=int, default=None)
    proc.add_argument("--models-dir", default=str(rp.DEFAULT_MODELS_DIR))
    proc.add_argument("--allow-cpu", action="store_true", help="allow running without a GPU (very slow)")

    sub.add_parser("info", parents=[base], help="video info").set_defaults(func=cmd_info)

    c = sub.add_parser("cfr", help="make a constant-frame-rate copy (only if the video needs it)")
    c.add_argument("video")
    c.add_argument("-o", "--output", required=True, help="the new file, e.g. video_cfr.mkv")
    c.set_defaults(func=cmd_cfr)

    t = sub.add_parser("test", parents=[base, proc], help="process a short slice: speed + pictures")
    t.add_argument("--at-minute", default="1", help="where to test (time format like --from)")
    t.add_argument("--seconds", type=float, default=4.0)
    t.set_defaults(func=cmd_test)

    auto = argparse.ArgumentParser(add_help=False)
    auto.add_argument("--auto-minutes", type=float, default=20.0, help="length of a new range chosen automatically (minutes of video)")
    auto.add_argument("--lock-minutes", type=float, default=15.0,
                      help="a range whose owner showed no sign of life for this long counts as abandoned")

    s_ = sub.add_parser("status", parents=[base, proc, auto], help="show what is finished / unfinished and what comes next")
    s_.add_argument("--json-out", help="write the suggestion (action, from, to) as JSON to this file")
    s_.set_defaults(func=cmd_status)

    r = sub.add_parser("part", parents=[base, proc, auto], help="process one range into a finished part with audio")
    r.add_argument("--from", dest="t_from", default="auto",
                   help="start: 10 (minutes), 10:30, 1:05:00, f17982 (frame) or auto = continue where the work stopped (default)")
    r.add_argument("--to", dest="t_to", default="auto",
                   help="end (not included): 20, 20:30, 1:25:00, end or auto = --auto-minutes later (default)")
    r.add_argument("--settle-seconds", type=float, default=30.0,
                   help="after claiming a range wait this long and check that no other session claimed it at the same moment")
    r.add_argument("--ignore-lock", action="store_true", help="work on a range even if it looks like another session is running it")
    r.add_argument("--chunk-seconds", type=float, default=60.0, help="size of the pieces inside a part (for resuming)")
    r.add_argument("--stop-after-minutes", type=float, default=0.0, help="do not start a piece that would not finish in this time")
    r.add_argument("--redo", action="store_true", help="delete earlier work on this range and start again")
    r.add_argument("--keep-chunks", action="store_true", help="keep the temporary pieces after the part is finished")
    r.set_defaults(func=cmd_part)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    for k, v in (("color_model", "tiny"), ("custom_cmd", None), ("allow_cpu", False), ("descratch", False), ("colorize", False), ("scale", 1),
                 ("color_smooth", 0.8), ("color_strength", 1.0), ("cut_threshold", 25.0), ("scratch_width", 3),
                 ("scratch_len", 25), ("scratch_thr", 20), ("sr_blend", 0.6), ("crf", 16), ("preset", "veryfast"),
                 ("preroll", 24), ("tile", -1), ("fp16", True)):
        if not hasattr(a, k):
            setattr(a, k, v)
    a.func(a)


if __name__ == "__main__":
    main()
