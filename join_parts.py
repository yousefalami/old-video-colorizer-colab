#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
join_parts.py  -  Join the parts made by restore_video.py (from any number of sessions / computers)
into ONE video, with the audio of the ORIGINAL video, in sync.

Needs only Python 3 and ffmpeg (nothing else to install).

  python3 join_parts.py ./all_parts --audio-from original.mp4 -o final.mp4
  python3 join_parts.py ./all_parts --check                       # only check, do not join

What it checks BEFORE joining (and refuses to join if something is wrong):
  * every part has exactly the number of frames its name/tags say
  * no gap (a missing range is printed together with the exact command to make it)
  * no overlap and no duplicate with different settings
  * all parts have the same size / frame rate / codec, and were made with the same settings
  * (if --audio-from is given) the original video is the one the parts were made from

Why the sound stays in sync:
  * the video is joined WITHOUT re-encoding (-c copy) from temporary video-only copies of the parts, each part
    is placed at exactly  frames / fps  after the previous one, so the video length is exact;
  * the audio is NOT taken from the parts. It is copied in one piece from the original file
    (same start offset as in the original), so it cannot drift and is not re-encoded.

After joining it checks again: frame count, constant frame spacing, video/audio length.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

TAG = "RESTORE_PART v1"
NAME_RE = re.compile(r"part_f(\d+)-f(\d+)")
MP4_AUDIO_COPY_OK = {"aac", "mp3", "ac3", "eac3", "opus", "alac", "mp2"}


def log(msg=""):
    print(msg, flush=True)


def die(msg):
    sys.exit("ERROR: " + msg)


# --------------------------------------------------------------------------
# ffprobe helpers
# --------------------------------------------------------------------------
def ffprobe_json(args):
    r = subprocess.run(["ffprobe", "-v", "error", "-of", "json"] + args, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip() or "ffprobe failed")
    return json.loads(r.stdout or "{}")


def need_tools():
    for t in ("ffmpeg", "ffprobe"):
        if shutil.which(t) is None:
            die(f"{t} is not installed. Mac: brew install ffmpeg   |   Windows: winget install ffmpeg   |   Linux: apt install ffmpeg")


def frac(s):
    try:
        f = Fraction(str(s))
        return f if f > 0 else None
    except Exception:  # noqa: BLE001
        return None


def num(s):
    try:
        return float(s)
    except Exception:  # noqa: BLE001
        return None


def count_video_frames(path):
    j = ffprobe_json(["-count_packets", "-select_streams", "v:0", "-show_entries", "stream=nb_read_packets", str(path)])
    return int(j["streams"][0]["nb_read_packets"])


def fmt_ts(frame, fps):
    s = float(Fraction(frame) / fps)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{sec:05.2f}"


def parse_tags(comment):
    if not comment or not comment.startswith(TAG):
        return None
    d = {}
    for item in comment.split(";")[1:]:
        if "=" in item:
            k, v = item.split("=", 1)
            d[k.strip()] = v.strip()
    try:
        return {"start": int(d["start"]), "end": int(d["end"]), "total": int(d["total"]),
                "fps": frac(d["fps"]), "settings": d.get("settings", "")}
    except Exception:  # noqa: BLE001
        return None


def read_part(path):
    j = ffprobe_json(["-select_streams", "v:0", "-show_entries",
                      "stream=codec_name,width,height,pix_fmt,r_frame_rate,profile:format_tags=comment", str(path)])
    if not j.get("streams"):
        raise RuntimeError("no video stream")
    s = j["streams"][0]
    tags = parse_tags((j.get("format", {}).get("tags") or {}).get("comment", ""))
    info = {"path": Path(path), "size": Path(path).stat().st_size, "mtime": Path(path).stat().st_mtime,
            "codec": s.get("codec_name"), "w": s.get("width"), "h": s.get("height"), "pix": s.get("pix_fmt"),
            "profile": s.get("profile"), "rfps": frac(s.get("r_frame_rate")), "tagged": tags is not None}
    if tags:
        info.update(tags)
    else:
        m = NAME_RE.search(Path(path).name)
        if not m:
            raise RuntimeError("no RESTORE_PART tag and the name does not look like part_f<start>-f<end>.mp4")
        info.update({"start": int(m.group(1)), "end": int(m.group(2)), "total": None, "fps": info["rfps"], "settings": ""})
    return info


def probe_original(path):
    j = ffprobe_json(["-show_entries",
                      "stream=index,codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration,start_time:format=duration,start_time",
                      str(path)])
    vs = [s for s in j.get("streams", []) if s.get("codec_type") == "video"]
    au = [s for s in j.get("streams", []) if s.get("codec_type") == "audio"]
    if not vs:
        die("the original file has no video stream")
    v, f = vs[0], j.get("format", {})
    fps = frac(v.get("r_frame_rate")) or frac(v.get("avg_frame_rate"))
    nb = int(v["nb_frames"]) if str(v.get("nb_frames", "")).isdigit() else 0
    if nb <= 0:
        nb = count_video_frames(path)
    vs0, cs = num(v.get("start_time")), num(f.get("start_time")) or 0.0
    vrel = (vs0 - cs) if vs0 is not None else 0.0
    if abs(vrel) < 1e-4:
        vrel = 0.0
    a_start = a_dur = None
    if au:
        a0 = num(au[0].get("start_time"))
        a_start = (a0 - cs) if a0 is not None else 0.0
        a_dur = num(au[0].get("duration"))
    return {"fps": fps, "frames": nb, "vrel": vrel, "audio": au, "w": v.get("width"), "h": v.get("height"),
            "a_start": a_start, "a_dur": a_dur}


# --------------------------------------------------------------------------
# collecting + checking
# --------------------------------------------------------------------------
def collect(folders):
    files = []
    for f in folders:
        p = Path(f).expanduser()
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            files += sorted(x for x in p.rglob("part_f*.mp4") if x.is_file())
        else:
            die(f"not found: {p}")
    seen, out = set(), []
    for f in files:
        r = f.resolve()
        if r not in seen:
            seen.add(r)
            out.append(f)
    return out


def missing_hint(s, e, fps, video_hint):
    return (f"   missing {fmt_ts(s, fps)} - {fmt_ts(e, fps)}   ({e - s} frames)\n"
            f"      make it with:  python3 restore_video.py part {video_hint} -o <out> --from f{s} --to f{e}  <same options as the other parts>")


def analyse(args):
    """Returns (parts_sorted, problems, warnings, total, fps, gap_notes)."""
    problems, warnings, gap_notes = [], [], []
    gaps = gap_notes if args.list else problems
    files = collect(args.folders)
    if not files:
        die("no part files (part_f*.mp4) found in the given folders")
    log(f"{len(files)} part file(s) found, checking each one ...")
    parts = []
    for i, f in enumerate(files, 1):
        try:
            p = read_part(f)
            p["frames_real"] = count_video_frames(f)
        except Exception as e:  # noqa: BLE001
            problems.append(f"cannot read {f.name}: {e}")
            continue
        if p["end"] <= p["start"]:
            problems.append(f"{f.name}: bad range in its tags ({p['start']} .. {p['end']})")
            continue
        if p["frames_real"] != p["end"] - p["start"]:
            problems.append(f"{f.name}: should have {p['end'] - p['start']} frames but has {p['frames_real']} "
                            "(damaged/incomplete copy? download or copy it again, or make it again with --redo)")
            continue
        if not p["tagged"]:
            warnings.append(f"{f.name}: has no tags (copied/re-exported?), range taken from its name")
        parts.append(p)
    if not parts:
        return [], problems, warnings, None, None, gap_notes

    # --- same video / format
    totals = {p["total"] for p in parts if p["total"] is not None}
    if len(totals) > 1:
        problems.append(f"the parts come from DIFFERENT videos (total frames {sorted(totals)})")
    total = next(iter(totals)) if totals else None
    fpss = {p["fps"] for p in parts if p["fps"]}
    if len(fpss) > 1:
        problems.append("the parts have different frame rates: " + ", ".join(str(float(x)) for x in fpss))
    fps = max(fpss, key=lambda x: sum(1 for p in parts if p["fps"] == x)) if fpss else None
    sig = {(p["codec"], p["w"], p["h"], p["pix"], p["profile"]) for p in parts}
    if len(sig) > 1:
        problems.append("the parts do not have the same format (size/codec): " + "; ".join(str(x) for x in sorted(sig, key=str))
                        + "\n   Use the same --scale (and the same options) for every part.")

    # --- duplicates
    groups = {}
    for p in parts:
        groups.setdefault((p["start"], p["end"]), []).append(p)
    uniq = []
    for key, lst in sorted(groups.items()):
        if len(lst) > 1:
            hs = {x["settings"] for x in lst}
            names = ", ".join(x["path"].name for x in lst)
            if len(hs) > 1 and not args.force:
                problems.append(f"the same range {key[0]}-{key[1]} exists {len(lst)} times with DIFFERENT settings: {names}\n"
                                "   keep only the one you want (or add --force to use the newest).")
                uniq.append(lst[0])
                continue
            lst.sort(key=lambda x: x["mtime"], reverse=True)
            warnings.append(f"the same range {key[0]}-{key[1]} exists {len(lst)} times ({names}); using the newest")
        uniq.append(lst[0] if len(lst) == 1 else sorted(lst, key=lambda x: x["mtime"], reverse=True)[0])
    parts = sorted(uniq, key=lambda p: p["start"])

    # --- settings
    hs = {p["settings"] for p in parts if p["settings"]}
    if len(hs) > 1:
        by = {}
        for p in parts:
            by.setdefault(p["settings"] or "?", []).append(p["path"].name)
        det = "\n".join(f"   settings {h}: {len(n)} part(s), e.g. {n[0]}" for h, n in by.items())
        msg = ("the parts were made with DIFFERENT processing options (e.g. one session without --colorize). "
               "The video would change look at the borders:\n" + det)
        (warnings if args.force else problems).append(msg + ("" if args.force else "\n   make those parts again with the same options, or add --force"))

    # --- coverage
    video_hint = args.audio_from or "<video>"
    cursor = 0 if not args.allow_partial else parts[0]["start"]
    first = parts[0]["start"]
    if first > 0 and not args.allow_partial and fps:
        gaps.append("the beginning is missing:\n" + missing_hint(0, first, fps, video_hint))
    for p in parts:
        if p["start"] > cursor and fps:
            gaps.append("a part is missing in the middle:\n" + missing_hint(cursor, p["start"], fps, video_hint))
        elif p["start"] < cursor:
            problems.append(f"{p['path'].name} OVERLAPS the part before it by {cursor - p['start']} frames "
                            f"(frames {p['start']}-{cursor - 1}). Two sessions did the same minutes. "
                            "Delete one of them and make the missing range again.")
        cursor = max(cursor, p["end"])
    if total is not None and cursor < total and not args.allow_partial and fps:
        gaps.append("the end is missing:\n" + missing_hint(cursor, total, fps, video_hint))
    if total is not None and cursor > total:
        problems.append(f"the parts go beyond the end of the video ({cursor} > {total})")
    return parts, problems, warnings, total, fps, gap_notes


def print_table(parts, fps):
    log("\n   #  from              to                frames   file")
    for i, p in enumerate(parts, 1):
        log(f"  {i:2d}  {fmt_ts(p['start'], fps):<16}  {fmt_ts(p['end'], fps):<16}  {p['end'] - p['start']:7d}  {p['path'].name}")


# --------------------------------------------------------------------------
# joining
# --------------------------------------------------------------------------
def pts_check(path, fps):
    """Largest deviation of the frame spacing from 1/fps (seconds)."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    ts = sorted(float(x) for x in r.stdout.split() if x.strip() not in ("", "N/A"))
    if len(ts) < 2:
        return 0.0, len(ts)
    step = float(1 / fps)
    return max(abs((b - a) - step) for a, b in zip(ts, ts[1:])), len(ts)


def stream_dur(path, sel):
    try:
        j = ffprobe_json(["-select_streams", sel, "-show_entries", "stream=duration", str(path)])
        return num(j["streams"][0].get("duration"))
    except Exception:  # noqa: BLE001
        return None


def start_times(path):
    j = ffprobe_json(["-show_entries", "stream=codec_type,start_time", str(path)])
    out = {}
    for st in j.get("streams", []):
        t = num(st.get("start_time"))
        if t is not None and st.get("codec_type") not in out:
            out[st["codec_type"]] = t
    return out


def join(args, parts, fps):
    out = Path(args.output).expanduser().resolve()
    n_total = sum(p["end"] - p["start"] for p in parts)
    start = parts[0]["start"]
    exp = float(Fraction(n_total) / fps)
    orig = None
    audio_codec = None
    if args.audio_from:
        orig = probe_original(args.audio_from)
        if orig["audio"]:
            audio_codec = orig["audio"][0].get("codec_name")

    # Temporary VIDEO-ONLY copies of the parts. Reason: the audio inside a part (AAC) starts a few
    # milliseconds "before" its video; if the concat step sees it, it shifts the whole video by
    # that amount against the original audio (a 23 ms error that we measured). Without audio in the
    # inputs the timeline is exact.
    base = Path(args.tmp_dir).expanduser().resolve() if args.tmp_dir else out.parent
    base.mkdir(parents=True, exist_ok=True)
    need = sum(p["size"] for p in parts)
    free = shutil.disk_usage(base).free
    if free < need * 2.2 + 3e8:
        die(f"not enough free disk space in {base}: about {need * 2.2 / 1e9:.1f} GB needed (temporary copies + result), "
            f"{free / 1e9:.1f} GB free. Use --tmp-dir <folder on a bigger disk> and/or -o <file on a bigger disk>.")
    tmpdir = Path(tempfile.mkdtemp(prefix=".join_tmp_", dir=base))
    tmp_out = out.with_name(out.name + ".tmp.mp4")
    try:
        log(f"\npreparing {len(parts)} video-only copies (fast, no re-encoding) ...")
        vparts = []
        for i, p in enumerate(parts, 1):
            v = tmpdir / f"v_{i:04d}.mp4"
            r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(p["path"]), "-map", "0:v:0",
                                "-c", "copy", "-an", "-sn", "-dn", "-map_metadata", "-1", str(v)],
                               capture_output=True, text=True)
            if r.returncode != 0:
                die(f"cannot read {p['path'].name}: {r.stderr[-500:]}")
            vparts.append(v)
        lst = tmpdir / "list.txt"
        with open(lst, "w") as f:
            for p, v in zip(parts, vparts):
                path = str(v).replace("'", "'\\''")
                dur = Fraction(p["end"] - p["start"]) / fps
                f.write(f"file '{path}'\nduration {float(dur):.9f}\n")
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", str(lst)]
        maps, codec = ["-map", "0:v:0"], ["-c:v", "copy"]
        audio_mode = "none"
        s_in = 0.0
        if orig and orig["audio"]:
            s_in = max(0.0, orig["vrel"] + float(Fraction(start) / fps))
            if s_in > 0:
                cmd += ["-ss", f"{s_in:.6f}"]
            cmd += ["-t", f"{exp:.6f}", "-i", str(args.audio_from)]
            maps += ["-map", "1:a"]
            if out.suffix.lower() in (".mkv", ".mka") or audio_codec in MP4_AUDIO_COPY_OK:
                codec += ["-c:a", "copy"]
                audio_mode = f"copy of the original {audio_codec} (not re-encoded)"
            else:
                codec += ["-c:a", "aac", "-b:a", "256k"]
                audio_mode = f"original {audio_codec} converted to aac 256k (the original format cannot go into mp4)"
        cmd += maps + codec + ["-map_metadata", "-1", "-metadata", "comment=joined by join_parts.py",
                               "-movflags", "+faststart", str(tmp_out)]
        log(f"joining {len(parts)} parts ({n_total} frames, {exp / 60:.1f} min) ... audio: {audio_mode}")
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            tmp_out.unlink(missing_ok=True)
            die("ffmpeg failed:\n" + r.stderr[-1500:])

        # ---- verify the result
        bad = []
        got = count_video_frames(tmp_out)
        if got != n_total:
            bad.append(f"frame count {got} instead of {n_total}")
        dev, _ = pts_check(tmp_out, fps)
        vd, ad = stream_dur(tmp_out, "v:0"), stream_dur(tmp_out, "a:0")
        log(f"check   : frames {got} (expected {n_total})   frame-spacing deviation {dev * 1000:.3f} ms")
        if dev > 0.002:
            bad.append(f"frame spacing is not constant (deviation {dev * 1000:.2f} ms)")
        if vd is not None and abs(vd - exp) > 0.1:
            bad.append(f"video length {vd:.3f}s instead of {exp:.3f}s")
        if ad is not None and orig and orig["a_dur"] is not None:
            a0, a1 = orig["a_start"], orig["a_start"] + orig["a_dur"]
            exp_ad = max(0.0, min(a1, s_in + exp) - max(a0, s_in))
            log(f"          video {vd:.3f}s   audio {ad:.3f}s (expected from the original: {exp_ad:.3f}s)")
            if abs(ad - exp_ad) > 0.15:
                bad.append(f"audio length {ad:.3f}s but {exp_ad:.3f}s expected from the original (is --audio-from the right file?)")
        if ad is not None and orig and orig["a_start"] is not None:
            st = start_times(tmp_out)
            if "audio" in st and "video" in st:
                want = max(0.0, orig["a_start"] - s_in)   # first frame of the result = original time s_in
                have = st["audio"] - st["video"]
                tol = 0.005 if orig["a_start"] >= s_in else 0.03   # trimmed audio: cut is on a 23 ms packet border when copied
                log(f"          sound-vs-picture start: {have * 1000:+.1f} ms (original: {want * 1000:+.1f} ms)")
                if abs(have - want) > tol:
                    bad.append(f"sound/picture offset is {have * 1000:+.1f} ms but should be {want * 1000:+.1f} ms like in the original")
        if bad:
            tmp_out.unlink(missing_ok=True)
            die("the joined file did not pass the checks, it was NOT saved:\n   - " + "\n   - ".join(bad))
        tmp_out.replace(out)
        log(f"\nDONE: {out}   ({out.stat().st_size / 1e9:.2f} GB)")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
        if tmp_out.exists():
            tmp_out.unlink(missing_ok=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Join the parts made by restore_video.py into one video (audio from the original).",
                                 epilog=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", help="folder(s) with the part files (all sessions together); sub-folders are searched too")
    ap.add_argument("--audio-from", help="the ORIGINAL video (its audio is copied in one piece)")
    ap.add_argument("--no-audio", action="store_true", help="make a video without sound")
    ap.add_argument("-o", "--output", default="final.mp4")
    ap.add_argument("--check", action="store_true", help="only check the parts and show what is missing")
    ap.add_argument("--list", action="store_true", help="only list the parts found and the ranges still missing (missing ranges are not an error)")
    ap.add_argument("--allow-partial", action="store_true", help="join only what exists (no gap in the middle allowed)")
    ap.add_argument("--force", action="store_true", help="continue although parts have different settings / duplicates")
    ap.add_argument("--tmp-dir", help="folder for the temporary video-only copies (default: next to the output file; needs about as much space as the parts)")
    args = ap.parse_args(argv)
    need_tools()

    parts, problems, warnings, total, fps, gap_notes = analyse(args)
    if parts and fps:
        print_table(parts, fps)
    for w in warnings:
        log("WARNING: " + w)

    if args.audio_from and parts and fps:
        try:
            o = probe_original(args.audio_from)
            if total is not None and o["frames"] != total:
                problems.append(f"--audio-from has {o['frames']} frames but the parts were made from a video with {total} frames: wrong file?")
            if o["fps"] and o["fps"] != fps:
                problems.append(f"--audio-from has frame rate {float(o['fps']):.3f} but the parts have {float(fps):.3f}: wrong file?")
            if not o["audio"]:
                log("NOTE: the original has no audio; the result will have no sound.")
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001
            problems.append(f"cannot read --audio-from: {e}")
    elif not args.audio_from and not args.no_audio and not args.check and not args.list:
        problems.append("tell me where the sound is: --audio-from <original video>   (or --no-audio)")

    if problems:
        log("\nPROBLEMS:")
        for p in problems:
            log(" * " + p)
        log("\nNothing was joined.")
        sys.exit(1)
    covered = sum(p["end"] - p["start"] for p in parts)
    if args.list:
        log(f"\n{len(parts)} part(s), {covered} frames" + (f" of {total}" if total else "") + (f" ({fmt_ts(covered, fps)} of {fmt_ts(total, fps)})." if total and fps else "."))
        if gap_notes:
            log("\nNot in this folder (may be in another folder):")
            for g in gap_notes:
                log(g)
        else:
            log("The whole video is covered.")
        return
    log(f"\nOK: {len(parts)} parts, {covered} frames, no gap, no overlap" + (f", complete video ({total} frames)." if covered == total else "."))
    if args.check:
        return
    join(args, parts, fps)


if __name__ == "__main__":
    main()
