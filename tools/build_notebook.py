from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
import json
photos = open(ROOT / "restore_photos.py", encoding="utf-8").read()
video = open(ROOT / "restore_video.py", encoding="utf-8").read()
joiner = open(ROOT / "join_parts.py", encoding="utf-8").read()

def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)}
cells = []

cells.append(md("""
# Free old-video colorization with Google Colab
**Colorize, clean and (optionally) upscale old black & white films for free on a Colab GPU.**
Author: **Yousef Alami** - https://github.com/yousefalami - MIT license (the AI models have their own licenses, see the README).

What it does to every frame (each step can be switched off):
- **Descratch**: removes thin vertical scratches and dust that exist in a single frame.
- **Colorize** with DDColor: only the colors are added, the brightness, faces and details of the original stay untouched. Colors are smoothed over time (no flicker) and reset at scene cuts.
- **Upscale** with Real-ESRGAN (x2 / x4), optional.

**Short video? Use the Quick run:** run cells 1 and 2, then the *Quick run* cell. It asks for a file from your computer, does everything with good default settings and downloads the result. No Google Drive needed.

Long videos are done **range by range**, so a session limit or a disconnect never loses work:
1. Run cells 1 to 4 (install, scripts, Drive, settings).
2. Optional: step 5 (test) and 5b (compare color models) on a few seconds.
3. Run cell 6. It shows **where the work stopped** and asks **From?** and **To?**. Press **Enter** twice: it continues an unfinished range or takes the next part nobody has done yet. You can also type a range, e.g. `0` and `20` (= minutes 0 to 20).
4. Each range becomes **one finished file with its own sound**: `parts/part_f00000000-f00035964.mp4` (the name holds the exact frame numbers).
5. When everything is done, cell 9 (or `join_parts.py` on your computer) **checks** that nothing is missing or doubled, joins the video without re-encoding and puts the **original sound** back in one piece, so it stays in sync.

Several people can work on one long video together: each one runs this notebook with their own Google account on a shared Drive folder (cell 3). The ranges are locked, so nobody does the same minutes twice. Everyone must use the **same settings** (cell 4); a settings fingerprint is written into every part and the join refuses parts that do not match.

Before you start: `Runtime` -> `Change runtime type` -> **GPU**.
"""))

cells.append(md("## 1. Install"))
cells.append(code("""
#@title Install and check GPU
!pip install -q spandrel spandrel_extra_arches certifi
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NOT FOUND -> Runtime > Change runtime type > GPU")
!ffmpeg -version | head -1
"""))

cells.append(md("## 2. Scripts\nThese three cells write the scripts into Colab. You do not need to upload anything."))
cells.append(code("%%writefile restore_photos.py\n" + photos))
cells.append(code("%%writefile restore_video.py\n" + video))
cells.append(code("%%writefile join_parts.py\n" + joiner))

cells.append(md("""
## Quick run (short videos) - one cell does everything
For videos of up to a few minutes. Run cells 1 and 2 first, then this cell:
1. With `QUICK_VIDEO` empty, a **Choose files** button appears: pick a video from your computer. Or enter a Drive path such as `/content/drive/MyDrive/colorize/video.mp4`.
2. It removes scratches, colorizes, puts the original sound back and shows a before / after preview.
3. An uploaded video: the result is **downloaded** to your computer. A Drive video: the result is saved next to it, in a folder `colorized_...`.

An uploaded video and its result exist only in this Colab session. If the session ends, they are gone, so use a Drive path (or steps 3 to 9) for anything that takes long. If the cell stops with an error, run it again: with a Drive path, finished pieces are kept.
After a Quick run you do **not** need the cells below. They are for long videos and for full control.
"""))
cells.append(code("""
#@title Quick run
QUICK_VIDEO = "" #@param {type:"string"}
QUICK_COLOR_MODEL = "modelscope" #@param ["modelscope", "artistic", "paper", "tiny"]
QUICK_SCALE = 1 #@param [1, 2] {type:"raw"}

import os, subprocess, sys

def quick_run():
    if not (os.path.exists("restore_video.py") and os.path.exists("join_parts.py") and os.path.exists("restore_photos.py")):
        print("Run cells 1 and 2 first."); return
    uploaded = not QUICK_VIDEO.strip()
    if uploaded:
        from google.colab import files
        print("Choose ONE video file:")
        names = list(files.upload())
        if not names:
            print("No file chosen. Run the cell again."); return
        os.makedirs("/content/uploads", exist_ok=True)
        video = os.path.join("/content/uploads", os.path.basename(names[0]))
        os.replace(names[0], video)
        folder = "/content"
    else:
        from google.colab import drive
        drive.mount("/content/drive")
        video = QUICK_VIDEO.strip()
        if not os.path.exists(video):
            print("Video not found:", video); return
        folder = os.path.dirname(video)

    def run(*cmd):
        p = subprocess.Popen([sys.executable, *cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            print(line, end="")
        return p.wait() == 0

    stem = os.path.splitext(os.path.basename(video))[0]
    # size, model and scale are in the name: another file or other settings never mix with old pieces
    out = os.path.join(folder, f"colorized_{stem}_{os.path.getsize(video)}_{QUICK_COLOR_MODEL}_x{QUICK_SCALE}")
    final = os.path.join(out, f"{stem}_colorized.mp4")
    cfr = f"{os.path.splitext(video)[0]}_{os.path.getsize(video)}_cfr.mkv"   # only made if the video has a variable frame rate
    if not run("restore_video.py", "cfr", video, "-o", cfr):
        return
    if os.path.exists(cfr):
        video = cfr
    cmd = ["restore_video.py", "part", video, "-o", out, "--from", "0", "--to", "end", "--colorize", "--descratch",
           "--color-model", QUICK_COLOR_MODEL, "--scale", str(QUICK_SCALE)]
    cmd += ["--settle-seconds", "0"] if uploaded else ["--local-copy"]
    if not run(*cmd):
        print("Stopped with an error (see above)."); return
    if not run("join_parts.py", os.path.join(out, "parts"), "--audio-from", video, "-o", final, "--tmp-dir", "/content/join_tmp"):
        print("The final file could not be made (see above)."); return

    print("FINISHED:", final)
    try:
        from IPython.display import Video, display
        prev = "/content/quick_preview.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-i", final, "-filter_complex",
                        "[0:v]scale=-2:360,setsar=1[a];[1:v]scale=-2:360,setsar=1[b];[a][b]hstack=shortest=1[v]",
                        "-map", "[v]", "-t", "20", "-pix_fmt", "yuv420p", prev], check=True)
        print("Preview of the first 20 seconds (left: original, right: colorized):")
        display(Video(prev, embed=True, html_attributes='controls style="width:100%;max-width:960px"'))
    except Exception as e:
        print("no preview:", e)
    if uploaded:
        files.download(final)

quick_run()
"""))

cells.append(md("""
## 3. Connect Google Drive and find the video
1. Upload your video to Google Drive, for example into a folder `colorize/` as `video.mp4`, and set `VIDEO_PATH` below.
2. Results go to `OUTPUT_DIR` (default `colorize/out`).
3. A folder that is only in *Shared with me* is not visible to Colab: right-click it -> **Organize -> Add shortcut** -> *My Drive*.
4. **No Drive:** set `SOURCE` to `Upload from computer` and choose the file. Only for short videos: the video and the results are then on Colab's disk and are **gone when the session ends**.
5. Or paste a Drive share link ("Anyone with the link") into `VIDEO_URL`; the file is then downloaded to Colab's disk for this session.

**Working together on one video:** the owner shares the folder (video + `out`) with the helpers as **Editor**; each helper adds a shortcut to *My Drive* and uses the same paths. Then everybody sees the common progress and "Enter = automatic" never takes a range someone else is working on. If files of the others do not show up, tick `FORCE_REMOUNT` and run the cell again (Drive shows changes with a delay).
"""))
cells.append(code("""
#@title Video and output folder
SOURCE = "Google Drive" #@param ["Google Drive", "Upload from computer"]
VIDEO_PATH = "/content/drive/MyDrive/colorize/video.mp4" #@param {type:"string"}
VIDEO_URL = "" #@param {type:"string"}
OUTPUT_DIR = "/content/drive/MyDrive/colorize/out" #@param {type:"string"}
FORCE_REMOUNT = False #@param {type:"boolean"}

import os, sys, subprocess
UPLOADED = SOURCE == "Upload from computer"
if UPLOADED:
    from google.colab import files
    print("Choose ONE video file:")
    names = list(files.upload())
    assert names, "No file chosen. Run the cell again."
    os.makedirs("/content/uploads", exist_ok=True)
    VIDEO_PATH = os.path.join("/content/uploads", os.path.basename(names[0]))
    os.replace(names[0], VIDEO_PATH)
    OUTPUT_DIR = f"/content/out_{os.path.splitext(os.path.basename(VIDEO_PATH))[0]}_{os.path.getsize(VIDEO_PATH)}"
    print("NOTE: the results are only on Colab's disk. Download them before the session ends.")
else:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=FORCE_REMOUNT)
if VIDEO_URL.strip() and not UPLOADED:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
    import gdown
    VIDEO_PATH = "/content/source_video.mp4"
    if not os.path.exists(VIDEO_PATH):
        try:
            gdown.download(VIDEO_URL.strip(), VIDEO_PATH, quiet=False, fuzzy=True)
        except TypeError:   # gdown 6 and newer: share links work without fuzzy
            gdown.download(VIDEO_URL.strip(), VIDEO_PATH, quiet=False)
if not os.path.exists(VIDEO_PATH):
    import glob
    name = os.path.basename(VIDEO_PATH)
    found = glob.glob(f"/content/drive/MyDrive/**/{name}", recursive=True)[:10]
    print("NOT FOUND:", VIDEO_PATH)
    print("Files with the same name in your Drive:", found or "none")
    print("Folders in My Drive:", sorted(os.listdir("/content/drive/MyDrive"))[:40])
    print("A folder that is only in 'Shared with me' is not visible here: add a shortcut to My Drive first.")
assert os.path.exists(VIDEO_PATH), f"Video not found: {VIDEO_PATH}"
print("video found:", round(os.path.getsize(VIDEO_PATH) / 1e6, 1), "MB")

def run_cli(command, extra=(), script="restore_video.py"):
    if script == "restore_video.py":
        cmd = [sys.executable, script, command, VIDEO_PATH, "-o", OUTPUT_DIR] + list(extra)
    else:
        cmd = [sys.executable, script] + list(extra)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="")
    return p.wait()

# phone / screen recordings often have a variable frame rate: work with a constant-frame-rate copy
cfr = f"{os.path.splitext(VIDEO_PATH)[0]}_{os.path.getsize(VIDEO_PATH)}_cfr.mkv"
subprocess.run([sys.executable, "restore_video.py", "cfr", VIDEO_PATH, "-o", cfr], check=True)
if os.path.exists(cfr):
    VIDEO_PATH = cfr
_ = run_cli("info")
"""))

cells.append(md("""
## 4. Settings  (the SAME for everybody who works on the same video!)
- **SCALE**: 2 = twice the size. Use **1** if the video is already big (1500 px wide or more). Must be the same everywhere, otherwise the parts do not fit together.
- **COLORIZE**: DDColor. The original brightness is kept. Colors are smoothed over time (**COLOR_SMOOTH**) and reset at scene cuts.
- **COLOR_MODEL**: `modelscope` = best general quality (the DDColor authors recommend it for photos/films outside their training set), `artistic` = trained without the "colorfulness" loss, often calmer colors with fewer odd color patches, `paper` = the model of the paper, `tiny` = small and fast (lower quality). The large ones are 912 MB each and slower. Use step 5b to compare them on your own film.
- **DESCRATCH**: removes thin vertical scratches and dust that exist in **one frame only**. Scratches that stay in the same place for several frames are not removed. A thin vertical object that moves fast can be mistaken for a scratch, so check the red picture in step 5.
- **SR_BLEND**: 1 = pure AI upscale, lower = mixed with a plain resize (less invented texture, less flicker).
- **LOCAL_COPY**: copies the video to Colab's disk once per session (faster than reading from Drive).
- **AUTO_MINUTES**: how many minutes of video a new range gets when you press Enter (this does not change the look of the result, so it may differ between sessions). Take the number from the test in step 5: "in a 2.5 h session you can do about ... minutes".
- **CUSTOM_COMMAND**: optional. Your own tool for each piece, e.g. `python my_tool.py -i {input} -o {output}`. It must keep the number of frames and the frame rate. If you use it, the built-in steps above are ignored.
"""))
cells.append(code("""
#@title Settings
SCALE = 1 #@param [1, 2, 4] {type:"raw"}
COLORIZE = True #@param {type:"boolean"}
COLOR_MODEL = "modelscope" #@param ["modelscope", "artistic", "paper", "tiny"]
COLOR_SMOOTH = 0.8 #@param {type:"slider", min:0, max:0.95, step:0.05}
DESCRATCH = True #@param {type:"boolean"}
SR_BLEND = 0.6 #@param {type:"slider", min:0, max:1, step:0.05}
FP16 = True #@param {type:"boolean"}
LOCAL_COPY = True #@param {type:"boolean"}
CUSTOM_COMMAND = "" #@param {type:"string"}
AUTO_MINUTES = 20 #@param {type:"number"}

PROC = ["--scale", str(SCALE), "--color-smooth", str(COLOR_SMOOTH), "--sr-blend", str(SR_BLEND)]
if COLORIZE: PROC += ["--colorize", "--color-model", COLOR_MODEL]
if DESCRATCH: PROC.append("--descratch")
if not FP16: PROC.append("--no-fp16")
if LOCAL_COPY: PROC.append("--local-copy")
if CUSTOM_COMMAND.strip(): PROC += ["--custom-cmd", CUSTOM_COMMAND.strip()]
print("settings:", " ".join(PROC))
print("Write these settings down. Everybody working on the same video must use exactly the same.")
"""))

cells.append(md("""
## 5. Test first (about 1 minute)
Processes a few seconds from the chosen minute, with exactly the settings above. It loads all models first: if one of them does not work, you see the error here and not after hours.
It prints the **speed**, an estimate of the **total time**, and how many minutes of video fit into one session. It also checks that the **colors are really there** (`color strength`, 0 = gray).
Pick a minute that has people, scratches and movement.
"""))
cells.append(code("""
#@title Test a short slice
AT_MINUTE = 5 #@param {type:"number"}
SECONDS = 4 #@param {type:"number"}

run_cli("test", PROC + ["--at-minute", str(AT_MINUTE), "--seconds", str(SECONDS)])

import glob
from PIL import Image
import matplotlib.pyplot as plt
pdir = os.path.join(OUTPUT_DIR, "previews")
tag = f"at{AT_MINUTE:g}min"
for b in sorted(glob.glob(f"{pdir}/{tag}_*_before.png"))[:2]:
    a = b.replace("_before.png", "_after.png"); red = b.replace("_before.png", "_scratches_red.png")
    items = [(b, "before"), (a, "after")] + ([(red, "red = pixels changed by DESCRATCH")] if os.path.exists(red) else [])
    fig, ax = plt.subplots(1, len(items), figsize=(7 * len(items), 6))
    for axis, (path, title) in zip(ax if len(items) > 1 else [ax], items):
        axis.imshow(Image.open(path)); axis.set_title(title); axis.axis("off")
    plt.tight_layout(); plt.show()
try:
    from IPython.display import Video, display
    display(Video(os.path.join(pdir, f"preview_{tag}.mp4"), embed=True, html_attributes='controls style="width:100%;max-width:640px"'))
except Exception as e:
    print("preview video:", e)
"""))

cells.append(md("""
## 5b. Optional: compare the color models on the same frames
Runs the test of step 5 once for every model in `MODELS` and shows the results next to each other, so you can choose the model with the most natural colors. The first run of each large model downloads 912 MB. Then put the winner into `COLOR_MODEL` (step 4) and run step 4 again.
"""))
cells.append(code("""
#@title Compare color models
MODELS = "modelscope,artistic,tiny" #@param {type:"string"}
AT_MINUTE_CMP = AT_MINUTE #@param {type:"raw"}

import glob, shutil
from PIL import Image
import matplotlib.pyplot as plt
pdir = os.path.join(OUTPUT_DIR, "previews")
tag = f"at{AT_MINUTE_CMP:g}min"
models = [m.strip() for m in MODELS.split(",") if m.strip()]
for m in models:
    print("=" * 30, m)
    base, skip = [], False
    for x in PROC:                      # PROC without its --color-model value
        if skip: skip = False; continue
        if x == "--color-model": skip = True; continue
        base.append(x)
    if "--colorize" not in base: base.append("--colorize")
    run_cli("test", base + ["--color-model", m, "--at-minute", str(AT_MINUTE_CMP), "--seconds", "1"])
    for f in glob.glob(f"{pdir}/{tag}_*_after.png"):
        shutil.copy(f, f.replace("_after.png", f"_cmp_{m}.png"))
befores = sorted(glob.glob(f"{pdir}/{tag}_*_before.png"))[:2]
for b in befores:
    items = [(b, "original")] + [(b.replace("_before.png", f"_cmp_{m}.png"), m) for m in models]
    items = [(p, t) for p, t in items if os.path.exists(p)]
    fig, ax = plt.subplots(1, len(items), figsize=(6 * len(items), 5))
    for axis, (path, title) in zip(ax if len(items) > 1 else [ax], items):
        axis.imshow(Image.open(path)); axis.set_title(title, fontsize=16); axis.axis("off")
    plt.tight_layout(); plt.show()
"""))

cells.append(md("""
## 6. Run  -  Enter = continue where the work stopped
The cell first shows the **status**: finished parts, unfinished or running ranges (with the pieces already done), what is not started and what comes next. Then it asks:
- **From?**  press **Enter** = automatic. Or type `0` / `10` / `10.5` / `10:30` / `1:05:00` (a single number = minutes; Persian digits are fine). `q` = quit.
- **To?** (asked only for a new range)  press **Enter** = `AUTO_MINUTES` later. Or type `20` / `1:25:00` / `end`. This point is **not** included, so `0` to `20` followed by `20` to `40` fits exactly.

How the automatic mode decides: (1) an **unfinished range** (the session ended in the middle, the browser closed, ...) is continued exactly where it stopped, piece by piece; (2) otherwise the **first part of the video that nobody has done** is taken. A range that **another session is working on right now** is skipped (a range whose owner shows no sign of life for 15 minutes counts as abandoned).
The cell asks again after every finished range, so pressing Enter twice again and again processes the video range after range until the session ends. If the session ends, run cells 1 to 4 and 6 again.
`STOP_AFTER_MINUTES`: the script will not start a piece that cannot finish inside this time (0 = no limit); use it so that nothing is lost when the session ends.
"""))
cells.append(code("""
#@title Process (asks From / To - Enter = automatic)
STOP_AFTER_MINUTES = 0 #@param {type:"number"}

import json
NEXT_JSON = "/content/next_range.json"

def get_status():
    if os.path.exists(NEXT_JSON): os.remove(NEXT_JSON)
    run_cli("status", PROC + ["--auto-minutes", str(AUTO_MINUTES), "--json-out", NEXT_JSON])
    try:
        return json.load(open(NEXT_JSON))
    except Exception:
        return {"action": "unknown", "text": ""}

while True:
    nxt = get_status()
    if nxt["action"] == "done":
        print("\\nAll frames are finished. Go on with step 8 (download / join).")
        break
    if nxt["action"] == "wait":
        print("\\nNothing to start now: " + nxt["text"])
        break
    print("\\nEnter = automatic:", nxt["text"])
    t_from = input("From? (Enter = automatic, q = quit): ").strip()
    if t_from.lower() in ("q", "quit", "stop"):
        print("stopped.")
        break
    t_to = ""
    if t_from and t_from.lower() != "auto" or nxt["action"] == "new":
        t_to = input("To?   (Enter = automatic, end = until the end of the video): ").strip()
    extra = PROC + ["--auto-minutes", str(AUTO_MINUTES), "--from", t_from or "auto", "--to", t_to or "auto"]
    if STOP_AFTER_MINUTES: extra += ["--stop-after-minutes", str(STOP_AFTER_MINUTES)]
    code_ = run_cli("part", extra)
    print("-" * 70)
    print("finished OK." if code_ == 0 else "stopped with an error (see above) - run the cell again to continue.")
    if code_ != 0:
        break
"""))

cells.append(md("## 7. Status\nShows which parts are finished, which ranges are unfinished or running, and what comes next (also work done by other people, when they use the same output folder)."))
cells.append(code("""
#@title Status
_ = run_cli("status", PROC + ["--auto-minutes", str(AUTO_MINUTES)])
"""))

cells.append(md("""
## 8. Download the parts
In Drive, open `colorize/out/parts` (and the parts folders of your helpers, if they used their own Drive), download the `part_f....mp4` files (the `.json` files are not needed) and put **all** of them into one folder on your computer, for example `all_parts`. Download from the Drive web page, not through Colab (big files).

Then on your computer (Mac: `brew install ffmpeg` once; Python 3 is enough, nothing else):

`python3 join_parts.py ./all_parts --audio-from original.mp4 -o final.mp4`

Use `--check` first if you only want to see what is missing. `join_parts.py` is the same file that cell 2 wrote into Colab (download it from the Colab file browser on the left, or copy it from the cell).
"""))

cells.append(md("## 9. Optional: join inside Colab\nWith a shared folder all parts are already in `colorize/out/parts`. Leave `PARTS_FOLDER` empty to use the `parts` folder of your `OUTPUT_DIR`. If the parts are in different folders, copy them all into one Drive folder first and enter it here. The final video is written next to that folder."))
cells.append(code("""
#@title Join all parts (Colab)
PARTS_FOLDER = "" #@param {type:"string"}
FINAL_NAME = "restored_final.mp4" #@param {type:"string"}

PARTS_FOLDER = PARTS_FOLDER.strip() or os.path.join(OUTPUT_DIR, "parts")
_ = run_cli("", [PARTS_FOLDER, "--check", "--audio-from", VIDEO_PATH], script="join_parts.py")
"""))
cells.append(code("""
#@title Join now (only if the check above says OK)
FINAL_PATH = os.path.join(os.path.dirname(PARTS_FOLDER.rstrip("/")), FINAL_NAME)
if run_cli("", [PARTS_FOLDER, "--audio-from", VIDEO_PATH, "-o", FINAL_PATH, "--tmp-dir", "/content/join_tmp"], script="join_parts.py") == 0 and UPLOADED:
    files.download(FINAL_PATH)
"""))

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"name": "colorize_video_colab.ipynb", "provenance": [], "gpuType": "T4"},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "cells": cells}
for i, c in enumerate(cells): c["id"] = f"cell{i:02d}"
json.dump(nb, open(ROOT / "colorize_video_colab.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("written:", ROOT / "colorize_video_colab.ipynb", "cells:", len(cells))
