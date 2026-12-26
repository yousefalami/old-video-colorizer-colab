# Old Video Colorizer for Google Colab

**Colorize old black-and-white videos for free with Google Colab.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yousefalami/old-video-colorizer-colab/blob/main/colorize_video_colab.ipynb)

This project colorizes and cleans up old black-and-white films with AI on a free Colab GPU. It is made for **long** videos: the work is split into ranges, so a session limit or a disconnect never loses finished work, and the sound stays exactly in sync.

## Example

[![Before and after: a 1906 film colorized with this notebook](https://img.youtube.com/vi/uRKMWDgW8gQ/maxresdefault.jpg)](https://www.youtube.com/watch?v=uRKMWDgW8gQ)

**[Watch the before/after video on YouTube](https://www.youtube.com/watch?v=uRKMWDgW8gQ)** (45 seconds, no sound)

Film: [*A Trip Down Market Street*](https://en.wikipedia.org/wiki/A_Trip_Down_Market_Street), Miles Brothers, San Francisco, 1906 (public domain). Colorized with this notebook, `modelscope` model, `SCALE = 1`. The video also shows two test photos: a coffee cup by Rachel Michetti (CC0) and a NASA portrait of Eileen Collins (public domain), both turned black and white for the test.

The **Quick run** cell in Google Colab, with the before/after preview it shows at the end:

![Google Colab after a Quick run: the black-and-white original on the left, the colorized result on the right](docs/colab_preview_screenshot.png)

Photo in the screenshot: coffee cup by Rachel Michetti (CC0), turned black and white for the test.

## What it does

For every frame, in this order (each step can be switched off):

1. **Descratch.** Removes thin vertical scratches and dust that appear in a single frame only. A pixel is changed only if it is part of a thin vertical line *and* differs from the same spot in the previous and next frame.
2. **Colorize** with [DDColor](https://github.com/piddnad/DDColor). Only the color comes from the model. The brightness of the original (faces, details, grain) is kept as it is. Colors are smoothed over time so they do not flicker, and they are reset at scene cuts.
3. **Upscale** (optional) with [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN), x2 or x4, mixed with a plain resize so less texture gets invented.

How it handles long videos:

- **Works range by range.** Press Enter and it continues where the work stopped: first an unfinished range, then the next part nobody has done. Every range is saved in 1-minute pieces, so a disconnect costs at most one piece.
- **Each range is a finished file with sound.** It is named after its exact frame numbers (`part_f00000000-f00035964.mp4`).
- **Safe join.** `join_parts.py` checks that no frame is missing or doubled and that all parts use the same settings. It joins the video without re-encoding and copies the **original audio in one piece**, so the sound cannot drift. If any check fails, it saves nothing.
- **Several accounts at once.** For long videos, several Google accounts can work on one video through a shared Drive folder. Ranges are locked with a heartbeat, so no range is done twice. See [Long videos with several Google accounts](#long-videos-with-several-google-accounts).
- **Choice of color model.** Cell 5b compares the DDColor models on your own film before you start: `modelscope` (best general quality), `artistic`, `paper` and `tiny` (fast).

## Quick run for a short video (no Google Drive needed)

1. Click **Open in Colab** above and select `Runtime → Change runtime type → GPU`.
2. Run cells **1** and **2** (install and scripts).
3. Run the **Quick run** cell and choose a video from your computer.

That is all. The cell removes scratches, colorizes, puts the original sound back, shows a before/after preview and downloads the result. Run the cells one by one, not with *Run all*, because the cells below it are for long videos.

An uploaded video and its result are lost when the Colab session ends. For anything longer than a few minutes, enter a Drive path in `QUICK_VIDEO` or use the steps below.

## Long videos and full control (Colab)

1. Upload your video to Google Drive, e.g. `My Drive/colorize/video.mp4`.
2. Click **Open in Colab** above and select `Runtime → Change runtime type → GPU`.
3. Run cells **1–4**: install, scripts, Drive, settings. Skip the *Quick run* cell. (In cell 3 you can also upload a file from your computer instead of using Drive.)
4. Run cell **5**: a short test that shows the speed, a time estimate, a color check and before/after pictures. Optionally run **5b** to compare color models.
5. Run cell **6** and press **Enter** twice. It processes range after range. If the session ends, run cells 1–4 and 6 again and press Enter: it continues where it stopped.
6. When cell 7 says *everything is finished*, run cell **9** to get `colorize/out/restored_final.mp4` with the original sound.

### Settings tips

- **`SCALE = 1`** if the video is already large (about 1000 px wide or more). Upscaling HD to 4K is about ten times slower and adds no real detail.
- **`COLOR_MODEL`**: `modelscope` gives the best quality. `tiny` is much faster. Compare them in cell 5b.
- Do not change the settings after the work has started. Parts made with different settings cannot be joined, and the join refuses to mix them.

### Speed

Speed depends on the GPU Colab gives you and on the settings. As a rough guide, an HD film ran at about **3 frames per second** with the `tiny` model and `SCALE = 1`, which is about 7–8 minutes of work per minute of video. With x2 upscaling to 4K it was about ten times slower. The test cell (5) shows the real numbers for your video.

## Long videos with several Google accounts

A long video can be processed by several Google accounts at the same time. Every account runs the same notebook on **one shared Drive folder**. Each account takes the next free range by itself. The ranges are locked, so two accounts never do the same minutes, and everything is joined at the end with the original sound.

### 1. In the account that has the video (the owner)

1. In Google Drive, put the video and an empty `out` folder into one folder, for example:
   ```
   My Drive/colorize/video.mp4
   My Drive/colorize/out/
   ```
2. Right-click the `colorize` folder, choose **Share**, and enter the email of every other account.
3. Set the access to **Editor**, not Viewer. Viewers cannot save their results. Click **Send**.

### 2. In every other account

Colab only sees **My Drive**. A folder that is only in *Shared with me* is invisible to it. So each other account adds a shortcut once:

1. Open [drive.google.com](https://drive.google.com) with that account and click **Shared with me** on the left.
2. Right-click the `colorize` folder, then choose **Organize → Add shortcut → My Drive → Add**.
   - Put the shortcut directly in *My Drive*, not inside another folder.
   - Do not rename it. The path must be exactly the same in every account.
3. Now `/content/drive/MyDrive/colorize/video.mp4` works in this account too.

### 3. Run it

1. Open the notebook in every account. Use a separate Chrome profile or an incognito window for each account, so Colab connects to the right Drive.
2. In every account, use the **same paths (cell 3)** and **exactly the same settings (cell 4)**. Cell 6 prints a `settings fingerprint`, and it must be the same everywhere.
3. Start cell 6 in the first account and press Enter twice. **Wait a few minutes** before starting the next account. Drive shows the other accounts' files with a small delay, and this way every account already sees the ranges that are taken.
4. Cell 7 (Status) shows in every account what is finished, what is running and by whom, and what is still free.
5. When cell 7 says *everything is finished*, run cell 9 in **one** account. The final video is written to `colorize/out/restored_final.mp4`.

### If something does not work

- **`Video not found` in cell 3.** The shortcut is missing, is not directly in *My Drive*, or was renamed. Cell 3 also prints the folders it can see, which helps you find the problem.
- **Another account's work is not shown.** Tick `FORCE_REMOUNT` in cell 3 and run it again.
- **The join refuses parts made with different settings.** One account used other settings. Re-make those parts with the same settings.
- **A session ended in the middle of a range.** Nothing is lost. After 15 minutes without a sign of life, the range counts as abandoned, and the next run in any account continues it from the last finished piece.

Note: the [Colab FAQ](https://research.google.com/colaboratory/faq.html) does not allow one person to use several accounts to get around Colab's usage limits. If several people help, each with their own account, that is fine. Using several accounts of your own is at your own risk.

## Joining on your own computer

You only need Python 3 and ffmpeg (on a Mac: `brew install ffmpeg`). Put all `part_f*.mp4` files into one folder, then run:

```
python3 join_parts.py ./all_parts --audio-from original.mp4 -o final.mp4
```

Add `--check` to see only what is missing. Missing ranges are printed together with the exact command that makes them.

## Command line (any machine with an NVIDIA GPU)

```
pip install -r requirements.txt
python3 restore_video.py info   video.mp4 -o out
python3 restore_video.py test   video.mp4 -o out --colorize --descratch --scale 1 --at-minute 5
python3 restore_video.py part   video.mp4 -o out --colorize --descratch --scale 1      # continues where the work stopped
python3 restore_video.py status video.mp4 -o out --colorize --descratch --scale 1
```

`--from` and `--to` accept `10` (minutes), `10:30`, `1:05:00`, `end` or `f17982` (an exact frame number). Run `python3 restore_video.py part --help` for all options. `restore_photos.py` is the shared model code. It also works on its own for still photos (`python3 restore_photos.py --help`).

## Limitations

- **Colors are guessed by the model.** They can be plausible but wrong, for example the color of clothes or cars.
- **Already colored films** (faded but in color) should not go through the colorizer: it replaces the real colors with guessed ones.
- **Descratch only removes scratches that last one frame.** Scratches that stay in place for several frames remain. A thin vertical object moving fast can be mistaken for a scratch, so check the red overlay that the test cell shows.
- **Variable frame rate videos** (many phone and screen recordings) are first copied to a constant frame rate, so the sound stays in sync. The notebook does this by itself. On the command line use `python3 restore_video.py cfr video.mp4 -o video_cfr.mkv` and continue with the new file.

## Licenses and fair use

- **The code** in this repository is released under the [MIT license](LICENSE).
- **The AI models are downloaded at run time and have their own licenses.** DDColor and CodeFormer are loaded through [`spandrel_extra_arches`](https://pypi.org/project/spandrel-extra-arches/), whose architectures include ones with non-commercial licenses. Check each model's license before any commercial use.
- **Colab:** please follow the [Colab terms and FAQ](https://research.google.com/colaboratory/faq.html).

## Credits

- [DDColor](https://github.com/piddnad/DDColor): colorization
- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN): upscaling
- [spandrel](https://github.com/chaiNNer-org/spandrel): model loading
- [FFmpeg](https://ffmpeg.org): video and audio handling

Author: **Yousef Alami** ([github.com/yousefalami](https://github.com/yousefalami))

## For developers

The notebook is generated from the three scripts. After changing a script, run:

```
python3 tools/build_notebook.py
```
