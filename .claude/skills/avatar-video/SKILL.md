---
name: avatar-video
description: Use when the user asks for a talking avatar video, lip sync of the 3D character จิ๊บๆ (jibjib_*.blend), "ให้จิ๊บๆ พูดว่า...", "avatar to video", or a Thai speech video from a Blender model.
---

# Avatar video (จิ๊บๆ)

Renders the Blender model itself and drives its ARKit shape keys, so the character never changes.
Do not use Wan / image-to-video for this: the user rejected it because it redraws the character.

Project: `/opt/data/Project/avatar-video` (uv, Python 3.11). Source models: `/opt/data/3D/` (read only).

## Steps

1. **Text.** Thai only. Write English words the way they are read (ComfyUI → คอมฟี่ยูไอ).
   The default voice is female: use ค่ะ / คะ.
2. **Speech.** `mcp__comfyui__submit_tts` with `speed=0.9`, then `mcp__comfyui__wait_job`. Take the `.mp3` path.
3. **Video.**
   ```bash
   cd /opt/data/Project/avatar-video
   uv run --no-sync python -m avatar_video.make --text "<same text as step 2>" \
     --audio <mp3 from step 2> --out out/<short-name>.mp4
   ```
   About 1 second per frame per GPU (24 frames per second of speech). Run it in the background for long text.
   First time, or after editing `pyproject.toml`: `uv sync`. (`bpy` has a wrong wheel tag, so plain
   `uv run` reinstalls it every time.)
4. **Check** a few frames before reporting:
   ```bash
   ffmpeg -v error -y -i out/<name>.mp4 -vf "select='not(mod(n\,12))',scale=216:-1,tile=6x3" -frames:v 1 out/<name>_sheet.png
   ```
5. **Share.** Copy the mp4 to `/opt/data/Service/ComfyUI/output/` (never overwrite) and give
   `http://<SERVER_IP>:8312/download/<file>`.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--character 1\|2\|3` | 1 | outfit (`jibjib_0N.blend`) |
| `--gesture auto\|wai\|none` | auto | auto: ไหว้ when the text has สวัสดี; wai: force it |
| `--idle a1` | a1 | other actions: a3 a5 a6 a7 a8 a9 a11 a20 (a10 is the wai) |
| `--angle 32` | 32 | camera angle in degrees |
| `--crop 0.55` | 0.55 | lower it (e.g. 0.45) to show more body and keep hands in frame |
| `--size 540x960` | | resolution |
| `--gpus 0,1` | 0,1 | use `--gpus 0` if the other card is short of memory |

## Known limits and common mistakes

- `--text` must match the audio exactly; a `WARNING low alignment confidence` usually means it does not.
- Syllable sounds come from pythainlp `thaig2p`; inside one word the time is split evenly between syllables.
- During the wai the head is turned three-quarters and a hand can touch the frame edge.
- `--out` must be a new file name.
- OptiX fails on this driver (535); rendering uses CUDA. Do not upgrade `torch` past the cu121 build.
- `out/<name>.json` keeps the syllable timing of each video for debugging.
