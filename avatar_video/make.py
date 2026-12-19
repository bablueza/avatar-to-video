"""Make a talking-avatar video: uv run python -m avatar_video.make --text "..." --audio speech.mp3 --out out/x.mp4"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

from avatar_video import speech

ROOT = Path(__file__).resolve().parent.parent
FPS, WAI_FRAMES, WAI_LEAD = 24, 60, 12


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--text", required=True, help="exactly what the audio says, in Thai")
    p.add_argument("--audio", required=True, help="speech file (mp3 or wav)")
    p.add_argument("--out", required=True, help="output .mp4 (must not exist)")
    p.add_argument("--character", type=int, choices=(1, 2, 3), default=1, help="outfit: jibjib_0N.blend")
    p.add_argument("--blend", help="another .blend with the same rig (overrides --character)")
    p.add_argument("--idle", default="a1", help="action looped outside the greeting")
    p.add_argument("--gesture", choices=("auto", "wai", "none"), default="auto", help="auto: wai on สวัสดี")
    p.add_argument("--angle", type=float, default=32, help="camera angle in degrees")
    p.add_argument("--crop", type=float, default=0.55, help="bottom of frame as a fraction of body height; lower shows more")
    p.add_argument("--size", default="540x960")
    p.add_argument("--gpus", default="0,1")
    a = p.parse_args()

    blend = Path(a.blend or f"/opt/data/3D/jibjib_0{a.character}.blend")
    out, audio = Path(a.out).resolve(), Path(a.audio).resolve()
    for f in (blend, audio):
        if not f.is_file():
            raise SystemExit(f"not found: {f}")
    if out.exists():
        raise SystemExit(f"already exists, choose another name: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        wav = f"{tmp}/speech.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(audio), "-ac", "1", "-ar", "16000",
                        "-c:a", "pcm_s16le", wav], check=True)
        syllables = speech.align(a.text, wav)
        with wave.open(wav) as w:
            count = math.ceil(w.getnframes() / w.getframerate() * FPS)

        gesture_at = None
        if a.gesture != "none":
            hello = next((s["start"] for s in syllables if "สวัสดี" in s["word"]), None)
            if hello is None and a.gesture == "wai":
                hello = 0.0
            if hello is not None:
                gesture_at = max(0, round(hello * FPS) - WAI_LEAD)
                count = max(count, gesture_at + WAI_FRAMES)

        low = [s for s in syllables if s["score"] < 0.5]
        if low:
            print("WARNING low alignment confidence (does the text match the audio?):",
                  sorted({s["word"] for s in low}))
        frames = f"{tmp}/frames"
        os.mkdir(frames)
        job = dict(blend=str(blend.resolve()), wav=wav, frames=frames, fps=FPS, count=count,
                   syllables=syllables, idle=a.idle, gesture="a10", gesture_at=gesture_at,
                   angle=a.angle, crop=a.crop, size=[int(v) for v in a.size.split("x")])
        Path(f"{tmp}/job.json").write_text(json.dumps(job, ensure_ascii=False))

        gpus = a.gpus.split(",")
        procs = []
        for i, gpu in enumerate(gpus):
            log = open(f"{tmp}/render{i}.log", "w")
            procs.append(subprocess.Popen(
                [sys.executable, str(ROOT / "avatar_video" / "render.py"), f"{tmp}/job.json", str(i), str(len(gpus))],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu}, stdout=log, stderr=subprocess.STDOUT))
        failed = [i for i, proc in enumerate(procs) if proc.wait() != 0]
        rendered = len(os.listdir(frames))
        if failed or rendered != count:
            for i in failed or range(len(gpus)):
                print(Path(f"{tmp}/render{i}.log").read_text()[-3000:])
            raise SystemExit(f"render failed: {rendered}/{count} frames")

        # apad keeps the gesture's tail when it runs past the speech
        audio_args = ["-c:a", "libmp3lame", "-b:a", "128k", "-af", "apad", "-shortest"]
        subprocess.run(["ffmpeg", "-v", "error", "-n", "-framerate", str(FPS), "-i", f"{frames}/f_%04d.png",
                        "-i", str(audio), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                        *audio_args, str(out)], check=True)
        shutil.copy(f"{tmp}/job.json", out.with_suffix(".json"))
    print(f"OK {out} frames={count} seconds={count / FPS:.1f} wai_at_frame={gesture_at}")


if __name__ == "__main__":
    main()
