#!/usr/bin/env python3
"""Benchmark YuNet + SFace on the Pi: fp32 vs int8 models, 640x480 vs 320x240 detection.

Sit in front of the camera while it runs so recognition gets timed too.
    python3 bench.py                 # live camera, 100 frames per config
    python3 bench.py --frames 200
Prints a table you can paste straight into the report.
"""
import argparse
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from doorbell_faces import gallery, match, unit

ROOT = Path(__file__).resolve().parent
M = ROOT / "models"
DET = {"fp32": M / "face_detection_yunet_2023mar.onnx",
       "int8": M / "face_detection_yunet_2023mar_int8.onnx"}
REC = {"fp32": M / "face_recognition_sface_2021dec.onnx",
       "int8": M / "face_recognition_sface_2021dec_int8.onnx"}


def temp():
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except OSError:
        return float("nan")


def throttled():
    try:
        return subprocess.run(["vcgencmd", "get_throttled"], capture_output=True,
                              text=True).stdout.strip().split("=")[-1]
    except FileNotFoundError:
        return "n/a"


def grab_frames(n, image):
    if image:
        f = cv2.imread(image)
        return [cv2.resize(f, (640, 480))] * n
    from picamera2 import Picamera2
    cam = Picamera2()
    cam.configure(cam.create_video_configuration(main={"size": (640, 480), "format": "RGB888"}))
    cam.start()
    time.sleep(2)
    frames = [cam.capture_array("main") for _ in range(n)]
    cam.close()
    return frames


def stats(ms):
    if not ms:
        return "      -       -"
    ms = np.sort(ms)
    return f"{ms.mean():7.1f} {ms[int(len(ms) * 0.95) - 1]:7.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--image", help="use a saved 640x480 photo instead of the camera")
    args = ap.parse_args()
    cv2.setNumThreads(args.threads)

    print(f"OpenCV {cv2.__version__} | threads {args.threads} | "
          f"temp {temp():.1f} C | throttled {throttled()}")
    print("Capturing frames, look at the camera...")
    frames = grab_frames(args.frames, args.image)

    names, templates = gallery()
    print(f"\n{'detector':6} {'size':>8} | {'det mean':>8} {'p95':>6} | {'rec':4} "
          f"{'rec mean':>8} {'p95':>6} | {'faces':>5} {'best match':>18}")

    embeddings = {}
    for dq in [q for q in ("fp32", "int8") if DET[q].is_file()]:
        for w, h in ((640, 480), (320, 240)):
            det = cv2.FaceDetectorYN.create(str(DET[dq]), "", (w, h), 0.85, 0.3, 5000)
            for rq in [q for q in ("fp32", "int8") if REC[q].is_file()]:
                rec = cv2.FaceRecognizerSF.create(str(REC[rq]), "")
                dt, rt, found, scores, embs = [], [], 0, [], []
                for f in frames[:5]:  # warmup
                    det.detect(cv2.resize(f, (w, h)))
                for f in frames:
                    t0 = time.perf_counter()
                    small = f if w == 640 else cv2.resize(f, (w, h))
                    _, faces = det.detect(small)
                    dt.append((time.perf_counter() - t0) * 1000)
                    if faces is None or len(faces) != 1:
                        continue
                    face = faces[0].copy()
                    face[:14] *= 640 / w  # box + 5 landmarks back to full-res coords
                    found += 1
                    t0 = time.perf_counter()
                    e = unit(rec.feature(rec.alignCrop(f, face)))
                    rt.append((time.perf_counter() - t0) * 1000)
                    embs.append(e)
                    if names:
                        scores.append(match(e, names, templates, 0.45))
                if embs and w == 640 and dq == "fp32":
                    embeddings[rq] = embs
                best = "-"
                if scores:
                    top = max(set(s[0] for s in scores), key=[s[0] for s in scores].count)
                    best = f"{top} {np.mean([s[1] for s in scores]):.3f}"
                print(f"{dq:6} {w}x{h:<4} | {stats(dt)} | {rq:4} {stats(rt)} | "
                      f"{found:5d} {best:>18}")

    if "fp32" in embeddings and "int8" in embeddings:
        n = min(len(embeddings["fp32"]), len(embeddings["int8"]))
        sims = [float(a @ b) for a, b in zip(embeddings["fp32"][:n], embeddings["int8"][:n])]
        print(f"\nSFace fp32 vs int8 embedding cosine sim: mean {np.mean(sims):.4f}, "
              f"min {np.min(sims):.4f}  (>0.98 = no need to re-enroll)")
    print(f"\nend temp {temp():.1f} C | throttled {throttled()}")


if __name__ == "__main__":
    main()
