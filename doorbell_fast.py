#!/usr/bin/env python3
"""Optimized version of doorbell_app.py. Same behavior, same CSV log, faster loop.

Changes vs doorbell_app.py:
  1. Camera runs in its own thread, so detection never waits on the next frame.
  2. YuNet runs on a 320x240 copy; boxes/landmarks get scaled back to 640x480
     so SFace still aligns on the full-res face.
  3. SFace is skipped once a visit is logged (the old loop re-embedded every frame).
  4. Idle mode: after 2 s with no face, only detect every Nth frame.
  5. Optional int8 models (--det-int8, --rec-int8) and on-screen FPS / ms per stage.
  6. --stats writes per-frame timings to logs/timing.csv for the report.

    python3 doorbell_fast.py                # optimized, fp32 models
    python3 doorbell_fast.py --det-int8     # optimized + int8 detector (what we demo)
    python3 doorbell_fast.py --det-width 640 --idle-skip 1   # roughly the old behavior
"""
import argparse
import csv
import threading
import time
from pathlib import Path

import cv2

from doorbell_app import LOG, VisitorState, append_event
from doorbell_faces import DETECTOR, MIN_FACE, RECOGNIZER, gallery, match, unit

ROOT = Path(__file__).resolve().parent
DET_INT8 = ROOT / "models" / "face_detection_yunet_2023mar_int8.onnx"
REC_INT8 = ROOT / "models" / "face_recognition_sface_2021dec_int8.onnx"


class Camera:
    """Background capture thread. read() returns the newest frame and its id."""

    def __init__(self):
        from picamera2 import Picamera2
        self.cam = Picamera2()
        self.cam.configure(self.cam.create_video_configuration(
            main={"size": (640, 480), "format": "RGB888"}, buffer_count=2))
        self.cam.start()
        self.frame, self.fid = None, 0
        self.cond = threading.Condition()
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            f = self.cam.capture_array("main")
            with self.cond:
                self.frame, self.fid = f, self.fid + 1
                self.cond.notify_all()

    def read(self, last_id):
        """Block until there's a frame newer than last_id (never process the same frame twice)."""
        with self.cond:
            self.cond.wait_for(lambda: self.fid > last_id, timeout=1.0)
            return self.frame, self.fid

    def close(self):
        self.running = False
        time.sleep(0.1)
        self.cam.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--threshold", type=float, default=0.45)
    p.add_argument("--confirm-frames", type=int, default=3)
    p.add_argument("--absence", type=float, default=5.0)
    p.add_argument("--cooldown", type=float, default=20.0)
    p.add_argument("--det-int8", action="store_true", help="use the int8 YuNet detector")
    p.add_argument("--rec-int8", action="store_true", help="use the int8 SFace recognizer (re-enroll first)")
    p.add_argument("--det-width", type=int, default=320, choices=[160, 320, 480, 640])
    p.add_argument("--idle-skip", type=int, default=3, help="detect every Nth frame when idle")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--headless", action="store_true", help="no window (fastest, use over SSH)")
    p.add_argument("--stats", action="store_true", help="write per-frame timings to logs/timing.csv")
    args = p.parse_args()

    det_path = DET_INT8 if args.det_int8 else DETECTOR
    rec_path = REC_INT8 if args.rec_int8 else RECOGNIZER
    for m in (det_path, rec_path):
        if not m.is_file():
            p.error(f"Missing model: {m}")
    names, templates = gallery()
    if not names:
        p.error('First enroll a person: python3 doorbell_faces.py enroll --name "Hanosh"')

    cv2.setNumThreads(args.threads)
    dw, dh = args.det_width, args.det_width * 3 // 4
    scale = 640 / dw
    detector = cv2.FaceDetectorYN.create(str(det_path), "", (dw, dh), 0.85, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(str(rec_path), "")
    state = VisitorState(args.confirm_frames, args.absence, args.cooldown)
    window = "Offline Smart Doorbell (optimized)"

    timing_file = timing = None
    if args.stats:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        timing_file = (LOG.parent / "timing.csv").open("w", newline="")
        timing = csv.writer(timing_file)
        timing.writerow(["t", "det_ms", "rec_ms", "loop_ms", "faces", "skipped"])

    def text(img, msg, y, color=(255, 255, 255)):
        cv2.putText(img, msg, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(img, msg, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

    camera = Camera()
    print(f"Detector: {'int8' if args.det_int8 else 'fp32'} | recognizer: {'int8' if args.rec_int8 else 'fp32'} | detect at {dw}x{dh} | enrolled: {', '.join(names)}")
    print(f"Log: {LOG}" + (" | timing: logs/timing.csv" if args.stats else ""))

    fid, n, last_face, fps = 0, 0, time.monotonic(), 0.0
    det_ms = rec_ms = 0.0
    faces = []
    t_prev = time.perf_counter()
    try:
        while True:
            frame, fid = camera.read(fid)
            if frame is None:
                continue
            n += 1
            t_loop = time.perf_counter()
            now = time.monotonic()

            idle = now - last_face > 2.0
            skipped = idle and n % args.idle_skip != 0
            rec_ms = 0.0
            label, score = None, None
            detail = "Waiting for a visitor"

            if not skipped:
                t0 = time.perf_counter()
                small = frame if dw == 640 else cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_AREA)
                _, detected = detector.detect(small)
                det_ms = (time.perf_counter() - t0) * 1000
                faces = []
                if detected is not None:
                    for f in detected:
                        f = f.copy()
                        f[:14] *= scale  # box (4) + 5 landmarks (10) back to 640x480
                        faces.append(f)
                if faces:
                    last_face = now

                if len(faces) > 1:
                    detail = "Multiple faces: show one visitor at a time"
                elif len(faces) == 1:
                    face = faces[0]
                    if min(face[2:4]) < MIN_FACE:
                        detail = "Move closer for recognition"
                    elif state.logged_name is None:  # no point re-embedding a logged visitor
                        t0 = time.perf_counter()
                        feature = unit(recognizer.feature(recognizer.alignCrop(frame, face)))
                        rec_ms = (time.perf_counter() - t0) * 1000
                        label, score = match(feature, names, templates, args.threshold)
                        detail = f"Current: {label} | similarity {score:.2f}"

                event = state.update(label, score, bool(len(faces)), now)
                if event is not None:
                    append_event(*event)

            t_now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(t_now - t_prev, 1e-6)
            t_prev = t_now

            if not args.headless:
                display = frame.copy()
                for face in faces:
                    x, y, w, h = map(int, face[:4])
                    color = (0, 255, 255)
                    if len(faces) == 1 and label is not None:
                        color = (0, 0, 255) if label == "Unknown" else (0, 255, 0)
                    cv2.rectangle(display, (x, y), (x + w, y + h), color, 2)
                if state.logged_name is not None:
                    msg = ("Unknown visitor detected" if state.logged_name == "Unknown"
                           else f"Welcome, {state.logged_name}!")
                    text(display, msg, 25, (0, 255, 255))
                    text(display, "Visit logged. Clear the view to end this visit.", 50)
                else:
                    text(display, "Offline Smart Doorbell", 25)
                    text(display, detail, 50)
                    if label is not None:
                        remaining = max(0, args.cooldown - (now - state.last_event))
                        if remaining > 0:
                            text(display, f"Cooldown: {remaining:.0f}s", 75)
                        else:
                            text(display, f"Confirming: {min(state.count, args.confirm_frames)}"
                                          f"/{args.confirm_frames}", 75)
                text(display, f"{fps:4.1f} FPS | det {det_ms:4.1f} ms | rec {rec_ms:4.1f} ms"
                              f"{' | idle' if idle else ''}", display.shape[0] - 35, (0, 255, 0))
                text(display, "Q: quit | Local processing", display.shape[0] - 12)
                cv2.imshow(window, display)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
            elif n % 30 == 0:
                print(f"{fps:4.1f} FPS | det {det_ms:4.1f} ms | rec {rec_ms:4.1f} ms", flush=True)

            if timing:
                timing.writerow([f"{now:.3f}", f"{det_ms if not skipped else 0:.2f}", f"{rec_ms:.2f}",
                                 f"{(time.perf_counter() - t_loop) * 1000:.2f}", len(faces), int(skipped)])
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        camera.close()
        if timing_file:
            timing_file.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
