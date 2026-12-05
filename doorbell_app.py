#!/usr/bin/env python3
"""Offline doorbell visitor confirmation, on-screen alerts and CSV logging.

Keep beside doorbell_faces.py and the existing models/ and data/ folders.
One visitor at a time: a visit ends after five seconds with no detected face.
The default three-frame confirmation and 20-second cooldown are tunable.
"""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import time

from doorbell_faces import DETECTOR, RECOGNIZER, MIN_FACE, gallery, match, unit

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "logs" / "visitors.csv"


class VisitorState:
    """Confirm consecutive labels; emit at most one event per visit."""

    def __init__(self, confirm_frames=3, absence=5.0, cooldown=20.0):
        self.confirm_frames = confirm_frames
        self.absence = absence
        self.cooldown = cooldown
        self.candidate = None
        self.count = 0
        self.empty_since = None
        self.last_event = -float("inf")
        self.logged_name = None

    def update(self, label, score, face_present, now):
        if not face_present:
            self.candidate, self.count = None, 0
            if self.empty_since is None:
                self.empty_since = now
            if now - self.empty_since >= self.absence:
                self.logged_name = None
            return None

        self.empty_since = None
        if self.logged_name is not None:
            return None
        # Multiple faces or a face too small to evaluate are not "Unknown".
        if label is None:
            self.candidate, self.count = None, 0
            return None
        if label == self.candidate:
            self.count += 1
        else:
            self.candidate, self.count = label, 1
        if self.count >= self.confirm_frames and now - self.last_event >= self.cooldown:
            self.logged_name = label
            self.last_event = now
            return label, score
        return None


def append_event(name, score):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    header_needed = not LOG.exists() or LOG.stat().st_size == 0
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with LOG.open("a", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        if header_needed:
            writer.writerow(["timestamp_utc", "visitor", "similarity_at_confirmation"])
        writer.writerow([stamp, name, f"{score:.4f}"])
    print(f"[{stamp}] VISITOR: {name} | similarity {score:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--confirm-frames", type=int, default=3)
    parser.add_argument("--absence", type=float, default=5.0)
    parser.add_argument("--cooldown", type=float, default=20.0)
    args = parser.parse_args()
    if not 0 < args.threshold <= 1:
        parser.error("Threshold must be greater than 0 and at most 1.")
    if args.confirm_frames < 1 or args.absence <= 0 or args.cooldown < 0:
        parser.error("Use at least one confirmation frame, absence > 0, cooldown >= 0.")

    names, templates = gallery()
    if not names:
        parser.error('First enroll a person: python3 doorbell_faces.py enroll --name "Hanosh"')
    for model in (DETECTOR, RECOGNIZER):
        if not model.is_file():
            parser.error(f"Missing model: {model}")

    import cv2
    from picamera2 import Picamera2

    detector = cv2.FaceDetectorYN.create(str(DETECTOR), "", (640, 480), 0.85, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(str(RECOGNIZER), "")
    state = VisitorState(args.confirm_frames, args.absence, args.cooldown)
    camera = Picamera2()
    window = "Offline Smart Doorbell"

    def text(image, message, y, color=(255, 255, 255)):
        cv2.putText(image, message, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(image, message, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

    try:
        camera.configure(camera.create_video_configuration(
            main={"size": (640, 480), "format": "RGB888"}))
        camera.start()
        time.sleep(2)
        print("Enrolled:", ", ".join(names))
        print(f"Log: {LOG}")
        print("Click the video window and press Q to quit.")
        print("One visitor at a time. All recognition and logs stay on this Pi.")

        while True:
            frame = camera.capture_array("main")
            detector.setInputSize((frame.shape[1], frame.shape[0]))
            _, detected = detector.detect(frame)
            faces = [] if detected is None else detected
            display = frame.copy()
            label, score = None, None
            detail = "Waiting for a visitor"

            if len(faces) > 1:
                detail = "Multiple faces: show one visitor at a time"
            elif len(faces) == 1:
                face = faces[0]
                if min(face[2:4]) < MIN_FACE:
                    detail = "Move closer for recognition"
                else:
                    aligned = recognizer.alignCrop(frame, face)
                    feature = unit(recognizer.feature(aligned))
                    label, score = match(feature, names, templates, args.threshold)
                    detail = f"Current: {label} | similarity {score:.2f}"

            # Decision time is measured after inference, using a monotonic clock.
            now = time.monotonic()
            event = state.update(label, score, bool(len(faces)), now)
            if event is not None:
                append_event(*event)

            for face in faces:
                x, y, w, h = map(int, face[:4])
                color = (0, 255, 255)
                if len(faces) == 1 and label is not None:
                    color = (0, 0, 255) if label == "Unknown" else (0, 255, 0)
                cv2.rectangle(display, (x, y), (x+w, y+h), color, 2)

            if state.logged_name is not None:
                message = ("Unknown visitor detected" if state.logged_name == "Unknown"
                           else f"Welcome, {state.logged_name}!")
                text(display, message, 25, (0, 255, 255))
                text(display, "Visit logged. Clear the view to end this visit.", 50)
            else:
                text(display, "Offline Smart Doorbell", 25)
                text(display, detail, 50)
                if label is not None:
                    remaining = max(0, args.cooldown - (now - state.last_event))
                    if remaining > 0:
                        text(display, f"Cooldown: {remaining:.0f}s", 75)
                    else:
                        progress = min(state.count, args.confirm_frames)
                        text(display, f"Confirming: {progress}/{args.confirm_frames}", 75)

            text(display, "Q: quit | Local processing", display.shape[0] - 12)
            cv2.imshow(window, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        camera.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
