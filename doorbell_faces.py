#!/usr/bin/env python3
"""Local YuNet/SFace enrollment and recognition for Raspberry Pi 4.

Put this file in ~/offline-doorbell beside models/. Run --help for commands.
Only embeddings are stored; no photographs or network requests are made.
This is a recognition prototype, with no liveness check or door actuator.
"""

import argparse
from pathlib import Path
import re
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "faces"
DETECTOR = ROOT / "models" / "face_detection_yunet_2023mar.onnx"
RECOGNIZER = ROOT / "models" / "face_recognition_sface_2021dec.onnx"
MIN_FACE = 80


def unit(vector):
    vector = np.asarray(vector, dtype=np.float32).reshape(-1).copy()
    norm = float(np.linalg.norm(vector))
    if not np.all(np.isfinite(vector)) or norm < 1e-8:
        raise ValueError("Invalid face embedding; capture another sample.")
    return vector / norm


def gallery():
    names, templates = [], []
    for path in sorted(DATA.glob("*.npz")):
        with np.load(path, allow_pickle=False) as saved:
            name = str(saved["name"].item())
            samples = np.asarray(saved["samples"], dtype=np.float32)
        if samples.ndim != 2 or samples.shape[1] != 128 or len(samples) == 0:
            raise ValueError(f"Invalid enrollment file: {path}")
        normalized = np.stack([unit(row) for row in samples])
        names.append(name)
        templates.append(unit(normalized.mean(axis=0)))
    return names, np.stack(templates) if templates else np.empty((0, 128))


def match(embedding, names, templates, threshold):
    scores = templates @ unit(embedding)
    best = int(np.argmax(scores))
    score = float(np.clip(scores[best], -1.0, 1.0))
    return (names[best] if score >= threshold else "Unknown"), score


def save_samples(path, name, samples):
    DATA.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as output:
        np.savez_compressed(output, name=np.array(name), samples=np.stack(samples))
    temporary.replace(path)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    enroll = commands.add_parser("enroll", help="Save one person's face examples")
    enroll.add_argument("--name", required=True, help='Example: --name "Hanosh"')
    enroll.add_argument("--samples", type=int, default=5)
    enroll.add_argument("--replace", action="store_true", help="Replace this person's samples")
    run = commands.add_parser("run", help="Recognize enrolled people in live video")
    run.add_argument("--threshold", type=float, default=0.45,
                     help="Cosine cutoff, default 0.45; calibrate using separate trials")
    return parser, parser.parse_args()


def main():
    parser, args = arguments()
    destination = None
    names, templates = [], None
    if args.command == "enroll":
        args.name = args.name.strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,39}", args.name):
            parser.error("Use a name of 1-40 ASCII letters, digits, spaces, _ or -.")
        if not 3 <= args.samples <= 30:
            parser.error("Choose between 3 and 30 enrollment samples.")
        slug = re.sub(r"[ _-]+", "_", args.name.casefold())
        destination = DATA / f"{slug}.npz"
        if destination.exists() and not args.replace:
            parser.error("This name is already enrolled. Use --replace to re-enroll.")
    else:
        if not 0 < args.threshold <= 1:
            parser.error("Threshold must be greater than 0 and at most 1.")
        names, templates = gallery()
        if not names:
            parser.error('No enrolled people. First run: enroll --name "Hanosh"')
        print("Enrolled people:", ", ".join(names))
        print(f"Cosine cutoff: {args.threshold:.3f}; scores are not probabilities.")

    for model in (DETECTOR, RECOGNIZER):
        if not model.is_file():
            parser.error(f"Download the missing model first: {model}")

    # Import hardware libraries after parsing, so --help works off the Pi too.
    import cv2
    from picamera2 import Picamera2

    detector = cv2.FaceDetectorYN.create(str(DETECTOR), "", (640, 480), 0.85, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(str(RECOGNIZER), "")
    camera = Picamera2()
    samples = []
    last_capture = -float("inf")
    window = "Doorbell - " + args.command

    def embedding(frame, face):
        aligned = recognizer.alignCrop(frame, face)
        return unit(recognizer.feature(aligned))

    def text(image, message, position, color=(255, 255, 255)):
        cv2.putText(image, message, position, cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 0), 3)
        cv2.putText(image, message, position, cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, color, 1)

    try:
        camera.configure(camera.create_video_configuration(
            main={"size": (640, 480), "format": "RGB888"}))
        camera.start()
        time.sleep(2)
        print("Click the video window for keyboard controls. Q quits.")
        if args.command == "enroll":
            print("Only the person being enrolled should be visible.")
            print("Press SPACE for each sample, changing your pose slightly between samples.")

        while True:
            frame = camera.capture_array("main")
            detector.setInputSize((frame.shape[1], frame.shape[0]))
            _, detected = detector.detect(frame)
            faces = [] if detected is None else detected
            display = frame.copy()  # Never run recognition on drawn boxes or labels.
            valid = (len(faces) == 1 and min(faces[0][2:4]) >= MIN_FACE)

            if args.command == "enroll":
                text(display, f"{args.name}: {len(samples)}/{args.samples} samples", (10, 25))
                if len(faces) != 1:
                    prompt = "Show exactly one face"
                elif not valid:
                    prompt = "Move closer to the camera"
                else:
                    prompt = "SPACE: capture | Q: cancel"
                text(display, prompt, (10, 50))
                for face in faces:
                    x, y, w, h = map(int, face[:4])
                    cv2.rectangle(display, (x, y), (x+w, y+h), (0, 255, 255), 2)
            else:
                text(display, f"Faces: {len(faces)} | Q: quit", (10, 25))
                if not len(faces):
                    text(display, "No face detected", (10, 50))
                for face in faces:
                    x, y, w, h = map(int, face[:4])
                    if min(w, h) < MIN_FACE:
                        label, color = "Move closer", (0, 255, 255)
                    else:
                        name, score = match(embedding(frame, face), names, templates, args.threshold)
                        label = f"{name} | similarity {score:.2f}"
                        color = (0, 0, 255) if name == "Unknown" else (0, 255, 0)
                    cv2.rectangle(display, (x, y), (x+w, y+h), color, 2)
                    text(display, label, (max(0, x), max(65, y-8)), color)

            cv2.imshow(window, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                if args.command == "enroll":
                    print("Enrollment cancelled; no changes saved.")
                break
            if args.command == "enroll" and key == ord(" ") and valid:
                if time.monotonic() - last_capture < 0.8:
                    continue
                samples.append(embedding(frame, faces[0]))
                last_capture = time.monotonic()
                print(f"Captured {len(samples)}/{args.samples}")
                if len(samples) == args.samples:
                    save_samples(destination, args.name, samples)
                    print(f"Saved {args.name} to {destination}")
                    break
    except KeyboardInterrupt:
        print("Stopped. Incomplete enrollment was not saved.")
    finally:
        camera.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
