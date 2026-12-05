from pathlib import Path
import time

import cv2
from picamera2 import Picamera2


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = (
    PROJECT_DIR / "models" / "face_detection_yunet_2023mar.onnx"
)

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

# YuNet finds faces and their facial landmarks.
detector = cv2.FaceDetectorYN.create(
    str(MODEL_PATH),
    "",
    (640, 480),
    0.8,       # Detection score threshold
    0.3,       # Suppress overlapping detections
    5000,
)

camera = Picamera2()

try:
    # Picamera2's RGB888 format provides BGR bytes for OpenCV.
    config = camera.create_video_configuration(
        main={"size": (640, 480), "format": "RGB888"}
    )
    camera.configure(config)
    camera.start()
    time.sleep(2)

    print("Face detection running. Click the video and press Q to quit.")

    while True:
        frame = camera.capture_array("main")

        height, width = frame.shape[:2]
        detector.setInputSize((width, height))
        _, faces = detector.detect(frame)

        count = 0 if faces is None else len(faces)

        if faces is not None:
            for face in faces:
                x, y, w, h = map(int, face[:4])

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2,
                )

        cv2.putText(
            frame,
            f"Faces detected: {count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

        cv2.imshow("Offline Doorbell - Face Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except KeyboardInterrupt:
    pass

finally:
    camera.close()
    cv2.destroyAllWindows()
