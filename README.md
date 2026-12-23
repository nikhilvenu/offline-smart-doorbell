# Offline Smart Doorbell

ECE 535 Project, Fall 2026
By Nikhil Venugopal, Sahil Gulati, and Hanosh Parakh

## Motivation
Most smart doorbells send video to the cloud, which costs money, adds latency, and raises privacy concerns. We built a doorbell that does all of its recognition on a Raspberry Pi, so nothing leaves the house and it still works without internet.

## Design Goals
- Run face detection and recognition fully on a Raspberry Pi 4
- Keep models small enough to run in real time on the Pi
- Tell apart known people from unknown visitors
- Log every visit with a timestamp

## How It Works
1. The Pi camera captures 640x480 frames in a background thread.
2. YuNet, a lightweight CNN face detector, finds the face and 5 landmarks (eyes, nose, mouth corners).
3. The landmarks are used to align and crop the face, and SFace turns it into a 128-d embedding.
4. The embedding is compared to each enrolled person using cosine similarity (threshold 0.45).
5. If the same label holds for 3 frames in a row, the visit is logged to `logs/visitors.csv` as a name or "Unknown".

## Hardware / Software
Hardware: Raspberry Pi 4, Pi camera module (IMX219)
Software: Python, OpenCV 4.10 (DNN module), Picamera2, NumPy. Models are ONNX files from the OpenCV model zoo.

## Files
- `doorbell_faces.py`: enrollment and live recognition
- `doorbell_app.py`: original app with visitor confirmation, cooldown, and CSV logging
- `doorbell_fast.py`: optimized version of the app (same behavior, about 4x faster)
- `bench.py`: benchmarks fp32 vs int8 models at different detection sizes
- `detect_faces.py`: detection-only test script
- `models/`: YuNet and SFace models (fp32 and int8)
- `make_figures.py`: makes the graphs in our report from the files in `logs/`
- `logs/`: benchmark, timing, and similarity score results

Face embeddings and the visitor log stay on the Pi and are not in this repo.

## Running It
Enroll a person (only them in view, press SPACE for each sample):

    python3 doorbell_faces.py enroll --name "Nikhil" --samples 10

Run the optimized doorbell:

    python3 doorbell_fast.py --det-int8

Add `--stats` to save per-frame timings to `logs/timing.csv`, or run `python3 bench.py` to benchmark the models.

## Optimization
Profiling on the Pi showed face detection was the bottleneck, taking about 98 ms out of a 115 ms frame. What we changed:
- Run YuNet on a 320x240 frame instead of 640x480, then scale the landmarks back up so SFace still uses the full-res face
- Use the int8 quantized YuNet model (8-bit weights instead of 32-bit floats)
- Capture camera frames in a separate thread so inference never waits
- Skip recognition once a visitor has already been logged
- Only run detection every 3rd frame when nobody has been at the door for 2 seconds

We also tested int8 SFace, but it wasn't faster on the Pi and its embeddings drifted from the fp32 version, so we kept SFace in fp32.

| | Baseline | Optimized |
|---|---|---|
| Time per frame | 114.7 ms | 27.0 ms (4.2x faster) |
| Face detection | 98.2 ms | 26.2 ms |
| Frame rate | 8.7 FPS | 27.3 FPS (camera max is 30) |
| Detector model size | 228 KB | 99 KB |
| Similarity for same person | 0.832 | 0.832 |

## Team Responsibilities
- Setup (Pi, camera, OS, dependencies): Sahil
- Software (main pipeline and integration): Nikhil, Hanosh
- Networking (alerts/notifications): Nikhil, Sahil
- Writing (README, report, documentation): Nikhil, Hanosh
- Research (models, datasets, papers): Hanosh
- Algorithm design (detection and embedding matching, evaluation): Nikhil, Sahil

## References
- Howard et al., MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications, https://arxiv.org/abs/1704.04861
- Wu et al., YuNet: A Tiny Millisecond-level Face Detector, 2023
- Zhong et al., SFace: Sigmoid-Constrained Hypersphere Loss for Robust Face Recognition, 2021
- OpenCV Model Zoo, https://github.com/opencv/opencv_zoo
