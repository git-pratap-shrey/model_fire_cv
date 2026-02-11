# 🔥 Fire & Smoke Detection (YOLOv8)

Real-time fire and smoke detection using a custom-trained YOLOv8 model with OpenCV.

## Features
- Detects **fire** and **smoke** in video feeds or webcam
- Persistence logic — alerts only after **60 consecutive frames** of both fire + smoke to reduce false positives
- Visual bounding boxes and on-screen alert overlay

## Setup

```bash
pip install ultralytics opencv-python
```

## Download Videos

Test videos are not included in the repo due to size. Download them from the links in [`video_links.txt`](video_links.txt) and place them in this folder.

## Usage

```bash
# Run with a specific video
python detectsmofire.py video.mp4

# Run with webcam
python detectsmofire.py 0

# Auto-detect .mp4 files in folder
python detectsmofire.py
```

Press **`q`** to quit the detection window.

## Model

Trained YOLOv8 model (`runs/detect/train2/weights/best.pt`) — detects two classes:
- `0` — Fire
- `1` — Smoke
