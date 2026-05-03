# Real-Time Multi-Object Tracking & Scene Understanding

> Multi-object detection, tracking, and displacement analysis pipeline combining YOLOv8 with DeepSORT for persistent identity tracking and motion quantification.

---

## Overview

This project builds an end-to-end computer vision pipeline that goes beyond simple object detection — it tracks objects persistently across video frames, maintains unique identities through occlusions, and quantifies precise object displacement using geometric transformations.

The system combines:
- **YOLOv8** for real-time object detection across 15+ categories
- **DeepSORT** for persistent multi-object tracking with Re-ID features
- **Homography estimation** for scene-level displacement analysis
- **Visual analytics** for trajectory visualization and anomaly flagging

---

## Results

| Metric | Value |
|--------|-------|
| MOTA (Multi-Object Tracking Accuracy) | 87% |
| Inference speed | 30+ FPS |
| Object categories | 15+ |
| Displacement accuracy | Sub-pixel |
| Identity switches (IDS) | < 3% |

---

## Pipeline

```
Video Input (file / webcam / RTSP stream)
        │
        ▼
┌───────────────────────────────────────────────────┐
│              YOLOv8 Detection                      │
│  • Per-frame object detection                      │
│  • Bounding boxes + class + confidence             │
│  • 30+ FPS on GPU                                  │
└──────────────────────┬────────────────────────────┘
                       │
                       ▼
┌───────────────────────────────────────────────────┐
│              DeepSORT Tracker                      │
│  • Kalman filter for motion prediction             │
│  • Deep appearance features (Re-ID)                │
│  • Hungarian algorithm for assignment              │
│  • Persistent ID across occlusions                 │
└──────────────────────┬────────────────────────────┘
                       │
                       ▼
┌───────────────────────────────────────────────────┐
│          Displacement Analysis                     │
│  • Homography estimation (RANSAC)                  │
│  • Transformation matrix computation               │
│  • Per-object displacement vectors                 │
│  • Sub-pixel motion quantification                 │
└──────────────────────┬────────────────────────────┘
                       │
                       ▼
┌───────────────────────────────────────────────────┐
│           Visual Analytics Layer                   │
│  • Trajectory overlay (color-coded per ID)         │
│  • Heatmap of movement density                     │
│  • Anomaly detection (unusual motion patterns)     │
│  • Frame-by-frame exportable reports               │
└───────────────────────────────────────────────────┘
```

---

## Features

### Detection
- YOLOv8n/s/m model variants supported (trade-off speed vs accuracy)
- Custom fine-tuning pipeline for domain-specific objects
- Confidence thresholding and NMS tuning

### Tracking
- DeepSORT with deep appearance descriptor for robust Re-ID
- Handles occlusions, crossings, and temporary disappearances
- Configurable track lifetime and confirmation thresholds

### Displacement Analysis
- Computes homography between reference and current frames via RANSAC
- Applies perspective transformation to extract true-scale displacement
- Outputs per-object displacement vectors (magnitude + direction)
- Sub-pixel accuracy using corner refinement

### Visualization
- Real-time trajectory overlay with unique color per tracked ID
- Movement density heatmaps over time
- Anomaly flags for objects with unusual speed or direction changes
- Side-by-side original vs displaced position comparison

---

## Tech Stack

`Python` `PyTorch` `YOLOv8 (Ultralytics)` `DeepSORT` `OpenCV` `NumPy` `Matplotlib`

---

## Project Structure

```
real-time-multi-object-tracking/
├── src/
│   ├── detection/
│   │   ├── yolo_detector.py       # YOLOv8 inference wrapper
│   │   └── model_config.py        # Model variant selection
│   ├── tracking/
│   │   ├── deep_sort_tracker.py   # DeepSORT integration
│   │   └── kalman_utils.py        # Kalman filter helpers
│   ├── analysis/
│   │   ├── homography.py          # Homography estimation (RANSAC)
│   │   ├── displacement.py        # Displacement vector computation
│   │   └── anomaly.py             # Anomaly detection logic
│   ├── visualization/
│   │   ├── trajectory_overlay.py  # Real-time trajectory drawing
│   │   ├── heatmap.py             # Movement density heatmap
│   │   └── comparison_view.py     # Original vs displaced overlay
│   └── main.py                    # Entry point
├── configs/
│   └── tracker_config.yaml        # Detection/tracking thresholds
├── data/
│   └── sample_videos/             # Test videos
├── results/
│   ├── output_videos/             # Annotated output
│   ├── trajectories/              # Per-object trajectory CSVs
│   └── metrics.json               # MOTA, FPS, IDS metrics
├── notebooks/
│   ├── 01_detection_tuning.ipynb
│   ├── 02_tracking_eval.ipynb
│   └── 03_displacement_analysis.ipynb
└── README.md
```

---

## Setup

```bash
git clone https://github.com/rohitharavindra08/real-time-multi-object-tracking.git
cd real-time-multi-object-tracking
pip install -r requirements.txt

# Run on video file
python src/main.py --input data/sample_videos/test.mp4 --output results/output_videos/

# Run on webcam
python src/main.py --input 0 --display --save

# Run with displacement analysis
python src/main.py --input data/sample_videos/test.mp4 --displacement --heatmap

# Evaluate tracking metrics
python src/main.py --input data/sample_videos/test.mp4 --eval --gt data/annotations/
```

---

## Configuration

```yaml
# configs/tracker_config.yaml
detection:
  model: yolov8m.pt
  confidence_threshold: 0.5
  nms_iou_threshold: 0.45

tracking:
  max_age: 30              # frames before track deletion
  min_hits: 3              # detections before track confirmation
  iou_threshold: 0.3

displacement:
  ransac_threshold: 5.0
  min_match_count: 10

visualization:
  show_trajectories: true
  trajectory_length: 50    # frames of trail
  show_heatmap: false
```
