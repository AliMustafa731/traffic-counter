# Traffic Counter

A computer vision application that detects, tracks, and counts traffic in real time, using a YOLO26 object detection model fine-tuned on the VisDrone dataset and the ByteTrack algorithm for tracking.

![preview image](publicc/preview.jpeg)

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```bash
python -m pip install -r requirements.txt
```

The pretrained model is not included in this repository because of its size. Download `model.pt` from the releases page and place it in `training/`.

## Usage

1. Open `src/main.py` and set the input and output video paths:

   ```python
   cap = cv2.VideoCapture("path/to/input.mp4")
   video_writer = cv2.VideoWriter("path/to/output.mp4", ...)
   ```

2. Run the script from the `src/` directory so the relative model path resolves:

   ```bash
   cd src
   python main.py
   ```

Press `q` to stop. Adjust `region_points` in `src/main.py` to move the counting line.

To retrain the model, see `training/training.ipynb`.
