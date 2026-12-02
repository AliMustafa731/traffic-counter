
import argparse

import ultralytics
import cv2
from ultralytics import solutions


def parse_args():
    parser = argparse.ArgumentParser(
        description="Detect, track, and count vehicles in a video.",
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Path to the input video file.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to write the annotated output video.",
    )
    parser.add_argument(
        "--model",
        default="./model.pt",
        help="Path to the YOLO model weights (default: %(default)s).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    ultralytics.checks()

    cap = cv2.VideoCapture(args.source)
    assert cap.isOpened(), "Error reading video file"

    w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH,
                                           cv2.CAP_PROP_FRAME_HEIGHT,
                                           cv2.CAP_PROP_FPS))

    # Video writer
    video_writer = cv2.VideoWriter(args.output,
                                   cv2.VideoWriter_fourcc(*"mp4v"),
                                   fps, (w, h))

    # Define region points
    region_points = [(0, int(h//3)), (1080, int(h//3))]  # For line counting

    # Init ObjectCounter
    counter = solutions.ObjectCounter(
        show=True,
        show_conf=False,
        show_labels=True,
        region=region_points,
        model=args.model,
    )

    # Process video
    while cap.isOpened():
        success, im0 = cap.read()

        if not success:
            print("Video frame is empty or video processing has been successfully completed.")
            break

        results = counter(im0)  # count the objects

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

        video_writer.write(results.plot_im)   # write the video frames

    cap.release()   # Release the capture
    video_writer.release()


if __name__ == "__main__":
    main()
