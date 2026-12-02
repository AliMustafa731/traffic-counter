
import ultralytics
import cv2
from ultralytics import solutions

ultralytics.checks()

cap = cv2.VideoCapture("path/to/input.mp4")
assert cap.isOpened(), "Error reading video file"

w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH,
                                       cv2.CAP_PROP_FRAME_HEIGHT,
                                       cv2.CAP_PROP_FPS))

# Video writer
video_writer = cv2.VideoWriter("path/to/output.mp4",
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
    model="../training/model.pt",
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
