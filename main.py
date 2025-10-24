"""
Note:
Main runner for the Footfall Counter.
Usage:
    python main.py --source videos/input.mp4 --model yolov8n --line 300 --save outputs/result.mp4
    python main.py --source 0  # for webcam
"""

import argparse
import cv2
import time
import numpy as np
from ultralytics import YOLO
from tracker import TrackerWrapper
from counting import LineCounter

# Helper - This converts YOLO results to detection list

def yolo_results_to_detections(results, class_filter=0, conf_thresh=0.4):
    """
    results: ultralytics results object for a frame (single)
    class_filter: class id for person in COCO is 0 (person). Use 0 to only keep person detections.
    Returns: list of dicts: {'bbox': [x1,y1,x2,y2], 'confidence': float, 'class_id': int}
    """
    dets = []
    boxes = results.boxes
    if boxes is None:
        return dets
    for box in boxes:
        cls = int(box.cls.cpu().numpy().item())
        conf = float(box.conf.cpu().numpy().item())
        if conf < conf_thresh:
            continue
        if cls != class_filter:
            continue
        xyxy = box.xyxy.cpu().numpy().astype(int).flatten()
        x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
        dets.append({'bbox': [x1, y1, x2, y2], 'confidence': conf, 'class_id': cls})
    return dets

def draw_overlays(frame, tracks, line_y, counts, events):
    # Drawing The ROI line

    h, w = frame.shape[:2]
    cv2.line(frame, (0, line_y), (w, line_y), (0, 255, 255), 2)


    # Drawing the tracks

    for t in tracks:
        tid = t['track_id']
        x1, y1, x2, y2 = t['bbox']
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cx, cy = (int((x1+x2)/2), int((y1+y2)/2))
        cv2.putText(frame, f"ID:{tid}", (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
        cv2.circle(frame, (cx, cy), 3, (0,0,255), -1)


    # Drawing the  counts
    in_c, out_c = counts
    cv2.putText(frame, f"People IN: {in_c}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
    cv2.putText(frame, f"People OUT: {out_c}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)


    # Optionally show the recent events
    y = 90
    for ev in events[-5:]:
        cv2.putText(frame, f"{ev}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)
        y += 20
    return frame

def main(args):
    # Loading the YOLO model
    if args.model == 'yolov8n':
        model_name = 'yolov8n.pt'
    elif args.model == 'yolov8m':
        model_name = 'yolov8m.pt'
    else:
        model_name = args.model  # path

    print(f"Loading model {model_name} ...")
    model = YOLO(model_name)

    # Setup for the video capture
    source = args.source
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open source {source}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # Setup video writer if save requested
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(args.save, fourcc, fps, (width, height))

    # Initialize the tracker and counter;
    tracker = TrackerWrapper(max_age=30, n_init=2)
    line_counter = LineCounter(line_position=args.line)
    recent_events = []

    frame_idx = 0
    start_time = time.time()
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            # YOLO inference
            # ultralytics model can accept numpy BGR
            results = model(frame, show=False, conf=args.conf, verbose=False)
            # model returns sequence; get first result
            res = results[0]
            # Convert to detection list (persons only)
            detections = yolo_results_to_detections(res, class_filter=0, conf_thresh=args.conf)

            # Update tracker
            tracks = tracker.update_tracks(detections, frame)

            # Update counting
            events = line_counter.update(tracks)
            if events:
                recent_events.extend([f"ID {e['track_id']} -> {e['event']}" for e in events])
                # keep recent small
                recent_events = recent_events[-50:]

            counts = line_counter.get_counts()

            # Draw overlays
            out_frame = draw_overlays(frame, tracks, args.line, counts, recent_events)

            # Show
            cv2.imshow("Footfall Counter", out_frame)
            if writer:
                writer.write(out_frame)

            key = cv2.waitKey(1) & 0xFF
            # press q to quit
            if key == ord('q'):
                break

    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        elapsed = time.time() - start_time
        print(f"Processed {frame_idx} frames in {elapsed:.2f}s ({frame_idx/elapsed:.2f} FPS)")
        in_c, out_c = line_counter.get_counts()
        print("Final counts:")
        print("People IN:", in_c)
        print("People OUT:", out_c)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="0", help="Video source (0 for webcam or path to file)")
    parser.add_argument("--model", type=str, default="yolov8n", help="YOLO model: yolov8n | yolov8m | path/to/weights")
    parser.add_argument("--line", type=int, default=300, help="y coordinate for counting line")
    parser.add_argument("--save", type=str, default=None, help="Save output to file, e.g., outputs/result.mp4")
    parser.add_argument("--conf", type=float, default=0.5, help="Min confidence for YOLO detections")
    args = parser.parse_args()
    main(args)
