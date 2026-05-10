# Modified code with alert sound every 3 seconds added
# (Full updated script below)

import argparse
import os
import sys
from pathlib import Path
import time
import cv2
import numpy as np
import pandas as pd
import subprocess

# Animal classes from the COCO dataset to filter detections
ANIMAL_CLASSES = {
    "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe"
}

def load_classes(names_path):
    try:
        with open(names_path, "r") as f:
            return [line.strip() for line in f.readlines()]
    except FileNotFoundError:
        print(f"Error: Class names file not found at {names_path}")
        sys.exit(1)

def get_output_layers(net):
    layer_names = net.getLayerNames()
    unconnected_layers = net.getUnconnectedOutLayers()
    return [layer_names[i - 1] for i in unconnected_layers.flatten()]

def draw_label(img, text, left, top):
    font = cv2.FONT_HERSHEY_SIMPLEX
    label_size, _ = cv2.getTextSize(text, font, 0.5, 1)
    top = max(top, label_size[1])
    cv2.rectangle(img, (left, top - label_size[1] - 6),
                  (left + label_size[0] + 6, top), (0, 0, 0), cv2.FILLED)
    cv2.putText(img, text, (left + 3, top - 3),
                font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

def detect_on_frame(frame, net, out_layers, classes,
                    conf_thresh=0.5, nms_thresh=0.4, only_animals=True):
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (608, 608), swapRB=True, crop=False)
    net.setInput(blob)
    outs = net.forward(out_layers)

    class_ids, confidences, boxes = [], [], []

    for out in outs:
        for det in out:
            scores = det[5:]
            class_id = int(np.argmax(scores))
            conf = float(scores[class_id])

            if conf > conf_thresh:
                class_name = classes[class_id]
                if only_animals and class_name not in ANIMAL_CLASSES:
                    continue

                cx, cy = int(det[0] * w), int(det[1] * h)
                width, height = int(det[2] * w), int(det[3] * h)
                left = max(0, int(cx - width/2))
                top = max(0, int(cy - height/2))

                boxes.append([left, top, width, height])
                confidences.append(conf)
                class_ids.append(class_id)

    idxs = cv2.dnn.NMSBoxes(boxes, confidences, conf_thresh, nms_thresh)
    detections = []

    if len(idxs) > 0:
        for i in idxs.flatten():
            left, top, width, height = boxes[i]
            name = classes[class_ids[i]]
            conf = confidences[i]
            detections.append((name, conf, (left, top, width, height)))
            cv2.rectangle(frame, (left, top), (left + width, top + height), (0, 255, 0), 2)
            draw_label(frame, f"{name} {conf:.2f}", left, top)

    return frame, detections


def main():
    parser = argparse.ArgumentParser(description="YOLOv4 Animal Detection with alert.")
    parser.add_argument("--source", required=True, help="Video file path or '0' for webcam.")
    parser.add_argument("--cfg", default="models/yolov4.cfg")
    parser.add_argument("--weights", default="models/yolov4.weights")
    parser.add_argument("--names", default="models/coco.names")
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--nms", type=float, default=0.4)
    parser.add_argument("--save-vid", action="store_true")
    parser.add_argument("--no-filter", action="store_true")
    parser.add_argument("--detect-every", type=int, default=5)
    args = parser.parse_args()

    exp_dir = Path("runs/detect")
    exp_dir.mkdir(parents=True, exist_ok=True)
    out_dir = exp_dir / f"exp_{int(time.time())}"
    out_dir.mkdir(parents=True, exist_ok=True)

    classes = load_classes(args.names)
    net = cv2.dnn.readNetFromDarknet(args.cfg, args.weights)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)

    out_layers = get_output_layers(net)

    source = args.source
    use_cam = source.isdigit()
    cap = cv2.VideoCapture(int(source) if use_cam else source)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps < 1:
        fps = 25

    frames_for_3sec = int(fps * 3)

    writer = None
    if args.save_vid:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if w == 0 or h == 0:
            w, h = 1280, 720
        writer = cv2.VideoWriter(str(out_dir / "output.mp4"), fourcc, fps, (w, h))

    rows = []
    frame_idx = 0
    animal_visible_frames = 0
    last_detections = []

    # *** NEW: timer for alert every 3 seconds (Mac + Windows + Linux compatible) *** ***
    last_alert_time = time.time()

    print(f"Starting detection (FPS: {fps:.2f}).")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        current_dets = []

        if frame_idx % args.detect_every == 0:
            frame, current_dets = detect_on_frame(
                frame, net, out_layers, classes,
                conf_thresh=args.conf,
                nms_thresh=args.nms,
                only_animals=not args.no_filter
            )
            last_detections = current_dets
        else:
            current_dets = last_detections
            for name, conf, (left, top, width, height) in current_dets:
                cv2.rectangle(frame, (left, top), (left + width, top + height), (0, 255, 0), 2)
                draw_label(frame, f"{name} {conf:.2f}", left, top)

        # -------------------------------------------------------
        #  NEW FEATURE: Play alert sound EVERY 3 seconds ALWAYS
        # -------------------------------------------------------
        if time.time() - last_alert_time >= 3:
            if sys.platform.startswith('darwin'):
                subprocess.run(["afplay", "/System/Library/Sounds/Ping.aiff"], check=False)
            elif sys.platform.startswith('win'):
                try:
                    import winsound
                    winsound.Beep(1000, 300)
                except:
                    pass
            else:
                sys.stdout.write('\a'); sys.stdout.flush()

            last_alert_time = time.time()
        # -------------------------------------------------------

        # Old logic kept as-is (no modifications)
        if len(current_dets) > 0:
            animal_visible_frames += 1
            if animal_visible_frames >= frames_for_3sec:
                print(f"[ALERT] Animal visible for 3 sec at frame {frame_idx}")
                animal_visible_frames = 0
        else:
            animal_visible_frames = 0

        counts = {}
        for name, _, _ in current_dets:
            counts[name] = counts.get(name, 0) + 1
        rows.append({"frame": frame_idx, **counts})

        cv2.imshow("YOLOv4 Animal Detection", frame)
        if writer:
            writer.write(frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    if writer: writer.release()
    cv2.destroyAllWindows()

    if rows:
        df = pd.DataFrame(rows).fillna(0).astype(int)
        df.to_csv(out_dir / "counts.csv", index=False)

if __name__ == "__main__":
    main()
