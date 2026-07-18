"""
Stage 1 — Detect & crop license plates from images with a YOLO model.

For every image in the source folder it:
  - saves an annotated copy (boxes drawn) to the annotated output folder
  - crops each detected plate and saves it to the crops folder

The YOLO prediction is trusted as-is (no ground-truth labels are used).
All paths are command-line arguments, so nothing is hard-coded.

Example:
    python detect_crop.py \
        --model models/best.pt \
        --source path/to/images \
        --crops out/crops \
        --annotated out/annotated
"""
import os
import argparse

import cv2
from ultralytics import YOLO

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def parse_args():
    p = argparse.ArgumentParser(description="Detect and crop license plates with YOLO.")
    p.add_argument("--model", required=True, help="Path to the YOLO weights (.pt).")
    p.add_argument("--source", required=True, help="Folder of input images.")
    p.add_argument("--crops", default="out/crops", help="Where to save plate crops.")
    p.add_argument("--annotated", default="out/annotated",
                   help="Where to save annotated images.")
    p.add_argument("--plate-class", type=int, default=1,
                   help="Class index that corresponds to the plate.")
    p.add_argument("--imgsz", type=int, default=1280,
                   help="Inference image size (plates are small -> use high res).")
    p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    p.add_argument("--pad", type=float, default=0.08,
                   help="Fractional padding added around each plate crop.")
    p.add_argument("--device", default="0", help="CUDA device index or 'cpu'.")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.crops, exist_ok=True)
    os.makedirs(args.annotated, exist_ok=True)

    model = YOLO(args.model)
    images = sorted(f for f in os.listdir(args.source)
                    if f.lower().endswith(IMG_EXT))
    print(f"{len(images)} images | model: {os.path.basename(args.model)} "
          f"| imgsz={args.imgsz}")

    total_plate = 0
    img_with_plate = 0

    for name in images:
        path = os.path.join(args.source, name)
        img = cv2.imread(path)
        if img is None:
            continue
        H, W = img.shape[:2]
        res = model.predict(path, imgsz=args.imgsz, conf=args.conf,
                            device=args.device, verbose=False)[0]

        # annotated image
        cv2.imwrite(os.path.join(args.annotated, name), res.plot())

        stem = os.path.splitext(name)[0]
        n = 0
        for box in res.boxes:
            if int(box.cls) != args.plate_class:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            bw, bh = x2 - x1, y2 - y1
            # add padding, clamp to image bounds
            x1 = max(0, int(x1 - bw * args.pad))
            y1 = max(0, int(y1 - bh * args.pad))
            x2 = min(W, int(x2 + bw * args.pad))
            y2 = min(H, int(y2 + bh * args.pad))
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            conf = float(box.conf)
            out = os.path.join(args.crops, f"{stem}_plate{n}_{conf:.2f}.jpg")
            cv2.imwrite(out, crop)
            n += 1
        total_plate += n
        if n:
            img_with_plate += 1

    print(f"Images containing a plate : {img_with_plate}/{len(images)}")
    print(f"Total plates cropped      : {total_plate}")
    print(f"Annotated -> {args.annotated}")
    print(f"Crops     -> {args.crops}")


if __name__ == "__main__":
    main()
