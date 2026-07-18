"""
Stage 2 — Read cropped license plates with fast-plate-ocr.

Takes a single image or a folder of plate crops and:
  - prints a table of raw reading / cleaned text / TR-format check / confidence
  - writes annotated images (text burned in) to the output folder

All paths are command-line arguments, so nothing is hard-coded.

Example:
    python read_plates.py out/crops --out out/reads
    python read_plates.py single_plate.jpg
"""
import os
import re
import argparse
import glob

import cv2
import numpy as np
from fast_plate_ocr import LicensePlateRecognizer

# Turkish plates only use these letters (no Q, W, X, and no Turkish-specific glyphs).
ALLOWLIST = set("ABCDEFGHIJKLMNOPRSTUVYZ0123456789")
TR_PLATE_RE = re.compile(r"^\d{2}[A-Z]{1,3}\d{2,4}$")
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def clean(text):
    """Normalise a raw reading into a plate-shaped string."""
    t = (text or "").upper().replace(" ", "").replace("-", "").replace("_", "")
    t = "".join(c for c in t if c in ALLOWLIST)
    if t.startswith("TR"):
        t = t[2:]
    return t


def annotate(img, cleaned, conf, valid):
    """Return a copy of img with the reading drawn on a header band."""
    h, w = img.shape[:2]
    scale = max(1.0, 320 / max(w, 1))
    img2 = cv2.resize(img, (int(w * scale), int(h * scale)),
                      interpolation=cv2.INTER_CUBIC)
    band = 46
    color = (0, 150, 0) if valid else (0, 0, 200)  # green if valid, red otherwise
    out = 255 * np.ones((img2.shape[0] + band, img2.shape[1], 3), dtype="uint8")
    out[band:, :] = img2
    cv2.putText(out, f"{cleaned or '???'}  ({conf:.2f})", (6, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    return out


def collect(path):
    """Return a sorted list of image paths from a file or a folder."""
    if os.path.isfile(path):
        return [path]
    files = []
    for ext in IMG_EXT:
        files += glob.glob(os.path.join(path, f"*{ext}"))
        files += glob.glob(os.path.join(path, f"*{ext.upper()}"))
    return sorted(files)


def parse_args():
    p = argparse.ArgumentParser(description="Read license plate crops with fast-plate-ocr.")
    p.add_argument("input", help="A plate image, or a folder of plate crops.")
    p.add_argument("--out", default="out/reads",
                   help="Folder for annotated result images.")
    p.add_argument("--model", default="global-plates-mobile-vit-v2-model",
                   help="fast-plate-ocr model hub name.")
    p.add_argument("--device", default="auto", help="'auto', 'cpu' or 'cuda'.")
    return p.parse_args()


def main():
    args = parse_args()
    images = collect(args.input)
    if not images:
        print("No images found.")
        raise SystemExit(1)

    os.makedirs(args.out, exist_ok=True)
    print(f"Loading fast-plate-ocr ({args.model})...")
    ocr = LicensePlateRecognizer(args.model, device=args.device)
    print(f"Ready. Testing {len(images)} image(s).\n")

    ok = 0
    print(f"{'FILE':<28} {'RAW':<16} {'CLEAN':<14} {'TR?':<6} CONF")
    print("-" * 78)
    for p in images:
        img = cv2.imread(p)
        if img is None:
            continue
        preds = ocr.run(p, return_confidence=True)
        if preds:
            pred = preds[0]
            raw = pred.plate
            # mean per-character confidence
            try:
                conf = float(np.mean(pred.char_probs))
            except Exception:
                conf = 0.0
        else:
            raw, conf = "", 0.0
        cleaned = clean(raw)
        valid = bool(TR_PLATE_RE.match(cleaned))
        if valid:
            ok += 1
        flag = "OK" if valid else "-"
        name = os.path.basename(p)[:27]
        print(f"{name:<28} {str(raw)[:15]:<16} {cleaned[:13]:<14} {flag:<6} {conf:.2f}")
        cv2.imwrite(os.path.join(args.out, os.path.basename(p)),
                    annotate(img, cleaned, conf, valid))

    print("-" * 78)
    print(f"Valid TR-format plates: {ok}/{len(images)}")
    print(f"Annotated images -> {args.out}")


if __name__ == "__main__":
    main()
