# plaka-ocr

A small, no-nonsense **Turkish license-plate reading** pipeline.

It does two things, each as a standalone script with command-line paths (nothing
is hard-coded, so you can point it at any folder):

1. **Detect & crop** plates from full images with a YOLO model → `detect_crop.py`
2. **Read** the cropped plates with [`fast-plate-ocr`](https://github.com/ankandrew/fast-plate-ocr) → `read_plates.py`

The reader validates every result against the Turkish plate format
(`^\d{2}[A-Z]{1,3}\d{2,4}$`) and reports a per-character confidence.

![Annotated plate crop reading 10APL513 at 0.97 confidence](examples/sample_result.jpg)

*Stage 2 output: the reading is drawn on a header band (green = valid TR format),
with mean per-character confidence in parentheses.*

---

## Why fast-plate-ocr?

I benchmarked three OCR engines on the **same 95 plate crops** (cut by the YOLO
detector). fast-plate-ocr won clearly:

| Engine          | Valid reads | Notes                                             |
| --------------- | ----------- | ------------------------------------------------- |
| EasyOCR         | 10 / 95     | Frequent character errors (`63ALE314 → 63AE314`). |
| PaddleOCR       | 52 / 95     | Accurate on sharp frames, blank when unsure.      |
| **fast-plate-ocr** | **74 / 95** | **Best. Selected.**                            |

**Speed (CPU only, 20 cores):** ~455 plates/s one-by-one (2.2 ms/plate), ~710
plates/s batched — roughly 15× a 30 fps real-time target, leaving the GPU free
for the detector.

**How the reader works:** an end-to-end recognition model (no detection) with a
lightweight MobileViT-v2 backbone. It treats the plate as a fixed number of
character slots and predicts all characters in a single forward pass (no
sequential decoding), which is why it is fast. The weights are a single ~5 MB
ONNX file, downloaded automatically on first run.

---

## Install

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

`ultralytics` is only needed for Stage 1 (detection). If you already have plate
crops, you can install just `fast-plate-ocr[onnx] opencv-python numpy`.

---

## Usage

### Stage 1 — detect & crop (needs a YOLO `.pt`)

```bash
python detect_crop.py \
    --model    models/best.pt \
    --source   path/to/images \
    --crops    out/crops \
    --annotated out/annotated \
    --plate-class 1        # class index of the plate in your model
```

- `--imgsz 1280` by default — plates are small, so high resolution helps.
- Annotated images (boxes drawn) go to `--annotated`, tight plate crops to `--crops`.

### Stage 2 — read the crops

```bash
# a whole folder
python read_plates.py out/crops --out out/reads

# or a single image (try the bundled example)
python read_plates.py examples/sample_plate.jpg
```

Output is a console table plus annotated images (reading burned into a header
band, green = valid TR format, red = not):

```
FILE                         RAW              CLEAN          TR?    CONF
------------------------------------------------------------------------------
sample_plate.jpg             63ALE314         63ALE314       OK     0.94
------------------------------------------------------------------------------
Valid TR-format plates: 1/1
```

---

## Important notes for integration

1. **The reader always invents a plate — it never returns empty.** Even on an
   unreadable crop it will guess, but `char_probs` confidence drops:
   - correct read ≈ `0.95`
   - hallucination ≈ `0.40 – 0.60`
2. So **filtering is mandatory**:
   - confidence threshold (e.g. `mean(char_probs) > 0.85`)
   - TR format regex: `^\d{2}[A-Z]{1,3}\d{2,4}$`
   - temporal voting: 3+ identical reads for the same vehicle ID = confirmed
3. **Input must be grayscale (1 channel).** If you pass a file path the library
   converts it for you; if you pass a numpy array, do `cv2.cvtColor(BGR2GRAY)` first.

### Minimal snippet

```python
from fast_plate_ocr import LicensePlateRecognizer

ocr = LicensePlateRecognizer("global-plates-mobile-vit-v2-model", device="cpu")
pred = ocr.run(gray_plate_crop, return_confidence=True)[0]
text = pred.plate        # e.g. "63ALE314"
conf = pred.char_probs   # per-character probability (take the mean)
```

---

## Notes

- Weights (`.pt` / `.onnx`) and datasets are intentionally **not** committed — see
  `.gitignore`. Bring your own YOLO detector for Stage 1; the reader downloads its
  model automatically.
- Originally built for the license-plate branch of a TEKNOFEST 2026 (5G smart road
  safety) project. Fine-tuning the reader on Turkish crops is possible but was not
  needed to hit target accuracy.

## License

MIT — see [LICENSE](LICENSE).
