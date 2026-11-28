# Object Detector

Upload an image and the service finds and labels the objects in it, with a box around each one: what the object is and where it is. Boxes come back as JSON and the web page draws them on the image.

The model is **Ultralytics YOLO26n**. It starts from the COCO-pretrained weights and is **fine-tuned on your own classes** (never trained from scratch). Accuracy is measured as mAP at IoU 0.5, speed as frames per second (FPS), and the failures (small, hidden, overlapping objects) are collected and shown.

> **Status.** All code, tests, the web page and the LLD are written. The **fine-tuned weights and the real mAP / FPS numbers do not exist yet**: they come from running steps 2 to 5 below on your own labelled images. Until then the demo runs on the pretrained COCO model.

Team: [Team Leader Name & USN], [Team Members Names & USNs] | Guide: [Faculty Guide] | Mentor: [Industry Mentor] | [University Name]

## What is in this repository

| Path | What it is |
| :--- | :--- |
| `src/app.py` | FastAPI service: `POST /predict`, `GET /health`, serves the upload page |
| `src/validators.py` | Upload checks (type, size, real image) and threshold checks |
| `src/detector.py` | Loads the YOLO weights once, runs detection |
| `src/config.py`, `config.yaml` | All settings with defaults |
| `src/data_prep.py` | Roboflow YOLO export to `data/` train, val, test + `data.yaml` |
| `src/train.py` | Fine-tunes the pretrained model |
| `src/evaluate.py` | mAP at IoU 0.5, FPS on CPU and GPU, baseline comparison, writes `results/metrics.json` |
| `src/failures.py` | Finds missed objects and false positives, tags small and overlapping, saves pictures |
| `static/` | The upload page (HTML, JS, client-side checks) |
| `tests/` | Unit tests UT-01 to UT-19 plus extra tests (`pytest`, and `node` for the page) |
| `notebooks/train_colab.ipynb` | Steps 2 to 5 on a free Google Colab GPU |
| `docs/` | LLD, final report draft, slides |

## 1. Run the demo (works before any training)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn src.app:app --reload
```
Open http://127.0.0.1:8000. If `runs/finetune/weights/best.pt` does not exist, the service falls back to the pretrained `yolo26n.pt` (downloaded by Ultralytics on first use, so you need internet once) and labels the answers `yolo26n-pretrained`.

Try the API directly:
```bash
curl -F "file=@photo.jpg" -F "confidence=0.3" http://127.0.0.1:8000/predict
```
Interactive API page: http://127.0.0.1:8000/docs

## 2. Make your own dataset
1. Choose 3 to 5 everyday objects you can photograph yourself `[CLASSES: ____]`. Take a few hundred photos (avoid identifiable people).
2. Label them in [Roboflow](https://roboflow.com) with a box around each object and export in **YOLO** format.
3. Unzip the export into `raw_export/` (it must contain the images, the label `.txt` files and `data.yaml`).

## 3. Build the train / val / test folders
```bash
python -m src.data_prep --src raw_export
```
Splits 70 / 20 / 10 with seed 42 (`config.yaml`), writes `data/images`, `data/labels` and `data/data.yaml`. `data.yaml` holds an absolute path, so run this on the machine that trains.

## 4. Fine-tune (use a GPU, e.g. Google Colab)
```bash
python -m src.train
```
Or open `notebooks/train_colab.ipynb` in Colab and run it top to bottom. Best weights end up in `runs/finetune/weights/best.pt`.

## 5. Measure and look at the failures
```bash
python -m src.evaluate     # mAP@0.5, FPS (CPU and GPU), baseline  ->  results/metrics.json
python -m src.failures     # results/failures/*.jpg and results/failures.json
```
The baseline is the pretrained COCO model scored only on those of your classes whose names also exist in COCO (matched by name). If none match, `baseline_map50` is `null`. Report the machine you measured FPS on.

## 6. Run the tests
```bash
pytest -v                          # UT-01 to UT-19 and extras
node tests/js/validate.test.js     # the upload page's checks
```
Tests that need the real model or your trained weights skip themselves if those are missing.

## IoU / NMS (read this once)
The IoU threshold only has an effect when the model uses non-maximum suppression (NMS). The Ultralytics documentation has described YOLO26 in two ways: current English docs say prediction uses NMS by default and `nms=False` selects the NMS-free head; earlier versions of the docs describe the NMS-free head as the default and `end2end=False` as the way to get NMS. Which one you get depends on the installed version.

Run `pytest tests/test_detector.py::test_ut19_iou_setting_changes_results`. If it fails, your version ignores `iou`; add the right argument in `config.yaml`, for example:
```yaml
detect:
  extra_predict_args: {end2end: false}     # or {nms: true}, depending on your Ultralytics version
```
and pin the working version in `requirements.txt`.

## Settings
Everything lives in `config.yaml` (model weights and version, image size, confidence and IoU defaults, upload limits, split, seed, epochs, batch size, paths). The values marked "start" are starting values, tune them on the validation set.

## Not in this repository
No passwords or keys are needed. The raw dataset, `data/images`, `data/labels` and the `.pt` weights are in `.gitignore`: link the sources instead (COCO: https://cocodataset.org; own images: [own dataset link, if shared]).
GitHub repository: [GitHub repo link]
