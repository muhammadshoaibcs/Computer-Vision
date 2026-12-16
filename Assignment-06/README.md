# Assignment-06 — YOLO Object Detection

Course task: implement YOLO object detection (YOLOv5 recommended). Uses the official legacy YOLOv5n v7.0 ONNX detector, COCO 80 classes, CPU and ONNX Runtime, with OpenCV for preprocessing and NMS. No new training or Ultralytics/PyTorch installation is needed. Keep the existing CV environment (Python 3.9.23, NumPy 1.26.4, OpenCV headless 4.6.0.66, Matplotlib 3.9.4). The CPU model compatibility test must pass on the target Mac before running the experiment.

## Setup and run (from Computer-Vision root)

```bash
conda activate CV
python -c "import cv2, numpy, matplotlib; print(cv2.__version__, numpy.__version__, matplotlib.__version__)"
python -m pip install --only-binary=:all: numpy==1.26.4 onnx==1.16.0 protobuf==4.25.3 onnxruntime==1.16.3
python Assignment-06/src/00_prepare_assets.py
python Assignment-06/src/01_object_detection.py
```

First script downloads original assets if missing, converts FP16 tensors and declarations to FP32 in `models/yolov5n_fp32.onnx` (preserving the original), records SHA-256 hashes for both models, and checks the raw ONNX output shape (1,25200,85). If a network download fails, download the named file from its official URL in a browser and put it in the specified location. Do not install newer packages into CV as a first troubleshooting step. The original OpenCV 4.6 importer failed on FP16 and subsequently on Split. ONNX Runtime replaces only the inference backend. Save any runtime error before continuing.

- Model: https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n.onnx -> `models/yolov5n.onnx`
- Sample bus: https://raw.githubusercontent.com/ultralytics/yolov5/v7.0/data/images/bus.jpg -> `images/input/bus.jpg`
- Sample people: https://raw.githubusercontent.com/ultralytics/yolov5/v7.0/data/images/zidane.jpg -> `images/input/zidane.jpg`

Assets are downloaded from Ultralytics rather than redistributed in this package. Respect the upstream license and image rights; use only permitted local images. Add optional public/authorized road-scene photographs (no private identifying information) with unique filename stems to `images/input/` before running. Use still images only; this is object detection, not identification or tracking.

## Method

Letterbox to 640x640, BGR to RGB, divide by 255, NCHW tensor, run model, select highest class probability, multiply by objectness, filter by confidence (0.25), apply class-aware NMS (IoU 0.45), map boxes to original image, draw class/confidence labels. Threshold sweep 0.25, 0.50, 0.75 reuses the same network predictions. Median timing is CPU forward pass only (3 repeats after warm-up), not full pipeline FPS.

Outputs: `*_detected.jpg`, `*_comparison.png`, `detections.csv`, `image_summary.csv`, `threshold_comparison.csv`, `threshold_comparison.png`, `experiment_settings.json`, `asset_manifest.json`. No accuracy/mAP claim without ground-truth boxes and matching. Threshold sensitivity is not an accuracy measurement. Models, inputs and generated outputs are ignored by Git, except placeholder .gitkeep files. Commit source and documentation only.

## Git checkpoints

```bash
git add Assignment-06/README.md Assignment-06/requirements.txt Assignment-06/.gitignore Assignment-06/images/input/.gitkeep Assignment-06/images/output/.gitkeep Assignment-06/models/.gitkeep
git diff --cached --check
git commit -m "Initialize Assignment-06 YOLO object detection"
git push origin main
# After asset smoke test passes:
git add Assignment-06/src/00_prepare_assets.py Assignment-06/requirements.txt Assignment-06/README.md
git commit -m "Prepare official YOLOv5n model and sample images"
git push origin main
# After detection runs successfully:
git add Assignment-06/src/01_object_detection.py
git commit -m "Complete YOLOv5n CPU object detection and threshold evaluation"
git push origin main
```
