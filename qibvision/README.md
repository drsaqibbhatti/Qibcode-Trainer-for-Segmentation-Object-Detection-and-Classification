# QibVision – Labeling / Training / Inference

<img src="assets/icon_64.png" align="left" width="48"> A **QibCode** desktop application (PySide6) with three tabs.
<br clear="all">

| Tab | What it does |
|-----|--------------|
| **1. Labeling** | Open an image folder, draw masks / boxes / ROI, set image classes, save `annotations.json` in that folder (auto-loaded next time). |
| **2. Training** | Train **segmentation (hvs_seg PID)**, **object detection (hvs_obj)** or **classification (hvs_cls ConvNeXtV2)** with the models and losses of this repository, from one or more labeled folders. Live log + curves. |
| **3. Inference** | Load a trained `.pth`, run on an image / folder, preview overlays, export predictions as JSON (same format → pre-labels), CSV and overlay images. |

The annotation format is exactly the COCO-style JSON of the DeepInsight / VSMVVM export
(`merged_annotationsV2.json`): compressed RLE masks, per-image `roi`, categories with
`color / is_using / opacity`. Files written by the tool load in the existing scripts
(`seg_train_PID_V3.py`, `objTrain.py`, `TrainTest_splitting_dataset.py`, …) and vice versa.

---

## 1. Install

```bash
# inside the environment that already runs the training scripts (torch, torchvision, cv2, timm ...)
pip install PySide6 pycocotools matplotlib
```

`pycocotools` is optional (a pure-python RLE codec is built in, pycocotools is just faster).
Only the Training / Inference tabs need `torch`; labeling works without it.

Put the `qibvision` folder **inside the repository root** (next to `model/`, `dataloader/`, `utils/`)
so the tool finds the models automatically. Otherwise set *File ▸ Settings ▸ Repository root*.

## 2. Run

```bash
cd <repository root>
python -m qibvision            # or double-click run_qibvision.bat on Windows
python -m qibvision D:\data\my_folder   # optional: open a folder directly
```

---

## 3. Labeling

1. **Open folder…** – all images (`bmp png jpg tif …`) are listed. If the folder contains an
   `annotations.json` (or another COCO JSON) it is loaded automatically. Images that are not yet in the
   JSON are added. *Load labels…* loads a JSON from elsewhere (e.g. `merged_annotationsV2.json`);
   saving then writes `annotations.json` into the image folder.
2. Pick the **Task** (top-left): Segmentation, Object detection or Classification. The same JSON stores all three.
3. **Classes** panel (right): add / edit (name, colour, active flag) / remove. Click a class = active class.
   Keys `1‥9, 0` select the first ten classes.
4. Tools (keys in brackets):

   | Task | Tools |
   |------|-------|
   | Segmentation | Brush (B, right button erases), Eraser (E), Polygon (P – click points, double-click/Enter closes, Ctrl = erase), Rect fill (R, Ctrl = erase), Select (S – click an instance, `Delete` removes it) |
   | Detection | Box (X – drag), Select (S – move / resize with handles, `Delete`, double-click = change class) |
   | Classification | click a class or press its number – the label is shown on the image |
   | all | ROI (O – drag inside to move, handles to resize, drag outside to draw a new one), Pan (H / Space / middle mouse), wheel zoom, F = fit |

   Ctrl+wheel changes the brush size, `[` / `]` too. Ctrl+Z / Ctrl+Y undo / redo (per image).
5. **ROI**: every image has an `roi` ([x, y, w, h], default = full image). *Apply to all images* /
   *Apply to images with same size* copies the current ROI to the whole folder; *Lock ROI size* lets you only
   move a fixed-size ROI (like `roi_selector_interactive.py`). Training and inference crop to the ROI.
6. **Save** (Ctrl+S). With *Auto-save* on, the JSON is written every time you switch image. The whole
   folder is one `annotations.json`.
7. *Dataset tools ▾*: split into `annotations_train.json` / `annotations_val.json` (stratified),
   export labeled images into class sub-folders (for `cls_train.py`), reset all ROIs. *Statistics* shows per-class counts,
   *Clean fragments* removes tiny mask pieces.

### Format details

* every mask annotation is one connected instance: `segmentation` = compressed RLE, tight `bbox`, `area`
  (identical to the DeepInsight export; untouched instances are written back byte-for-byte).
* detection boxes are stored with `bbox` **and** a rectangle RLE (like the XML → DeepInsight converter) plus
  `"shape_type": "box"`, so the file works for segmentation and detection training alike.
* the image-level classification label is stored as `"class_id": <category id>` on the image entry.
* categories keep `z_index / is_using / opacity / color`; classes with `is_using = false` are ignored by training.

---

## 4. Training

1. Choose the task and model size (nano / small / medium / large = the `hvs_*` factory functions of the repository).
2. Add training datasets (image folder + its annotation file; *Use folder opened in Labeling tab* adds the current one).
   Several folders can be combined – classes are merged by name, exactly like `SegDatasetV2`.
   Validation datasets are optional; without them a random split (ratio) is used.
3. Tick the classes to train – **the order of the list is the model output order**
   (segmentation softmax adds `Background` as channel 0 automatically).
4. Parameters: input size, batch, epochs, learning rate, device, ROI crop, ROI shift augmentation, flips /
   brightness / contrast / blur, pretrained weights (e.g. `fcmae/convnextv2_nano_1k_224_fcmae.pt` for
   classification), resume checkpoint, early stop.
   * Segmentation: softmax vs sigmoid, overlap priority (highest first), PID loss weights `w0,w1,w2,w3`,
     focal-Tversky `alpha,beta,gamma` – defaults = `seg_train_PID_V3.py`.
   * Detection: target IoU, loss weights `cls,box,dfl`, ONNX + `.dom` export of every new best model (= `objTrain.py`).
   * Classification: class-imbalance mode (weights / sampler / none), best-by-balanced-accuracy, patience (= `cls_train.py`).
5. **Start training** – runs `qibvision/engine/train_runner.py` as a separate process; the log, progress
   bars and curves update live. **Stop** finishes the current epoch and saves; a second click kills the process.

Outputs go to `<output folder>/<run name>/run_N/`:

* best model (`*_Acc_*_loss_*_E*_W*_H*.pth` full model + `*_checkpoint_*` for segmentation / classification,
  EMA state-dict `*_val_iou_*.pth` + `Checkpoints/` + ONNX/.dom for detection – same naming as the scripts,
  so `seg_export_dsmpack*.py`, `cls_export_dcmpack.py`, `objEval.py` work on them)
* `model_info.json`, `classes.json`, `config_used.json`, `training_metrics.csv`, `accuracy_plot.png`,
  `loss_plot.png`, `label_verification/` (first batch with labels drawn – check ROI / masks here).

*Save config…* writes the run configuration to a JSON that can also be launched without the GUI:

```bash
python -m qibvision.engine.train_runner --config train_config.json
```

---

## 5. Inference

1. **Load model** – metadata (task, classes, input size, softmax, ROI) is read from `model_info.json` /
   `classes.json` / `config_used.json` next to the model. For models trained with the old scripts tick
   *Manual model info* and enter task, classes and input size.
2. Source: folder (optionally with sub-folders) or a single image. *Use per-image ROI* reads the ROI from the
   folder's `annotations.json`, so inference crops exactly like training.
3. Thresholds: per-class probability threshold + minimum instance area (segmentation), confidence + NMS IoU (detection).
4. **Run inference** – results list + overlay preview (same canvas as labeling).
5. Export: `predictions.json` (annotation format → *Review / correct in Labeling tab* opens the folder with the
   predictions as editable pre-labels), summary CSV, overlay JPGs (`<folder>/predictions_overlay`).

---

## 6. Troubleshooting

* *Repository not found* – File ▸ Settings ▸ Repository root = the folder that contains `model/obj.py`
  (the installed version ships a copy in `<install folder>\_internal\hvs_repo` and uses it automatically).
* *ModuleNotFoundError timm / torch* in the training log – install them in the Python used for training
  (File ▸ Settings ▸ Python for training; default = the interpreter running the tool).
* Training uses a sub-process (`QibVision-train.exe` in the installed version; its output is also written to
  `train_log.txt` in the run folder): close the tool only after training finished, or confirm the kill prompt.
* Large folders: image sizes are read when the folder is opened (a few seconds for thousands of BMPs on a
  network drive). Turn *Auto-save* off if saving a very large JSON after every image is too slow (Ctrl+S saves).
* The JSON is written compactly (one line) like the original export; *Settings ▸ indented JSON* makes it readable.
