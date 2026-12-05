# GRIP Factory Live V6 — Windows Quick Start

**GRIP (Glove Rejection and Inspection Process)** is an experimental vision pipeline for conveyor-belt glove inspection. It uses a glove instance-segmentation model, temporal passage processing/cropping, and a left/right chirality classifier. This guide covers the standalone **Factory Live V6** Python GUI. The repository also contains a separate native Qt desktop workstation and a browser-based workstation.

> **Status and safety:** This is a research/development system, **not a certified industrial rejection controller**. Start with recorded video and disconnected serial/actuators. A model's held-out classification score is not proof of factory-level passage accuracy or mechanical rejection reliability.

## Quick start (Windows 10/11)

### 1. Install software

- Git
- Python **3.11 x64** (tested project environment; Python 3.10+ is supported by the package)
- Optional: NVIDIA GPU and compatible CUDA-enabled PyTorch build

Open **PowerShell**:

```powershell
git clone https://github.com/Chippy1520/glove-chirality-pipeline.git
cd glove-chirality-pipeline
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[all]"
```

If PowerShell blocks venv activation, the following only changes execution policy for the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

For CUDA, use the [official PyTorch install selector](https://pytorch.org/get-started/locally/) to choose a compatible PyTorch build, then verify:

```powershell
python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())"
```

CPU inference may be slow for large segmentation and DINOv3 models.

### 2. Download the two model checkpoints

Once the project maintainers have published the approved trained weights, open the repository's **[Releases](https://github.com/Chippy1520/glove-chirality-pipeline/releases)** page and download the release assets:

| Download | Model purpose | Save as |
|---|---|---|
| `layer1_glove_seg.pt` | Glove instance segmentation (Layer 1) | `checkpoints/production/layer1_glove_seg.pt` |
| `layer2_chirality.pt` | Left/right chirality classification (Layer 3 in the runtime pipeline) | `checkpoints/production/layer2_chirality.pt` |
| `SHA256SUMS.txt` | File integrity checks | `checkpoints/production/SHA256SUMS.txt` |

**These are planned release asset names, not a claim that a public model release already exists.** Do not substitute a generic COCO segmentation model; the detector must have been trained on the expected glove class. Use model weights that match the configuration, architecture, and preprocessing used during training.

After the tagged release exists, you can download and verify them automatically:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\download_grip_models.ps1
```

Alternatively, manually place the three files in `checkpoints/production/` and verify SHA-256:

```powershell
Get-FileHash .\checkpoints\production\layer1_glove_seg.pt -Algorithm SHA256
Get-FileHash .\checkpoints\production\layer2_chirality.pt -Algorithm SHA256
```

Compare each hash against `SHA256SUMS.txt`.

### 3. Start the standalone Python GUI

From the repository root in the activated virtual environment:

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python .\tools\Final\factory_live_v6_media_foundation.py
```

If you see `FileNotFoundError` or model lists are empty, first confirm that the script and both checkpoints exist:

```powershell
Test-Path .\tools\Final\factory_live_v6_media_foundation.py
Get-ChildItem .\checkpoints\production\*.pt
```

The original standalone V6 script was developed in a Windows project workspace. **Before calling this guide fully portable**, verify that the script's model/config discovery accepts paths from a clean checkout rather than depending on the original developer's `D:\...` paths. Use the GUI's file pickers or configure its discovery roots as necessary. A release should not be announced as plug-and-play until this has been tested.

### 4. Configure inspection and test safely

1. Choose the reviewed factory YAML configuration (`configs/factory_v6.yaml`, when supplied with the release).
2. Select the released **Layer 1 segmentation** checkpoint and **chirality classifier** checkpoint. Confirm the model architecture shown in the GUI matches the checkpoint metadata.
3. Choose a **recorded test video** first; use Load / Play / Pause / Stop to inspect detections, accepted crops, left/right results, and timing.
4. Review ROI, trigger zone, mask coverage, model confidence, and event-level performance. Test both glove classes, overlapping gloves, partial gloves, and empty belt footage.
5. Keep the serial port disconnected and physical trigger disabled for software testing. Use hardware only under an attended, approved safety procedure with a tested emergency stop.

> **Important:** `configs/production.yaml` in the base repository is an **unvalidated YOLO11n-seg template**. It is not automatically the final October YOLO26s/DINOv3 factory configuration. The V6 release must include its correctly selected and sanitized configuration before it is considered complete.

### 5. Troubleshooting

| Symptom | What to check |
|---|---|
| Python import error | Activate `.venv`, install `.[all]`, and run from the repository root |
| No checkpoints listed | Verify model file locations and the V6 script's model-discovery roots |
| CUDA unavailable | Match the installed PyTorch/CUDA build to GPU drivers; use CPU for basic tests |
| Wrong or missing detections | Check the custom glove detector, matching YAML, ROI, lighting, and camera resolution |
| Incorrect left/right output | Verify classifier architecture, label convention, crop/preprocessing parity, and independent test videos |
| Video seeks/restarts behave strangely | Check codec, playback backend and tracker reset; use recorded-video tests before camera testing |
| Camera unavailable | Try another backend/camera index and confirm no other app owns the camera |
| Serial or actuation concerns | Remain disconnected/SHADOW; do not use ARMED until independently verified |

## Developers and other interfaces

- [Main repository documentation](../README.md)
- [Native Qt workstation](NATIVE_DESKTOP.md)
- [Browser workstation and factory workflow](TODAY_WORKSTATION.md)
- [Model options and weight licensing](CLASSIFIER_MODEL_OPTIONS.md)
- [Detector configuration](DETECTOR_MODEL_OPTIONS.md)
- [Verification checklist](VERIFICATION_CHECKLIST.md)

## Model and data distribution rights

The repository's code licence does not automatically grant permission to redistribute **trained model weights**, pretrained DINOv3 assets, videos, glove datasets, or customer-specific technical material. Review the DINOv3 upstream licence, Ultralytics licensing, and the University/Hayleys technology-transfer terms before publicly uploading models. Keep raw factory media, confidential configs, credentials and industrial actuator details out of the public repository.
