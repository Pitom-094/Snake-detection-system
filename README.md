# 🐍 Bangladesh Snake Classifier

**AI-Based Snake Classification Web Application** built with **PyTorch** and **Streamlit**.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://snake-detection-system-fsgjhet9wt45rvaztbykac.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Cloud%20Deployed-FF4B4B?logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/Mode-Research%20%26%20Educational-196449)

🚀 **Live App:** [https://snake-detection-system-fsgjhet9wt45rvaztbykac.streamlit.app/](https://snake-detection-system-fsgjhet9wt45rvaztbykac.streamlit.app/)

---

## Overview

**Bangladesh Snake Classifier** is an interactive web application that integrates a trained PyTorch image classification model (developed in Google Colab via `extend_snake.ipynb`) into a clean, local, CPU-ready Streamlit interface.

Users can upload a snake image, capture one with their camera, or try a built-in sample image to view the predicted category, classification score breakdown, and reference metadata.

> [!CAUTION]
> **Educational & Research Use Only:** AI predictions may be incorrect. Never rely on this application to decide whether a snake is safe to approach, touch, handle, or capture, and never delay medical treatment based on an AI prediction. Suspected snakebites require immediate professional medical care.

---

## Features

- **Multiple Input Options** — Drag-and-drop file upload (`JPG`, `JPEG`, `PNG`, `WEBP` up to 10 MB), live camera capture, and a one-click **Try Sample Image** button.
- **Guided 3-Step Workflow** — Live step indicator (`Add a snake photo` → `Click Identify Snake` → `Review scores & info`) with clear empty-state guidance.
- **Color-Coded Prediction Cards** — Displays the predicted class, model score, horizontal score bars, and a separate reference information card.
- **Session History** — Tracks up to 10 recent classifications per session in a collapsible panel with one-click reset.
- **Safe & Offline Inference** — Runs locally on CPU with `@st.cache_resource`, `model.eval()`, `torch.inference_mode()`, and safe checkpoint loading (`weights_only=True`).
- **Automatic Architecture Detection** — Automatically detects `Mycnn` or notebook `ResNet18` checkpoints from state-dict keys without code changes.
- **Light & Dark Mode Ready** — Theme-aware styling and responsive layout.

---

## Model & Dataset Summary

Details recovered directly from `extend_snake.ipynb` and verified against `models/snake_model.pth`:

| Property | Value |
| :--- | :--- |
| **Task** | Binary classification (`Non Venomous` vs `Venomous`) |
| **Saved Architecture** | Custom CNN `Mycnn` (3× `Conv3x3 → ReLU → BatchNorm2d → MaxPool2d` + 3-layer MLP head) |
| **Parameters** | `103,380,994` (~413 MB checkpoint) |
| **Input Shape** | `[1, 3, 224, 224]` RGB |
| **Inference Transforms** | `Resize((224, 224))` → `ToTensor()` → `Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))` |
| **Loss / Output** | Trained with `nn.CrossEntropyLoss` (raw logits → single `softmax` at inference) |
| **Class Mapping** | `{0: "Non Venomous", 1: "Venomous"}` (alphabetically sorted folder names) |
| **Dataset** | Kaggle [Snake Dataset India](https://www.kaggle.com/datasets/adityasharma01/snake-dataset-india) (1,775 train / 269 test images) |
| **Reported Test Accuracy** | **57.25%** at epoch 13 for the saved `Mycnn` checkpoint |

> [!IMPORTANT]
> Cell 42 of `extend_snake.ipynb` exported the `model` variable (`Mycnn`), whereas the ResNet18 transfer-learning models trained later in the same notebook reached **86–89%** test accuracy. See [Upgrading to the ResNet18 Model](#upgrading-to-the-resnet18-model) below to swap in the stronger checkpoint with zero code changes.

---

## Project Structure

```text
Snake-detection-system/
├── app.py                        # Main Streamlit web application
├── src/
│   ├── __init__.py
│   ├── architectures.py          # Mycnn and ResNet18 model definitions from the notebook
│   ├── model_loader.py           # Safe weights_only checkpoint loading & architecture detection
│   ├── preprocessing.py          # File validation, EXIF orientation fix, RGB & tensor transforms
│   ├── inference.py              # Logits -> softmax -> ranked class scores
│   └── metadata.py               # Reference lookup separated from model predictions
├── data/
│   └── venom_info.json           # Reference metadata keyed by exact checkpoint class names
├── models/
│   └── snake_model.pth           # Trained PyTorch checkpoint (git-ignored; see setup below)
├── tests/
│   ├── test_pipeline.py          # Unit tests for model, preprocessing, inference, and metadata
│   ├── test_app.py               # Headless Streamlit UI tests (AppTest)
│   └── samples/                  # Sample test image
├── .streamlit/
│   └── config.toml               # Upload limit (10 MB) and theme settings
├── extend_snake.ipynb            # Original Google Colab training notebook
├── requirements.txt              # Pinned Python dependencies
├── .gitignore
└── README.md
```

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Pitom-094/Snake-detection-system.git
cd Snake-detection-system
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies (CPU-only PyTorch)

```bash
pip install -r requirements.txt
```

### 4. Add the trained model checkpoint

Because `snake_model.pth` (~413 MB) exceeds GitHub's 100 MB file size limit, it is hosted on [GitHub Releases (`v1.0`)](https://github.com/Pitom-094/Snake-detection-system/releases/tag/v1.0).

Either download [`snake_model.pth`](https://github.com/Pitom-094/Snake-detection-system/releases/download/v1.0/snake_model.pth) into:

```text
models/snake_model.pth
```

or set `MODEL_URL` (in your environment or Streamlit Cloud **Secrets**) and the app will download it automatically on first startup:

```toml
MODEL_URL = "https://github.com/Pitom-094/Snake-detection-system/releases/download/v1.0/snake_model.pth"
```

### 5. Run the Streamlit app

```bash
streamlit run app.py
```

Open your browser to `http://localhost:8501`.

---

## How the Prediction Pipeline Works

1. **Upload Validation** — Checks file size (≤ 10 MB), verifies actual image format (`JPEG`, `PNG`, `WEBP`) rather than relying on the filename extension, rejects decompression bombs (> 40 MP) and tiny images (< 16 px), and verifies integrity with `PIL.Image.verify()`.
2. **Decoding & Orientation** — Applies `ImageOps.exif_transpose()` for camera photos and converts to `RGB`.
3. **Preprocessing** — Applies the exact validation transforms from `extend_snake.ipynb`: `Resize((224, 224))`, `ToTensor()`, and `Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))` with no random augmentation.
4. **Inference** — Runs the cached model in `eval()` mode inside `torch.inference_mode()` on CPU.
5. **Postprocessing** — Applies a single `softmax` to raw logits and maps class indices to the exact `class_names` stored in the checkpoint. Displayed values are **Model Scores**, not calibrated probabilities.
6. **Metadata Lookup** — Queries `data/venom_info.json` separately from model inference. Any missing or unsourced record is reported as `Unknown`.

---

## Running Tests

Run the full test suite (model loading, preprocessing parity, output handling, metadata validation, and headless Streamlit UI tests):

```bash
python -m unittest discover -s tests -t . -v
```

---

## Reference Metadata (`data/venom_info.json`)

Reference records are keyed by the **exact class names** stored inside the checkpoint:

```json
{
  "Venomous": {
    "venom_status": "Venomous",
    "common_name": null,
    "scientific_name": null,
    "source": "https://www.kaggle.com/datasets/adityasharma01/snake-dataset-india",
    "source_note": "Category label as annotated in the training dataset folder names."
  }
}
```

- Supported `venom_status` values: `Venomous`, `Non-Venomous`, `Unknown`.
- Records without a valid `source` are automatically downgraded to `Unknown`.
- When upgrading to a species-level model, add one entry per exact species class name along with a verified scientific source URL.

---

## Known Limitations & Upgrading

### Known Limitations
- **Baseline checkpoint accuracy:** The exported `Mycnn` checkpoint achieved 57.25% test accuracy in the notebook (close to the ~52.4% majority-class baseline).
- **Binary categories only:** The current checkpoint predicts `Venomous` vs `Non Venomous`, not individual snake species.
- **Dataset geography:** Trained on an Indian snake image dataset rather than a Bangladesh-specific species dataset.
- **No out-of-distribution rejection:** Non-snake images will still receive one of the two class labels.
- **Uncalibrated scores:** Softmax outputs are not calibrated probabilities.

### Upgrading to the ResNet18 Model

In Google Colab, after training `robust_model` (cell 29 of `extend_snake.ipynb`), save it with:

```python
torch.save(
    {
        "model_state_dict": robust_model.state_dict(),
        "class_names": train_dataset.classes,
        "num_classes": len(train_dataset.classes),
        "img_size": 224,
    },
    "/content/snake_model.pth",
)
```

Replace `models/snake_model.pth` with the new file — `src/model_loader.py` will automatically detect the ResNet18 architecture and load it with the same preprocessing pipeline.

---

## Future Improvements

- Deploy a fine-tuned **ResNet18** or **EfficientNet** checkpoint for higher accuracy.
- Train on a curated **Bangladesh snake species dataset** with verified scientific metadata.
- Add **Grad-CAM** attention heatmaps directly in the Streamlit UI.
- Add out-of-distribution ("not a snake") filtering and post-hoc probability calibration.
