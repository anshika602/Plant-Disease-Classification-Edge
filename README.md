# 🌿 LeafCare Edge AI — Plant Disease Classification (`Avishkar'26`)
**Team:** Synergy (Anshika Yadav, Shivangi Singh, Tanu Chaudhary)

## 📌 Project Overview
A lightweight, offline-capable deep learning pipeline built on the **PlantVillage dataset** (15 crop-disease classes, 20,638 images) using a strict stratified **80:10:10** train/validation/test split (`16,510 / 2,064 / 2,064` images). To address severe class imbalance (ranging from 152 images in `Potato___healthy` to 3,208 in `Tomato__Tomato_YellowLeaf__Curl_Virus`), we trained a two-phase fine-tuned **MobileNetV2** with inverse class weights and exported it to **ONNX (`8.53 MB`)** for sub-15 MB edge deployment.

## 🧰 Stack

### Model and ML workflow
- **Model architecture:** MobileNetV2 transfer learning, described by the project as two-phase fine-tuning with inverse class weights.
- **Model format/runtime:** ONNX model, run locally with ONNX Runtime on the CPU.
- **Training and analysis assets:** Jupyter notebooks; the dataset is PlantVillage.

### App/runtime
- **Language:** Python.
- **UI:** Streamlit.
- **Inference:** ONNX Runtime (`CPUExecutionProvider`).
- **Image and numeric processing:** Pillow and NumPy.
- **Tables and reports:** pandas; CSV and JSON downloads.

`requirements.txt` lists the app/runtime packages. The training notebook may need additional packages not listed there. The repository does not pin dependency versions.

## 🚀 How to Run

You need Python 3.10 or later, the repository files, and the model and class mapping at the project root (`plant_disease_edge.onnx` and `classes.json`). The classifier runs locally; no API key or remote inference service is required.

```bash
# Clone the repository and enter it
 git clone https://github.com/anshika602/Plant-Disease-Classification-Edge.git
 cd Plant-Disease-Classification-Edge

# Create and activate a virtual environment
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell instead:
# .venv\Scripts\Activate.ps1

# Install app dependencies and launch
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Streamlit prints a local URL (usually `http://localhost:8501`). Open it in your browser, then upload a JPG/JPEG/PNG leaf image or select a demo preset. For an offline runtime, install the packages before disconnecting from the internet; prediction itself uses the local ONNX file. The project does not include the PlantVillage image dataset, which is needed to reproduce training and may need to be downloaded separately.

## 📊 Model Comparison & Edge Benchmarking
| Model Architecture | Test Macro F1-Score | Test Accuracy | Model Size (MB) | Edge Ready (<15 MB)? |
| :--- | :---: | :---: | :---: | :---: |
| **MobileNetV2 (ONNX - Final)** | **0.9786** | **97.92%** | **8.53 MB** | **Yes** |
| ResNet50 (Baseline) | 0.8494 | 86.82% | 90.10 MB | No |
| VGG16 (Baseline) | 0.8506 | 86.87% | 512.41 MB | No |

## 📦 Repository Contents
* `app.py` — Streamlit application for single-image diagnosis, batch triage, and model footprint/benchmark visualizations.
* `master-plantdisease-edgeai-synergy.ipynb` — Main notebook; intended end-to-end data pipeline, MobileNetV2 training, and ONNX export.
* `notebooks/eda-and-baseline-synergy.ipynb` — EDA and baseline analysis notebook.
* `plant_disease_edge.onnx` — Exported ONNX model (`8.53 MB`, `<15 MB` target).
* `classes.json` — Ordered class-index mapping used by the app.
* `splits/` — Train, validation, and test CSV manifests, class mapping, and class weights.
* `results/` — Baseline metrics and visualizations.
* `plant_disease/` — Additional copies of model/label assets and visualization images; some filenames in this directory contain spaces.
* `requirements.txt` — Python dependencies for running the Streamlit app.

## ⚠️ Scope Note
The repository description mentions 38 crop classes, but the README, checked-in class mapping, and split metadata in this revision describe **15 classes** across pepper, potato, and tomato. The model and `classes.json` must be kept in sync; use the class mapping that ships with the model.

## 📄 License
This project is released under the MIT License. See [`LICENSE`](LICENSE).
