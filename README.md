# 🌿 LeafCare Edge AI — Plant Disease Classification (`Avishkar'26`)
**Team:** Synergy (Anshika Yadav, Shivangi Singh, Tanu Chaudhary)

## 📌 Project Overview
A lightweight, offline-capable deep learning pipeline built on the **PlantVillage dataset** (15 crop-disease classes, 20,638 images) using a strict stratified **80:10:10** train/validation/test split (`16,510 / 2,064 / 2,064` images). To address severe class imbalance (ranging from 152 images in `Potato___healthy` to 3,208 in `Tomato__Tomato_YellowLeaf__Curl_Virus`), we trained a two-phase fine-tuned **MobileNetV2** with inverse class weights and exported it to **ONNX (`8.53 MB`)** for sub-15 MB edge deployment.

## 📊 Model Comparison & Edge Benchmarking
| Model Architecture | Test Macro F1-Score | Test Accuracy | Model Size (MB) | Edge Ready (<15 MB)? |
| :--- | :---: | :---: | :---: | :---: |
| **MobileNetV2 (ONNX - Final)** | **0.9786** | **97.92%** | **8.53 MB** | **Yes** |
| ResNet50 (Baseline) | 0.8494 | 86.82% | 90.10 MB | No |
| VGG16 (Baseline) | 0.8506 | 86.87% | 512.41 MB | No |

## 📦 Repository Contents
* `Master_PlantDisease_EdgeAI_Synergy.ipynb` — End-to-end data pipeline, MobileNetV2 training, ONNX export, and Gradio interactive UI.
* `EDA_and_Baselines_Synergy.ipynb` — Exploratory Data Analysis, stratified split verification, and ResNet50/VGG16 baseline benchmarks.
* `plant_disease_edge.onnx` — Exported edge-ready ONNX model (`8.53 MB`, `<15 MB` target).
* `classes.json` — Ordered class index mapping for inference.
* `confusion_matrix.png` — Test set confusion matrix visualization (`Macro F1 = 0.9786`).
