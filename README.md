<h1 align="center">Sugarcane Crop Disease Detection Using Transfer Learning</h1>

<p align="center">
  An AI-powered agricultural disease classification system using Deep Learning and ResNet50 Transfer Learning.
</p>

<p align="center">
  <a href="https://sugarcane-disease-detection-lptv.onrender.com/">
    <img src="https://img.shields.io/badge/Live%20Application-Visit%20Now-2E8B57?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Application"/>
  </a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/TensorFlow-2.19.0-orange?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/ResNet50-Transfer%20Learning-red?style=for-the-badge" alt="ResNet50"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Domain-Agricultural%20AI-green" alt="Domain"/>
  <img src="https://img.shields.io/badge/Task-Multiclass%20Classification-blue" alt="Task"/>
  <img src="https://img.shields.io/badge/Interface-Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Interface"/>
</p>

---

## Project Overview

Sugarcane (*Saccharum officinarum*) is a major commercial crop, yet leaf diseases can spread rapidly and cause substantial yield and economic losses. This project uses **ResNet50 Transfer Learning** with two-phase training (feature extraction and fine-tuning) to classify sugarcane leaf images into five categories (**Healthy**, **Mosaic**, **Red Rot**, **Rust**, and **Yellow**), paired with **Grad-CAM** explanations, **Test-Time Augmentation (TTA)**, and a **Streamlit** web app.

### Live Application
* **Deployed App:** [https://sugarcane-disease-detection-lptv.onrender.com/](https://sugarcane-disease-detection-lptv.onrender.com/)

---

## Technology Stack

<p align="center">
  <img src="https://skillicons.dev/icons?i=python,tensorflow,opencv,numpy,pandas,git,github,vscode" alt="Technology Stack" />
</p>

| Technology | Purpose |
| :--- | :--- |
| **Python 3.10+** | Primary programming language |
| **TensorFlow 2.19.0 & Keras 3.x** | Deep learning and transfer learning framework |
| **ResNet50** | Pretrained convolutional backbone with residual connections |
| **NumPy & Pandas** | Numerical computation and tabular data handling |
| **OpenCV** | Image loading, resizing, and preprocessing |
| **Matplotlib & Seaborn** | Training curves, confusion matrix, and evaluation plots |
| **Scikit-learn** | Classification metrics and evaluation reporting |
| **Streamlit** | Interactive web application interface |
| **Git & GitHub** | Version control and repository hosting |

---

## Sample Leaf Images (`assets/`)

Sample sugarcane leaf images extracted from the project report (verify each class label against your report before final labeling):

| Sample 1 | Sample 2 | Sample 3 | Sample 4 | Sample 5 |
| :---: | :---: | :---: | :---: | :---: |
| <img src="assets/dataset_sample_1.jpg" alt="Sugarcane Leaf Sample 1" width="160"/> | <img src="assets/dataset_sample_2.jpg" alt="Sugarcane Leaf Sample 2" width="160"/> | <img src="assets/dataset_sample_3.jpg" alt="Sugarcane Leaf Sample 3" width="160"/> | <img src="assets/dataset_sample_4.jpg" alt="Sugarcane Leaf Sample 4" width="160"/> | <img src="assets/dataset_sample_5.jpg" alt="Sugarcane Leaf Sample 5" width="160"/> |

---

## Model Architecture & Workflow

* **Input & Backbone:** `224 × 224 × 3` RGB images passed through `ResNet50` (`include_top=False`, ImageNet weights).
* **Custom Head:** `GlobalAveragePooling2D` -> `Dense(512, ReLU)` -> `Dropout(0.4)` -> `Dense(256, ReLU)` -> `Dropout(0.3)` -> `Dense(5, Softmax)`.
* **Two-Phase Training:** Phase 1 freezes the backbone and trains the classifier head; Phase 2 unfreezes the final 30 layers with a low learning rate (`1e-5`), `EarlyStopping`, `ReduceLROnPlateau`, and `ModelCheckpoint`.

<p align="center">
  <img src="assets/model_architecture.png" alt="ResNet50 Model Architecture" width="90%"/>
</p>

<p align="center">
  <img src="assets/model_workflow.png" alt="Sugarcane Disease Detection Workflow" width="90%"/>
</p>

---

## Model Evaluation & Results

| Class | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: |
| **Healthy** | 1.00 | 0.99 | 0.99 |
| **Mosaic** | 0.99 | 0.99 | 0.99 |
| **Red Rot** | 1.00 | 1.00 | 1.00 |
| **Rust** | 1.00 | 0.99 | 0.99 |
| **Yellow** | 0.97 | 1.00 | 0.99 |

### Training Accuracy & Confusion Matrix

<p align="center">
  <img src="assets/accuracy_graph.png" alt="Accuracy Over Epochs" width="700"/>
</p>

<p align="center">
  <img src="assets/confusion_matrix.png" alt="Confusion Matrix" width="700"/>
</p>

---

## Explainable AI (Grad-CAM)

Grad-CAM highlights leaf areas that strongly influence the predicted class to support model transparency.

<p align="center">
  <img src="assets/gradcam_visualization.png" alt="Grad-CAM Visualization" width="85%"/>
</p>

---

## Streamlit Web Application

<p align="center">
  <img src="assets/dashboard.png" alt="System Dashboard" width="90%"/>
</p>

<p align="center">
  <img src="assets/disease_detection.png" alt="Disease Detection Upload Interface" width="90%"/>
</p>

<p align="center">
  <img src="assets/prediction_result.png" alt="Prediction Results and Grad-CAM" width="90%"/>
</p>

---

## Installation and Setup

```bash
git clone [https://github.com/Shubhangi-thakur24/Sugarcane_Disease_Detection.git](https://github.com/Shubhangi-thakur24/Sugarcane_Disease_Detection.git)
cd Sugarcane_Disease_Detection
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
