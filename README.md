<h1 align="center">Sugarcane Crop Disease Detection Using Transfer Learning</h1>

<p align="center">
  An AI-powered agricultural disease classification system using Deep Learning and ResNet50 Transfer Learning.
</p>

<p align="center">
  <a href="https://sugarcane-disease-detection-lptv.onrender.com/">
    <img src="https://img.shields.io/badge/Live%20Application-Visit%20Now-2E8B57?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Application" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/TensorFlow-2.19.0-orange?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow 2.19.0" />
  <img src="https://img.shields.io/badge/ResNet50-Transfer%20Learning-red?style=for-the-badge" alt="ResNet50 Transfer Learning" />
</p>

---

## Project Overview

Sugarcane (*Saccharum officinarum*) is a major commercial crop, yet leaf diseases can spread rapidly and cause substantial yield and economic losses. This project uses ResNet50 transfer learning to classify sugarcane leaf images into five classes: Healthy, Mosaic, Red Rot, Rust, and Yellow. The Streamlit application supports image upload and camera capture for predictions.

**Live application:** [sugarcane-disease-detection-lptv.onrender.com](https://sugarcane-disease-detection-lptv.onrender.com/)

## Technology Stack

| Technology | Purpose |
| :--- | :--- |
| Python 3.10+ | Primary programming language |
| TensorFlow 2.19.0 and Keras 3.x | Deep learning and transfer learning |
| ResNet50 | Pretrained convolutional backbone |
| NumPy, Pandas, OpenCV | Numerical processing, data handling, and image processing |
| Matplotlib, Seaborn, Scikit-learn | Evaluation and visualization |
| Streamlit | Interactive web application |

## Sample Leaf Images

These images live in the repository's `assests/` directory (the directory is intentionally spelled `assests` in the repository):

| Sample 1 | Sample 2 | Sample 3 | Sample 4 | Sample 5 |
| :---: | :---: | :---: | :---: | :---: |
| <img src="assests/dataset_sample_1.jpg" alt="Sugarcane leaf sample 1" width="160" /> | <img src="assests/dataset_sample_2.jpg" alt="Sugarcane leaf sample 2" width="160" /> | <img src="assests/dataset_sample_3.jpg" alt="Sugarcane leaf sample 3" width="160" /> | <img src="assests/dataset_sample_4.jpg" alt="Sugarcane leaf sample 4" width="160" /> | <img src="assests/dataset_sample_5.jpg" alt="Sugarcane leaf sample 5" width="160" /> |

## Model Architecture and Workflow

- **Input:** 224 × 224 × 3 RGB images.
- **Backbone:** ImageNet-pretrained ResNet50 with `include_top=False`.
- **Classifier:** Global average pooling, dense layers with ReLU, dropout, and a five-class softmax output.
- **Training:** A frozen-backbone head-training phase followed by fine-tuning.

<p align="center"><img src="assests/model_architecture.png" alt="ResNet50 model architecture" width="90%" /></p>
<p align="center"><img src="assests/model_workflow.png" alt="Sugarcane disease detection workflow" width="90%" /></p>

## Evaluation and Explainability

| Class | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: |
| Healthy | 1.00 | 0.99 | 0.99 |
| Mosaic | 0.99 | 0.99 | 0.99 |
| Red Rot | 1.00 | 1.00 | 1.00 |
| Rust | 1.00 | 0.99 | 0.99 |
| Yellow | 0.97 | 1.00 | 0.99 |

<p align="center"><img src="assests/accuracy_graph.png" alt="Training accuracy over epochs" width="700" /></p>
<p align="center"><img src="assests/confusion_matrix.png" alt="Confusion matrix" width="700" /></p>

Grad-CAM highlights image regions that influence the model's prediction:

<p align="center"><img src="assests/gradcam_visualization.png" alt="Grad-CAM visualization" width="85%" /></p>

## Application Screenshots

<p align="center"><img src="assests/dashboard.png" alt="System dashboard" width="90%" /></p>
<p align="center"><img src="assests/disease_detection.png" alt="Disease detection image upload interface" width="90%" /></p>
<p align="center"><img src="assests/prediction_result.png" alt="Prediction results and Grad-CAM" width="90%" /></p>

## Installation and Setup

```bash
git clone https://github.com/Shubhangi-thakur24/Sugarcane_Disease_Detection.git
cd Sugarcane_Disease_Detection
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Logo Note

The repository currently has no dedicated project logo. `assests/image1.png` is the university logo from the project report, not a Sugarcane Disease Detection app icon, so it is not presented as the project logo here.
