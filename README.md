# Sugarcane Crop Disease Detection Using Transfer Learning

\<p align="center">
&#x20; \<img src="assets/logo.png" alt="Sugarcane Disease Detection" width="140"/>
\</p>

\<h1 align="center">Sugarcane Disease Detection\</h1>

\<p align="center">
&#x20; An AI-powered agricultural disease classification system using Deep Learning and ResNet50 Transfer Learning.
\</p>

\<p align="center">
&#x20; \<a href="[https://sugarcane-disease-detection-lptv.onrender.com/](https://sugarcane-disease-detection-lptv.onrender.com/)">
&#x20;   \<img src="[https://img.shields.io/badge/Live%20Application-Visit%20Now-2E8B57?style=for-the-badge&logo=streamlit&logoColor=white](https://img.shields.io/badge/Live%20Application-Visit%20Now-2E8B57?style=for-the-badge\&logo=streamlit\&logoColor=white)" alt="Live Application"/>
&#x20; \</a>
&#x20; \<img src="[https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge\&logo=python\&logoColor=white)" alt="Python"/>
&#x20; \<img src="[https://img.shields.io/badge/TensorFlow-2.19.0-orange?style=for-the-badge&logo=tensorflow&logoColor=white](https://img.shields.io/badge/TensorFlow-2.19.0-orange?style=for-the-badge\&logo=tensorflow\&logoColor=white)" alt="TensorFlow"/>
&#x20; \<img src="[https://img.shields.io/badge/ResNet50-Transfer%20Learning-red?style=for-the-badge](https://img.shields.io/badge/ResNet50-Transfer%20Learning-red?style=for-the-badge)" alt="ResNet50"/>
\</p>

\<p align="center">
&#x20; \<img src="[https://img.shields.io/badge/Domain-Agricultural%20AI-green](https://img.shields.io/badge/Domain-Agricultural%20AI-green)"/>
&#x20; \<img src="[https://img.shields.io/badge/Task-Multiclass%20Classification-blue](https://img.shields.io/badge/Task-Multiclass%20Classification-blue)"/>
&#x20; \<img src="[https://img.shields.io/badge/Interface-Streamlit-FF4B4B?logo=streamlit&logoColor=white](https://img.shields.io/badge/Interface-Streamlit-FF4B4B?logo=streamlit\&logoColor=white)"/>
\</p>

---

## Project Overview

Sugarcane is one of the most economically significant commercial crops. However, its productivity is affected by several leaf diseases that can spread rapidly and cause substantial agricultural losses.

**Sugarcane Disease Detection** is a deep learning-based computer vision project designed to automatically identify sugarcane leaf diseases from digital images.

The system leverages **ResNet50 with Transfer Learning**, using a two-phase training strategy consisting of feature extraction and fine-tuning. The trained model classifies sugarcane leaf images into five categories.

The project also incorporates Grad-CAM-based visual explanations and a Streamlit web application for interactive image-based disease classification.

### Live Application

**Try the deployed application:**

[Open Sugarcane Disease Detection Application](https://sugarcane-disease-detection-lptv.onrender.com/)

### Key Highlights

- ResNet50-based deep learning architecture.
- Five-class sugarcane leaf classification.
- Two-phase transfer learning and fine-tuning.
- Image augmentation and regularization.
- Grad-CAM-based model interpretability.
- Test-Time Augmentation (TTA).
- Classification metrics and confusion matrix analysis.
- Streamlit-based web application.

---

## Technology Stack

\<p align="center">
&#x20; \<img src="[https://skillicons.dev/icons?i=python,tensorflow,opencv,numpy,pandas,git,github,vscode](https://skillicons.dev/icons?i=python,tensorflow,opencv,numpy,pandas,git,github,vscode)" alt="Technology Stack" />
\</p>

| Technology       | Purpose                               |
| ---------------- | ------------------------------------- |
| Python           | Primary programming language          |
| TensorFlow       | Deep learning framework               |
| Keras            | Neural network development            |
| ResNet50         | Transfer learning architecture        |
| NumPy            | Numerical computation                 |
| Pandas           | Dataset processing                    |
| OpenCV           | Image processing                      |
| Matplotlib       | Training and evaluation visualization |
| Seaborn          | Statistical visualization             |
| Scikit-learn     | Model evaluation metrics              |
| Streamlit        | Interactive web application           |
| Jupyter Notebook | Model experimentation                 |
| Git & GitHub     | Version control                       |

---

## Disease Classification

The trained classification model supports five sugarcane leaf categories.

| Disease Category | Description                                                |
| ---------------- | ---------------------------------------------------------- |
| Healthy          | Leaves without visible disease symptoms                    |
| Mosaic           | Irregular light-green and dark-green mosaic patterns       |
| Red Rot          | Disease-associated reddish discoloration and tissue damage |
| Rust             | Orange-brown pustules appearing on leaf surfaces           |
| Yellow           | Yellowing and chlorotic patterns on leaf blades            |

### Dataset Sample Images

The following images are loaded directly from the repository.

\<table>   \<tr>     \<th>Healthy\</th>     \<th>Mosaic\</th>     \<th>Red Rot\</th>   \</tr>   \<tr>     \<td>\<img src="assets/dataset/healthy.jpg" alt="Healthy Sugarcane Leaf" width="220"/>\</td>     \<td>\<img src="assets/dataset/mosaic.jpg" alt="Mosaic Sugarcane Leaf" width="220"/>\</td>     \<td>\<img src="assets/dataset/redrot.jpg" alt="Red Rot Sugarcane Leaf" width="220"/>\</td>   \</tr>   \<tr>     \<th>Rust\</th>     \<th>Yellow\</th>     \<th> \</th>   \</tr>   \<tr>     \<td>\<img src="assets/dataset/rust.jpg" alt="Rust Sugarcane Leaf" width="220"/>\</td>     \<td>\<img src="assets/dataset/yellow\.jpg" alt="Yellow Sugarcane Leaf" width="220"/>\</td>     \<td>\</td>   \</tr> \</table>

---

## Dataset Information

The project uses the **Sugarcane Leaf Disease Dataset**, published on Mendeley Data.

| Dataset Attribute   | Information                      |
| ------------------- | -------------------------------- |
| Dataset Name        | Sugarcane Leaf Disease Dataset   |
| Total Images        | 2,569                            |
| Number of Classes   | 5                                |
| Image Format        | JPG                              |
| Image Type          | RGB                              |
| Collection Method   | Smartphone image collection      |
| Collection Location | Maharashtra, India               |
| Contributors        | Swapnil Daphal and Sanjay Koli   |
| Institution         | Savitribai Phule Pune University |
| Publication Date    | 19 August 2022                   |
| License             | CC BY 4.0                        |

**Original Dataset:**
[https://data.mendeley.com/datasets/9424skmnrk/1](https://data.mendeley.com/datasets/9424skmnrk/1)

**DOI:**
[https://doi.org/10.17632/9424skmnrk.1](https://doi.org/10.17632/9424skmnrk.1)

### Dataset Splitting

The dataset is divided into three subsets:

| Dataset    | Percentage | Purpose                      |
| ---------- | ---------: | ---------------------------- |
| Training   |        70% | Model learning               |
| Validation |        15% | Hyperparameter tuning        |
| Testing    |        15% | Independent model evaluation |

---

## Model Architecture

The project utilizes **ResNet50**, a 50-layer convolutional neural network based on residual learning.

ResNet50 introduces shortcut connections that enable information and gradients to propagate through deeper network layers, improving optimization and feature learning.

### Transfer Learning Strategy

The implementation follows two training phases.

**Phase 1: Feature Extraction**

- Load ResNet50 with ImageNet-pretrained weights.
- Remove the original classification head.
- Freeze the convolutional backbone.
- Train custom classification layers.
- Optimize the classifier using Adam.

**Phase 2: Fine-Tuning**

- Unfreeze the final 30 layers of ResNet50.
- Use a reduced learning rate of 0.00001.
- Fine-tune deeper feature representations.
- Apply EarlyStopping.
- Apply ReduceLROnPlateau.
- Save the best-performing model using ModelCheckpoint.

### Custom Classification Head

| Layer         | Configuration          |
| ------------- | ---------------------- |
| Base Model    | ResNet50               |
| Pooling       | GlobalAveragePooling2D |
| Dense Layer 1 | 512 neurons, ReLU      |
| Dropout       | 0.4                    |
| Dense Layer 2 | 256 neurons, ReLU      |
| Dropout       | 0.3                    |
| Output Layer  | 5 neurons, Softmax     |

### Model Architecture Diagram

\<img src="assets/model_architecture.png" alt="ResNet50 Model Architecture" width="100%"/>

---

## Model Workflow

The complete pipeline follows these stages:

1. Dataset acquisition and class labeling.
2. Image cleaning and preprocessing.
3. Image resizing to 224 × 224 × 3.
4. Image normalization and augmentation.
5. Train, validation, and test splitting.
6. ResNet50 feature extraction.
7. Two-phase transfer learning.
8. Model evaluation and performance analysis.
9. Grad-CAM visualization.
10. Deployment through Streamlit.

\<img src="assets/model_workflow\.png" alt="Sugarcane Disease Detection Workflow" width="100%"/>

### Image Preprocessing

Images are standardized before being passed to the neural network.

- Image resizing: 224 × 224 pixels.
- RGB image representation.
- Normalization compatible with the ResNet50 preprocessing pipeline.
- Removal of corrupted and unsuitable samples.
- Duplicate and label-quality checks.

### Data Augmentation

The following transformations are used to improve model generalization:

| Augmentation       | Configuration |
| ------------------ | ------------- |
| Rotation           | ±25°          |
| Horizontal Flip    | Enabled       |
| Zoom               | ±20%          |
| Brightness         | 0.8–1.2       |
| Width/Height Shift | ±10%          |
| Shearing           | 0.15          |

---

## Model Evaluation

The model is evaluated using standard multiclass classification metrics.

### Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC
- Class-wise performance

### Accuracy

Accuracy measures the proportion of correctly classified samples.

`Accuracy = Correct Predictions / Total Predictions`

### Precision

Precision measures the proportion of correctly predicted positive samples.

`Precision = TP / (TP + FP)`

### Recall

Recall measures the proportion of actual positive samples correctly identified.

`Recall = TP / (TP + FN)`

### F1-Score

The harmonic mean of precision and recall.

`F1 = 2 × (Precision × Recall) / (Precision + Recall)`

### Classification Report

The following results are the class-wise figures reported in the project experiments. They should be reconciled with the final saved test-set evaluation before being treated as the definitive model benchmark.

| Class   | Precision | Recall | F1-Score |
| ------- | --------: | -----: | -------: |
| Healthy |      1.00 |   0.99 |     0.99 |
| Mosaic  |      0.99 |   0.99 |     0.99 |
| Red Rot |      1.00 |   1.00 |     1.00 |
| Rust    |      1.00 |   0.99 |     0.99 |
| Yellow  |      0.97 |   1.00 |     0.99 |

### Confusion Matrix

\<img src="assets/confusion_matrix.png" alt="Sugarcane Disease Detection Confusion Matrix" width="750"/>

### Training and Validation Accuracy

\<img src="assets/accuracy_graph.png" alt="Training and Validation Accuracy" width="750"/>

### Training and Validation Loss

\<img src="assets/loss_graph.png" alt="Training and Validation Loss" width="750"/>

### ROC-AUC Curve

\<img src="assets/roc_curve.png" alt="Multiclass ROC AUC Curve" width="750"/>

---

## Explainable AI Using Grad-CAM

To improve the interpretability of the deep learning model, the project incorporates **Gradient-weighted Class Activation Mapping (Grad-CAM)**.

Grad-CAM generates heatmaps that highlight image regions contributing to a particular classification.

This helps visualize whether the model is focusing on meaningful leaf characteristics, such as:

- Mosaic-like discoloration.
- Rust-associated pustules.
- Yellow chlorotic regions.
- Disease-associated texture patterns.

### Grad-CAM Visualization

\<img src="assets/gradcam_visualization.png" alt="Grad-CAM Visualization" width="100%"/>

Grad-CAM provides visual explanations of model predictions. These heatmaps indicate model attention and should not be interpreted as definitive biological localization of an infection.

---

## Test-Time Augmentation (TTA)

Test-Time Augmentation improves prediction stability by evaluating multiple transformed versions of an input image.

The model generates predictions for multiple augmented views and averages their probability distributions.

`Final Prediction = Average of Augmented Predictions`

This technique can help reduce prediction sensitivity to variations in:

- Image orientation.
- Brightness.
- Camera angle.
- Minor image transformations.

---

## Streamlit Web Application

The trained model is integrated into a Streamlit-based web application.

### Application Features

- Upload sugarcane leaf images.
- Automatic image preprocessing.
- Real-time disease classification.
- Predicted disease category.
- Prediction confidence visualization.
- Disease information and suggested actions.
- Prediction history.
- Analytics dashboard.
- Optional Grad-CAM visualization.

### Application Screenshots

**Dashboard**

\<img src="assets/dashboard.png" alt="Sugarcane Disease Detection Dashboard" width="100%"/>

**Disease Detection Interface**

\<img src="assets/disease_detection.png" alt="Sugarcane Disease Detection Interface" width="100%"/>

**Prediction Results**

\<img src="assets/prediction_result.png" alt="Sugarcane Disease Prediction Results" width="100%"/>

---

## Project Structure

```text
Sugarcane_Disease_Detection/
│
├── .streamlit/
│   └── config.toml
│
├── assets/
│   ├── logo.png
│   ├── model_architecture.png
│   ├── model_workflow.png
│   ├── accuracy_graph.png
│   ├── loss_graph.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── gradcam_visualization.png
│   ├── dashboard.png
│   ├── disease_detection.png
│   ├── prediction_result.png
│   │
│   └── dataset/
│       ├── healthy.jpg
│       ├── mosaic.jpg
│       ├── redrot.jpg
│       ├── rust.jpg
│       └── yellow.jpg
│
├── Sugarcane_Disease_Detection.ipynb
├── app.py
├── labels.npy
├── resnet50_sugarcane_leaf_model.keras
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

---

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Shubhangi-thakur24/Sugarcane_Disease_Detection.git
```

### 2. Navigate to the Project Directory

```bash
cd Sugarcane_Disease_Detection
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

---

## Model Files

| File                                  | Description                                 |
| ------------------------------------- | ------------------------------------------- |
| `resnet50_sugarcane_leaf_model.keras` | Trained ResNet50 classification model       |
| `labels.npy`                          | Class label mapping                         |
| `Sugarcane_Disease_Detection.ipynb`   | Model training and experimentation notebook |
| `app.py`                              | Streamlit application                       |

---

## Limitations

- Prediction performance depends on image quality.
- Visually similar disease symptoms can cause classification errors.
- Environmental variations may affect generalization.
- The model supports only five predefined classes.
- Predictions are image-based and do not replace expert agricultural diagnosis.

---

## Future Scope

Potential improvements include:

1. Expanding the dataset with additional field images.
2. Supporting additional sugarcane diseases.
3. Implementing disease severity estimation.
4. Developing a mobile application with TensorFlow Lite.
5. Integrating IoT-based agricultural monitoring.
6. Adding multilingual and voice-enabled interaction.
7. Exploring segmentation models for disease localization.
8. Developing cloud-based model monitoring and continuous learning.

---

## Applications

- AI-assisted sugarcane crop monitoring.
- Agricultural disease classification.
- Early identification of visible leaf symptoms.
- Precision agriculture research.
- Computer vision-based agricultural applications.
- Decision-support tools for farmers and agricultural researchers.

**Important:** This system provides preliminary image-based classification and should not replace confirmation from qualified agricultural experts.

---

## References

1. He, K., Zhang, X., Ren, S., and Sun, J. (2016). Deep Residual Learning for Image Recognition. CVPR.
2. Mohanty, S. P., Hughes, D. P., and Salathé, M. (2016). Using Deep Learning for Image-Based Plant Disease Detection. Frontiers in Plant Science.
3. Selvaraju, R. R. et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. ICCV.
4. Kamilaris, A., and Prenafeta-Boldú, F. X. (2018). Deep Learning in Agriculture: A Survey. Computers and Electronics in Agriculture.
5. Krizhevsky, A., Sutskever, I., and Hinton, G. E. (2012). ImageNet Classification with Deep Convolutional Neural Networks. NeurIPS.
6. TensorFlow Documentation: [https://www.tensorflow.org/](https://www.tensorflow.org/)
7. Keras Documentation: [https://keras.io/](https://keras.io/)
8. Streamlit Documentation: [https://docs.streamlit.io/](https://docs.streamlit.io/)
9. Scikit-learn Documentation: [https://scikit-learn.org/](https://scikit-learn.org/)
10. Sugarcane Leaf Disease Dataset: [https://doi.org/10.17632/9424skmnrk.1](https://doi.org/10.17632/9424skmnrk.1)

---

## Author

**Shubhangi Thakur**

B.Tech – Computer Science and Engineering
Specialization: Artificial Intelligence and Machine Learning

- GitHub: [https://github.com/Shubhangi-thakur24](https://github.com/Shubhangi-thakur24)
- LinkedIn: [https://linkedin.com/in/shubhangi-thakur2404](https://linkedin.com/in/shubhangi-thakur2404)

**Project Contributors**

- Shubhangi Thakur — 2023BTHCSE018
- Aditya Thakur — 2023BTHCSE004

**Project Supervisor:** Mrs. Shivangee Nagar
Assistant Professor, Jagran School of Engineering

**Institution:**
Jagran Lakecity University, Bhopal, Madhya Pradesh, India.

---

\<p align="center">
&#x20; \<b>Sugarcane Disease Detection Using Transfer Learning\</b>
&#x20; \<br/>
&#x20; Applying Deep Learning and Computer Vision to Agricultural Challenges.
\</p>
