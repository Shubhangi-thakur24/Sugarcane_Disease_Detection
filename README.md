# Sugarcane Disease Detection Using Deep Learning

## Project Overview

Sugarcane is one of the most important commercial crops, but its production can be affected by several leaf diseases. Identifying these diseases at an early stage is important for protecting crop health, reducing losses, and improving agricultural productivity.

**Sugarcane Disease Detection** is a deep learning-based image classification project that identifies sugarcane leaf diseases from images. The system uses a ResNet50-based convolutional neural network (CNN) to analyze leaf images and classify them into five categories.

The project also includes a web application built using Streamlit, allowing users to upload a sugarcane leaf image and receive a predicted disease category.

The main objective is to make disease identification more accessible through computer vision and deep learning.

## Live Application

Try the deployed application:

[Open Sugarcane Disease Detection Application](https://sugarcane-disease-detection-lptv.onrender.com/)

## Project Objectives

- Develop an automated sugarcane leaf disease classification system.
- Apply deep learning and computer vision techniques to agricultural images.
- Classify sugarcane leaves into five different categories.
- Build an easy-to-use web interface using Streamlit.
- Explore how AI can support early disease identification in agriculture.

## Diseases and Categories

The model is designed to classify sugarcane leaf images into the following five categories:

| Category | Description |
|---|---|
| Healthy | Sugarcane leaves without visible disease symptoms. |
| Mosaic | A disease category associated with mosaic-like patterns on leaves. |
| Red Rot | A major sugarcane disease associated with red rot symptoms. |
| Rust | A disease category associated with rust-like symptoms on leaves. |
| Yellow | A disease category associated with yellowing symptoms. |

### Dataset Sample Images

The following images can be added to showcase examples from each category.

| Healthy | Mosaic |
|---|---|
| ![Healthy Leaf](assets/dataset/healthy.jpg) | ![Mosaic Leaf](assets/dataset/mosaic.jpg) |

| Red Rot | Rust |
|---|---|
| ![Red Rot Leaf](assets/dataset/redrot.jpg) | ![Rust Leaf](assets/dataset/rust.jpg) |

| Yellow |
|---|
| ![Yellow Leaf](assets/dataset/yellow.jpg) |

*Note: Add the corresponding original dataset images to the `assets/dataset/` directory for these images to appear.*

## Dataset Information

The project uses the **Sugarcane Leaf Disease Dataset**, available on Mendeley Data.

**Dataset Details:**

- Dataset Name: Sugarcane Leaf Disease Dataset
- Total Images: 2,569
- Number of Categories: 5
- Image Format: JPG
- Image Type: RGB
- Collection Method: Manually collected smartphone images
- Collection Location: Maharashtra, India
- Published: 19 August 2022
- Version: 1
- Contributors: Swapnil Daphal and Sanjay Koli
- Institution: Savitribai Phule Pune University
- License: CC BY 4.0

**Dataset Categories:**

1. Healthy
2. Mosaic
3. Redrot
4. Rust
5. Yellow

**Dataset Source:**

https://data.mendeley.com/datasets/9424skmnrk/1

**DOI:** https://doi.org/10.17632/9424skmnrk.1

The dataset contains RGB images with varying image dimensions. These images provide the visual information required for training and evaluating the classification model.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| TensorFlow | Deep learning framework |
| Keras | Model development and inference |
| ResNet50 | Image classification architecture |
| NumPy | Numerical operations and array processing |
| Streamlit | Web application development |
| OpenCV / PIL | Image processing |
| Jupyter Notebook | Model development and experimentation |
| Git and GitHub | Version control and project hosting |

## Model Architecture

The project uses **ResNet50**, a deep convolutional neural network architecture designed for image recognition and classification tasks.

ResNet50 uses residual connections, which help information and gradients flow through deeper network layers. This makes it useful for learning complex visual patterns from images.

### Working Process

The overall workflow of the system is:

1. Input Image: The user uploads a sugarcane leaf image.
2. Image Preprocessing: The uploaded image is prepared for model inference.
3. Feature Extraction: The ResNet50-based network extracts relevant visual features.
4. Classification: The trained model predicts the most likely disease category.
5. Prediction Output: The application displays the predicted category to the user.

### Model Workflow

![Model Architecture](assets/model_architecture.png)

*Add the model architecture or workflow diagram at `assets/model_architecture.png`.*

## Model Performance and Evaluation

Evaluating a classification model is important for understanding how reliably it identifies different sugarcane leaf categories.

The model should be evaluated using an independent test dataset that was not used during training.

The following metrics can be used to measure classification performance.

### 1. Accuracy

Accuracy measures the proportion of correctly classified samples among all evaluated samples.

**Formula:**

Accuracy = (TP + TN) / (TP + TN + FP + FN)

### 2. Precision

Precision measures how many samples predicted as a particular class actually belong to that class.

**Formula:**

Precision = TP / (TP + FP)

### 3. Recall

Recall measures how many actual samples belonging to a particular class are correctly identified.

**Formula:**

Recall = TP / (TP + FN)

### 4. F1-Score

The F1-score is the harmonic mean of precision and recall. It provides a balanced evaluation of both metrics.

**Formula:**

F1-Score = 2 × (Precision × Recall) / (Precision + Recall)

### 5. Confusion Matrix

A confusion matrix compares actual class labels with predicted class labels. It helps identify correctly classified and incorrectly classified images across all five categories.

For a five-class classification problem, the confusion matrix contains five rows and five columns.

### Understanding the Variables

| Variable | Meaning |
|---|---|
| TP | True Positive |
| TN | True Negative |
| FP | False Positive |
| FN | False Negative |

For multiclass classification, these values are calculated for each class using a one-vs-rest approach.

### Model Performance Results

| Evaluation Metric | Result |
|---|---|
| Accuracy | To be updated |
| Macro Precision | To be updated |
| Macro Recall | To be updated |
| Macro F1-Score | To be updated |

*Important: The actual metric values must be calculated using the trained model and independent test data. Do not treat placeholder values as measured results.*

### Performance Visualization

Add the following evaluation images after generating them from the model:

**Confusion Matrix**

![Confusion Matrix](assets/confusion_matrix.png)

**Training and Validation Accuracy**

![Accuracy Graph](assets/accuracy_graph.png)

**Training and Validation Loss**

![Loss Graph](assets/loss_graph.png)

*The above images are optional until the corresponding evaluation plots are generated.*

## Project Structure

The repository is organized as follows:

```text
Sugarcane_Disease_Detection/
│
├── .streamlit/
│
├── Sugarcane_Disease_Detection.ipynb
│
├── app.py
│
├── labels.npy
│
├── resnet50_sugarcane_leaf_model.keras
│
├── requirements.txt
│
├── README.md
│
├── LICENSE
│
├── .gitignore
│
└── assets/
    ├── model_architecture.png
    ├── confusion_matrix.png
    ├── accuracy_graph.png
    ├── loss_graph.png
    │
    └── dataset/
        ├── healthy.jpg
        ├── mosaic.jpg
        ├── redrot.jpg
        ├── rust.jpg
        └── yellow.jpg
```

*The `assets/` directory and its image files should be added to the repository if they do not already exist.*

## Installation and Setup

Follow these steps to run the project locally.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Shubhangi-thakur24/Sugarcane_Disease_Detection.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Sugarcane_Disease_Detection
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
streamlit run app.py
```

The application will open in your browser. If it does not open automatically, visit:

```text
http://localhost:8501
```

## How to Use the Application

1. Open the deployed application or run it locally.
2. Upload an image of a sugarcane leaf.
3. Allow the application to process the uploaded image.
4. View the predicted disease category.
5. Use the prediction as an initial indication for further inspection.

## Model File

The trained model is included in the repository:

```text
resnet50_sugarcane_leaf_model.keras
```

The class-label information is stored in:

```text
labels.npy
```

These files are used by the application for loading the trained model and interpreting its output.

## Applications

This project demonstrates how deep learning can be applied to agricultural image classification.

Potential applications include:

- Early identification of sugarcane leaf disease symptoms.
- Agricultural image classification.
- AI-assisted crop monitoring.
- Research and experimentation in precision agriculture.
- Development of accessible agricultural support tools.

The system is intended as a preliminary image-based classification tool, not a replacement for expert agricultural diagnosis.

## Limitations

- Model predictions depend on the quality of uploaded images.
- Different lighting conditions and backgrounds may affect prediction quality.
- Similar visual symptoms across disease categories can cause misclassification.
- Performance on images from environments outside the training dataset may differ.
- Predictions should be verified by agricultural experts before making crop-treatment decisions.

## Future Improvements

The project can be enhanced through the following improvements:

- Increase dataset diversity with images collected from different agricultural environments.
- Improve model performance through hyperparameter tuning and additional experimentation.
- Add class-wise performance analysis.
- Integrate explainable AI techniques to make predictions easier to interpret.
- Develop a mobile-friendly interface.
- Add multilingual support for farmers.
- Explore real-time disease detection using a mobile camera.
- Provide expert-reviewed guidance for disease management.

## Contribution

Contributions, suggestions, and improvements are welcome.

If you would like to contribute:

1. Fork the repository.
2. Create a new branch.
3. Make your changes.
4. Commit your changes.
5. Submit a pull request.

## Author

**Project Repository:**  
https://github.com/Shubhangi-thakur24/Sugarcane_Disease_Detection

## Acknowledgements

We acknowledge the contributors of the Sugarcane Leaf Disease Dataset published on Mendeley Data:

Swapnil Daphal and Sanjay Koli.

We also acknowledge the open-source communities behind TensorFlow, Keras, Python, Streamlit, and other technologies used in this project.

## License

The source-code license is specified in the repository's `LICENSE` file.

The dataset is published under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license. Please refer to the original dataset page for attribution and usage requirements.

Dataset: https://doi.org/10.17632/9424skmnrk.1

---

**Sugarcane Disease Detection** demonstrates the application of deep learning and computer vision to agricultural challenges, with the aim of making image-based disease identification more accessible.
