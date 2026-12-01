# Sugarcane_Disease_Detection
## Model Performance and Evaluation

The Sugarcane Disease Detection model uses a ResNet50-based deep learning architecture to classify sugarcane leaf images into five categories:

- Healthy
- Mosaic
- Red Rot
- Rust
- Yellow

The model's performance should be evaluated using standard classification metrics. These metrics help measure how accurately the model identifies diseases and how reliably it distinguishes between different leaf conditions.

### Evaluation Metrics

**1. Accuracy**

Accuracy measures the proportion of correctly classified images out of the total images evaluated.

Formula:

Accuracy = (TP + TN) / (TP + TN + FP + FN)

**2. Precision**

Precision measures how many images predicted as a particular class actually belong to that class.

Formula:

Precision = TP / (TP + FP)

**3. Recall**

Recall measures how many actual images belonging to a class are correctly identified by the model.

Formula:

Recall = TP / (TP + FN)

**4. F1-Score**

The F1-score is the harmonic mean of precision and recall. It provides a balanced measure of model performance.

Formula:

F1-Score = 2 × (Precision × Recall) / (Precision + Recall)

### Confusion Matrix

A confusion matrix helps evaluate the model by comparing actual labels with predicted labels. It shows correctly classified and incorrectly classified images for each disease category.

### Performance Results

| Evaluation Metric | Result |
|---|---|
| Accuracy | To be added |
| Precision | To be added |
| Recall | To be added |
| F1-Score | To be added |

*Note: Replace the placeholder values with the actual results obtained by evaluating the trained model on an independent test dataset.*

### Model Evaluation

The model can be evaluated using a classification report and confusion matrix. These results help identify which disease categories are detected accurately and which categories may require further improvement.
