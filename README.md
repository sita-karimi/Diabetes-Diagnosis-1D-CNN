# Diabetes Diagnosis with a 1D Convolutional Neural Network

A deep learning model that classifies patients as healthy or diabetic from 10 numerical clinical features, using the classic scikit-learn diabetes dataset.

**Accuracy: 79.0% · ROC-AUC: 0.846 · Recall (Diabetic): 88.0%**

---

## 🩺 Overview

Early and accurate diagnosis of diabetes has a direct impact on treatment outcomes and quality of life. This project builds a 1D-CNN classifier — normally used for sequential/time-series data — and applies it to a fixed-length tabular feature vector, treating each sample's 10 clinical features as a short "signal" the network can learn local patterns from.

The pipeline covers preprocessing, model design, training, and a full evaluation (confusion matrix, classification report, ROC curve, and prediction-probability distribution).

---

## 📊 Dataset

- **Source:** scikit-learn diabetes dataset — available via `sklearn.datasets.load_diabetes`
- **Samples:** 442 (212 diabetic, 230 healthy - after thresholding)
- **Features:** 10 continuous features per sample — age, sex, body mass index (BMI), blood pressure, and S1-S6 (six blood serum measurements)
- **Target Binarization:** Quantitative disease progression score converted to binary using threshold 127 (Diabetic > 127, Healthy ≤ 127)
- **Split:** 80/20 train/test, stratified to preserve class balance
- **Preprocessing:** Z-score standardization (mean/std computed on the training set only, then applied to the test set to avoid data leakage). Each sample is reshaped to (10, 1) for the Conv1D input.

---

## 🧠 Model Architecture

A sequential 1D-CNN built with TensorFlow/Keras:

| Block | Layers |
|-------|--------|
| **Conv Block 1** | Conv1D(32, kernel=3) → BatchNorm → MaxPooling1D(2) |
| **Conv Block 2** | Conv1D(64, kernel=3) → BatchNorm → MaxPooling1D(2) |
| **Classifier** | GlobalAveragePooling1D → Dense(128, ReLU) → Dropout(0.5) → Dense(64, ReLU) → Dropout(0.3) → Dense(1, Sigmoid) |

**Training setup:** Adam optimizer · Binary Cross-Entropy loss · 30 epochs · batch size 32 · 20% validation split · tracked metrics: accuracy, AUC, recall, precision.

---

## 📈 Results

| Metric | Diabetic | Healthy | Overall |
|--------|----------|---------|---------|
| **Precision** | 0.77 | 0.81 | – |
| **Recall** | 0.88 | 0.67 | – |
| **F1-score** | 0.82 | 0.73 | – |
| **Support** | 50 | 39 | 89 |
| **Accuracy** | | | **0.79** |
| **ROC-AUC** | | | **0.846** |

**Confusion matrix (test set, n=89):**

| | Predicted Diabetic | Predicted Healthy |
|---|-------------------|-------------------|
| **Actual Diabetic** | 44 | 6 |
| **Actual Healthy** | 13 | 26 |

Out of 50 truly diabetic cases, only 6 were missed (false negatives) — an important property for a clinical screening context, where minimizing missed diagnoses matters more than minimizing false alarms. The predicted-probability distribution also shows the model is highly confident on most samples, with very few predictions landing near the 0.5 decision threshold.

### Confusion Matrix

![Confusion Matrix](Figure_1diabet.png)

*Confusion matrix by count and percentage*

### ROC Curve

![ROC Curve](Figure_3%20diabet.png)

*ROC curve with AUC = 0.846*

### Predicted Probability Distribution

![Probability Distribution](Figure_4.diabetes.png)

*Predicted probability distribution showing clear class separation*

---

## ⚙️ Tech Stack

- **Python** · TensorFlow / Keras · Scikit-learn · NumPy · Matplotlib · Seaborn

---

## 🚀 How to Run

```bash
# Clone the repository
git clone https://github.com/sita-karimi/diabetes-diagnosis-cnn.git
cd diabetes-diagnosis-cnn

# Install dependencies
pip install tensorflow scikit-learn matplotlib seaborn numpy

# Run the model
python diabetes.py
