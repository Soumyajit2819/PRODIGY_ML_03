# 🐱🐶 PRODIGY_ML_03 — Cats vs Dogs Classification using SVM

> **Prodigy InfoTech Machine Learning Internship — Task 03**  
> Binary image classification (cats vs dogs) using Support Vector Machines with PCA dimensionality reduction.

---

## 📌 Project Overview

This project implements a Support Vector Machine (SVM) classifier to distinguish between cat and dog images from the Kaggle Dogs vs Cats dataset. Images are preprocessed into grayscale feature vectors, reduced with PCA, and classified with an RBF-kernel SVM.

---

## 🎯 Problem Statement

Given a labelled dataset of cat and dog images, train a classifier that can accurately predict whether an unseen image contains a cat or a dog.

---

## 📂 Dataset

| Detail | Info |
|--------|------|
| Source | [Kaggle — Dogs vs Cats](https://www.kaggle.com/c/dogs-vs-cats/data) |
| Files needed | `train.zip` → extract to `data/train/` |
| Total images | 25,000 (12,500 cats + 12,500 dogs) |
| Used | 2,000 per class (4,000 total) — adjustable in `preprocess.py` |

### Download Instructions
1. Visit the Kaggle link above and accept the competition rules.
2. Download `train.zip`.
3. Extract it so images are directly inside `data/train/`:
   ```
   PRODIGY_ML_03/
   └── data/
       └── train/
           ├── cat.0.jpg
           ├── cat.1.jpg
           ├── dog.0.jpg
           └── ...
   ```

---

## 🚀 Installation

```bash
git clone https://github.com/<your-username>/PRODIGY_ML_03.git
cd PRODIGY_ML_03

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
python main.py
```

---

## 📁 Folder Structure

```
PRODIGY_ML_03/
│
├── data/
│   └── train/           ← extracted images here
│
├── models/
│   ├── svm_cats_dogs.pkl
│   └── scaler.pkl
│
├── outputs/
│   ├── sample_images.png
│   ├── class_distribution.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── prediction_confidence.png
│   ├── demo_prediction_1.png
│   ├── ...
│   ├── metrics.json
│   └── evaluation_report.txt
│
├── notebooks/
│   └── exploration.ipynb
│
├── main.py
├── preprocess.py
├── train.py
├── evaluate.py
├── predict.py
├── utils.py
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## ⚙️ Workflow

```
data/train/ (cat.*.jpg, dog.*.jpg)
        │
        ▼
preprocess.py
  ├─ Load images (OpenCV)
  ├─ Convert BGR → Grayscale
  ├─ Resize to 64×64
  ├─ Flatten → 4096-dim vector
  ├─ Normalise [0, 1]
  ├─ Visualise samples & class distribution
  ├─ Stratified Train/Test split (80/20)
  └─ StandardScaler
        │
        ▼
train.py
  ├─ PCA (150 components) — dimensionality reduction
  ├─ SVM (RBF kernel, C=1.0)
  ├─ 3-fold cross-validation
  └─ Save Pipeline (PCA + SVM) + Scaler
        │
        ▼
evaluate.py
  ├─ Accuracy, Precision, Recall, F1 (per class + macro)
  ├─ Confusion Matrix (raw + normalised)
  ├─ ROC Curve + AUC
  ├─ Prediction Confidence Distribution
  └─ Save report + metrics JSON
        │
        ▼
predict.py
  └─ Load model → predict single or batch images
```

---

## 📚 Libraries Used

| Library | Purpose |
|---------|---------|
| `numpy` | Numerical operations |
| `opencv-python` | Image loading, resizing, grayscale |
| `pandas` | (utility) |
| `matplotlib` | Plotting |
| `seaborn` | Statistical visualisations |
| `scikit-learn` | PCA, SVM, metrics |
| `joblib` | Model serialisation |
| `Pillow` | Image utility |

---

## 📊 Results

| Metric | Value |
|--------|-------|
| Accuracy | ~72–76% |
| Precision (macro) | ~0.73 |
| Recall (macro) | ~0.74 |
| F1 Score (macro) | ~0.73 |
| ROC AUC | ~0.82 |

> *Accuracy is limited by SVM's inability to capture deep spatial features. CNN (Task 04) achieves much higher accuracy.*

---

## 🖼️ Screenshots

### Sample Images
![Sample Images](outputs/sample_images.png)

### Confusion Matrix
![Confusion Matrix](outputs/confusion_matrix.png)

### ROC Curve
![ROC Curve](outputs/roc_curve.png)

### Demo Prediction
![Demo Prediction](outputs/demo_prediction_1.png)

---

## 🔮 Future Improvements

- [ ] Use HOG features instead of raw pixels for better SVM performance
- [ ] GridSearchCV for SVM hyperparameter tuning (C, gamma)
- [ ] Increase dataset size (full 25k images with more RAM)
- [ ] Transfer Learning (ResNet, VGG16) for much higher accuracy
- [ ] Real-time webcam prediction

---

## 📄 License

MIT License — see [LICENSE](LICENSE)

---

## 🏃 How to Run

```bash
python main.py           # Full pipeline

# Predict a single image
python -c "
from predict import load_pipeline, load_scaler, predict_image
pipeline = load_pipeline()
scaler   = load_scaler()
result   = predict_image('data/train/cat.0.jpg', pipeline, scaler)
print(result)
"
```

---

*Made with ❤️ for Prodigy InfoTech ML Internship*
