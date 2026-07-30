"""
main.py
-------
Entry point for the Cats vs Dogs SVM classification pipeline.

Run
---
    python main.py

Steps executed
--------------
1. Preprocessing  — load images, resize, grayscale, flatten, split, scale
2. Training       — PCA + SVM pipeline, cross-validation, save model
3. Evaluation     — metrics, confusion matrix, ROC curve
4. Prediction     — demo predictions on sample images
"""

from preprocess import run_preprocessing
from train      import run_training, save_scaler
from evaluate   import run_evaluation
from predict    import run_demo_predictions, load_pipeline, load_scaler
from utils      import models_path, outputs_path, ensure_dir


def main() -> None:
    print("=" * 60)
    print("  PRODIGY_ML_03 — Cats vs Dogs Classification (SVM)")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Step 1: Preprocessing
    # ------------------------------------------------------------------
    print("\n[PIPELINE] Step 1/4 — Preprocessing …")
    ensure_dir(outputs_path())
    ensure_dir(models_path())

    X_train, X_test, y_train, y_test, scaler = run_preprocessing()

    # ------------------------------------------------------------------
    # Step 2: Training
    # ------------------------------------------------------------------
    print("\n[PIPELINE] Step 2/4 — Training …")
    pipeline, cv_results = run_training(X_train, y_train)
    save_scaler(scaler)

    # ------------------------------------------------------------------
    # Step 3: Evaluation
    # ------------------------------------------------------------------
    print("\n[PIPELINE] Step 3/4 — Evaluation …")
    metrics = run_evaluation(pipeline, X_test, y_test, cv_results)

    # ------------------------------------------------------------------
    # Step 4: Demo Predictions
    # ------------------------------------------------------------------
    print("\n[PIPELINE] Step 4/4 — Demo Predictions …")
    run_demo_predictions(pipeline, scaler)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  Pipeline complete!")
    print(f"  Accuracy  : {metrics['Accuracy']}")
    print(f"  Precision : {metrics['Precision (macro)']}")
    print(f"  Recall    : {metrics['Recall (macro)']}")
    print(f"  F1 Score  : {metrics['F1 Score (macro)']}")
    print(f"  ROC AUC   : {metrics.get('ROC AUC', 'N/A')}")
    print("\n  Saved artefacts:")
    print("    models/svm_cats_dogs.pkl")
    print("    models/scaler.pkl")
    print("    outputs/ — plots + evaluation report + metrics JSON")
    print("=" * 60)


if __name__ == "__main__":
    main()
