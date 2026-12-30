
# ============================================
# HEART DISEASE PREDICTION
# Hybrid Feature Selection + Ensemble Learning
# ============================================

from pathlib import Path
from functools import partial
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ucimlrepo import fetch_ucirepo

from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, mutual_info_classif, RFE
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)


# ============================================
# 1. PROJECT PATHS
# ============================================

BASE_DIR = Path(__file__).resolve().parent

ARTIFACT_DIR = BASE_DIR / "artifacts"

ARTIFACT_DIR.mkdir(exist_ok=True)

MODEL_PATH = ARTIFACT_DIR / "heart_model.joblib"

MODEL_PATHS = {
    "Logistic Regression": ARTIFACT_DIR / "logistic_model.joblib",
    "Random Forest": ARTIFACT_DIR / "random_forest_model.joblib",
    "Hybrid MI + RFE + Ensemble": MODEL_PATH,
}

METRICS_PATH = ARTIFACT_DIR / "metrics.json"

RANDOM_STATE = 42


# ============================================
# 2. LOAD DATASET
# ============================================

def load_dataset():

    print("\nDownloading Heart Disease dataset...")

    # UCI Heart Disease dataset ID = 45
    dataset = fetch_ucirepo(id=45)

    X = dataset.data.features.copy()

    y = dataset.data.targets.iloc[:, 0].copy()

    # Convert target to numeric
    y = pd.to_numeric(y, errors="coerce")

    # Remove rows with missing target values
    valid_rows = y.notna()

    X = X.loc[valid_rows].copy()

    y = y.loc[valid_rows].copy()

    # Original target:
    # 0 = No disease
    # 1,2,3,4 = Disease present

    y = (y > 0).astype(int)

    # Replace ? with missing values
    X = X.replace("?", np.nan)

    # Convert all features to numeric
    for column in X.columns:

        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    X = X.reset_index(drop=True)

    y = y.reset_index(drop=True)

    print("\nDataset downloaded successfully!")

    print("Dataset shape:", X.shape)

    print("\nTarget distribution:")

    print(y.value_counts())

    print("\nFeature names:")

    print(list(X.columns))

    return X, y


# ============================================
# 3. CREATE HYBRID MODEL
# ============================================

def create_hybrid_model(number_of_features):

    # First stage: Mutual Information
    mi_k = min(10, number_of_features)

    # Second stage: Recursive Feature Elimination
    rfe_k = min(7, mi_k)

    mi_selector = SelectKBest(
        score_func=partial(mutual_info_classif, random_state=2),
        k=mi_k
    )

    rfe_selector = RFE(
        estimator=RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE
        ),
        n_features_to_select=rfe_k
    )

    # Ensemble classifiers
    ensemble = VotingClassifier(

        estimators=[

            (
                "logistic",
                LogisticRegression(
                    max_iter=2000
                )
            ),

            (
                "random_forest",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=RANDOM_STATE,
                    class_weight="balanced"
                )
            ),

            (
                "svm",
                SVC(
                    probability=True,
                    class_weight="balanced",
                    random_state=RANDOM_STATE
                )
            )

        ],

        voting="soft"
    )

    # Complete ML pipeline
    model = Pipeline([

        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "mutual_information",
            mi_selector
        ),

        (
            "rfe",
            rfe_selector
        ),

        (
            "ensemble",
            ensemble
        )

    ])

    return model


# ============================================
# 4. SAVE CONFUSION MATRIX GRAPH
# ============================================

def save_confusion_matrix_graph(
    y_test,
    predictions,
    model_name,
    filename
):

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    image = ax.imshow(
        cm,
        interpolation="nearest"
    )

    ax.set_title(
        f"Confusion Matrix\n{model_name}",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel("Predicted Label", fontsize=11)

    ax.set_ylabel("Actual Label", fontsize=11)

    ax.set_xticks([0, 1])

    ax.set_yticks([0, 1])

    ax.set_xticklabels([
        "No Disease (0)",
        "Disease (1)"
    ])

    ax.set_yticklabels([
        "No Disease (0)",
        "Disease (1)"
    ])

    # Display numerical values in each cell
    for i in range(2):

        for j in range(2):

            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=16,
                fontweight="bold"
            )

    fig.colorbar(image, ax=ax)

    fig.tight_layout()

    fig.savefig(
        ARTIFACT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Confusion matrix saved:", filename)


# ============================================
# 5. SAVE ROC CURVE GRAPH
# ============================================

def save_roc_curve_graph(roc_data):

    fig, ax = plt.subplots(figsize=(9, 7))

    # Random classifier reference line
    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    # Plot ROC curve for each model
    for model_name, fpr, tpr, auc_value in roc_data:

        ax.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{model_name} (AUC = {auc_value:.3f})"
        )

    ax.set_title(
        "ROC Curve - Model Comparison",
        fontsize=15,
        fontweight="bold"
    )

    ax.set_xlabel(
        "False Positive Rate",
        fontsize=12
    )

    ax.set_ylabel(
        "True Positive Rate",
        fontsize=12
    )

    ax.set_xlim(0, 1)

    ax.set_ylim(0, 1.05)

    ax.legend(loc="lower right")

    ax.grid(alpha=0.3)

    fig.tight_layout()

    filename = "roc_curve_comparison.png"

    fig.savefig(
        ARTIFACT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("ROC curve saved:", filename)


# ============================================
# 6. SAVE MODEL COMPARISON GRAPH
# ============================================

def save_model_comparison_graph(results):

    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1_score",
        "roc_auc"
    ]

    model_names = list(results.keys())

    x = np.arange(len(metric_names))

    width = 0.25

    fig, ax = plt.subplots(figsize=(13, 7))

    # Draw bars for every model
    for index, model_name in enumerate(model_names):

        values = [
            results[model_name]["test_metrics"][metric]
            for metric in metric_names
        ]

        ax.bar(
            x + index * width,
            values,
            width,
            label=model_name
        )

    ax.set_title(
        "Performance Comparison of ML Models",
        fontsize=15,
        fontweight="bold"
    )

    ax.set_xlabel(
        "Evaluation Metrics",
        fontsize=12
    )

    ax.set_ylabel(
        "Score",
        fontsize=12
    )

    ax.set_xticks(x + width)

    ax.set_xticklabels(metric_names)

    ax.set_ylim(0, 1.1)

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.3
    )

    fig.tight_layout()

    filename = "model_comparison.png"

    fig.savefig(
        ARTIFACT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Model comparison graph saved:", filename)


# ============================================
# 7. MAIN TRAINING FUNCTION
# ============================================

def main():

    # Load dataset
    X, y = load_dataset()

    # Split dataset into training and testing data
    X_train, X_test, y_train, y_test = train_test_split(

        X,
        y,

        test_size=0.20,

        random_state=RANDOM_STATE,

        stratify=y

    )

    print("\nTraining samples:", len(X_train))

    print("Testing samples:", len(X_test))


    # ========================================
    # 8. DEFINE MODELS
    # ========================================

    models = {

        "Logistic Regression": Pipeline([

            (
                "imputer",
                SimpleImputer(strategy="median")
            ),

            (
                "classifier",
                LogisticRegression(max_iter=2000)
            )

        ]),

        "Random Forest": Pipeline([

            (
                "imputer",
                SimpleImputer(strategy="median")
            ),

            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=RANDOM_STATE,
                    class_weight="balanced"
                )
            )

        ]),

        "Hybrid MI + RFE + Ensemble": create_hybrid_model(
            X.shape[1]
        )

    }


    # ========================================
    # 9. CROSS VALIDATION
    # ========================================

    cv = StratifiedKFold(

        n_splits=5,

        shuffle=True,

        random_state=RANDOM_STATE

    )

    scoring = {

        "accuracy": "accuracy",

        "precision": "precision",

        "recall": "recall",

        "f1": "f1",

        "roc_auc": "roc_auc"

    }

    results = {}

    final_hybrid_model = None

    # Stores ROC curve data for all models
    roc_data = []


    # ========================================
    # 10. TRAIN AND EVALUATE EACH MODEL
    # ========================================

    for name, model in models.items():

        print("\n================================")

        print("MODEL:", name)

        print("================================")

        cv_results = cross_validate(

            model,

            X_train,

            y_train,

            cv=cv,

            scoring=scoring,

            error_score="raise"

        )

        print("\nCross-validation results:")

        for metric in scoring:

            mean_value = cv_results[
                "test_" + metric
            ].mean()

            std_value = cv_results[
                "test_" + metric
            ].std()

            print(
                f"{metric}: {mean_value:.4f} "
                f"+/- {std_value:.4f}"
            )


        # Train on complete training split
        fitted_model = clone(model)

        fitted_model.fit(X_train, y_train)


        # Test predictions
        predictions = fitted_model.predict(X_test)

        probabilities = fitted_model.predict_proba(X_test)[:, 1]


        # ====================================
        # 11. CONFUSION MATRIX GRAPH
        # ====================================

        safe_name = (
            name.lower()
            .replace(" ", "_")
            .replace("+", "plus")
        )

        cm_filename = f"confusion_matrix_{safe_name}.png"

        save_confusion_matrix_graph(
            y_test,
            predictions,
            name,
            cm_filename
        )


        # ====================================
        # 12. ROC CURVE DATA
        # ====================================

        fpr, tpr, thresholds = roc_curve(
            y_test,
            probabilities
        )

        model_auc = roc_auc_score(
            y_test,
            probabilities
        )

        roc_data.append(
            (name, fpr, tpr, model_auc)
        )


        # ====================================
        # 13. CONFUSION MATRIX VALUES
        # ====================================

        tn, fp, fn, tp = confusion_matrix(

            y_test,

            predictions,

            labels=[0, 1]

        ).ravel()


        # ====================================
        # 14. CALCULATE EVALUATION METRICS
        # ====================================

        metrics = {

            "accuracy": float(
                accuracy_score(y_test, predictions)
            ),

            "precision": float(
                precision_score(
                    y_test,
                    predictions,
                    zero_division=0
                )
            ),

            "recall": float(
                recall_score(
                    y_test,
                    predictions,
                    zero_division=0
                )
            ),

            "specificity": float(
                tn / (tn + fp)
            ) if (tn + fp) else 0.0,

            "f1_score": float(
                f1_score(
                    y_test,
                    predictions,
                    zero_division=0
                )
            ),

            "roc_auc": float(
                model_auc
            ),

            "confusion_matrix": [
                [int(tn), int(fp)],
                [int(fn), int(tp)]
            ]

        }


        results[name] = {

            "cross_validation": {

                metric: float(
                    cv_results["test_" + metric].mean()
                )

                for metric in scoring

            },

            "test_metrics": metrics

        }


        print("\nTest Set Results:")

        for metric, value in metrics.items():

            print(metric, ":", value)


        print("\nClassification Report:")

        print(
            classification_report(
                y_test,
                predictions,
                zero_division=0
            )
        )


        # ====================================
        # 15. SAVE FITTED MODEL
        # ====================================

        if name in MODEL_PATHS:

            joblib.dump(
                fitted_model,
                MODEL_PATHS[name]
            )

            print("\nSaved model:", MODEL_PATHS[name].name)

        if name == "Hybrid MI + RFE + Ensemble":

            mi = fitted_model.named_steps[
                "mutual_information"
            ]

            rfe = fitted_model.named_steps["rfe"]

            mi_features = X.columns[mi.get_support()]

            selected_features = mi_features[
                rfe.get_support()
            ].tolist()

            print("\nSelected Features:")

            print(selected_features)

            results[name]["selected_features"] = (
                selected_features
            )

            final_hybrid_model = fitted_model


    # ========================================
    # 16. GENERATE ROC CURVE
    # ========================================

    save_roc_curve_graph(roc_data)


    # ========================================
    # 17. GENERATE MODEL COMPARISON GRAPH
    # ========================================

    save_model_comparison_graph(results)


    # ========================================
    # 18. SAVE EVALUATION METRICS
    # ========================================

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )


    # ========================================
    # 20. FINAL OUTPUT
    # ========================================

    print("\n================================")

    print("PROJECT TRAINING COMPLETED!")

    print("================================")

    print("\nModel saved at:")

    print(MODEL_PATH)

    print("\nMetrics saved at:")

    print(METRICS_PATH)

    print("\nAll graphs saved inside:")

    print(ARTIFACT_DIR)

    print("\nGenerated graph files:")

    for graph_file in sorted(
        ARTIFACT_DIR.glob("*.png")
    ):

        print(" -", graph_file.name)


# ============================================
# 21. PROGRAM ENTRY POINT
# ============================================

if __name__ == "__main__":

    main()
