
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

import joblib

# ---------------------------------
# 1. Load dataset
# ---------------------------------

DATA_PATH = "data/incidents.csv"

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Original shape:", df.shape)

# ---------------------------------
# 2. Inspect and clean dataset
# ---------------------------------

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

df = df.drop_duplicates()
df = df.dropna(subset=[
    "Incident Description",
    "Category",
    "Priority"
])

df["Incident Description"] = (
    df["Incident Description"].astype(str).str.strip()
)

df["Category"] = df["Category"].astype(str).str.strip()
df["Priority"] = df["Priority"].astype(str).str.strip()

df = df[df["Incident Description"] != ""]

print("\nCleaned dataset shape:", df.shape)

print("\nCategory distribution:")
print(df["Category"].value_counts())

print("\nPriority distribution:")
print(df["Priority"].value_counts())

# ---------------------------------
# 3. Separate input and target data
# ---------------------------------

X = df["Incident Description"]

# We predict two different targets:
y_category = df["Category"]
y_priority = df["Priority"]

# Keep the same train/test rows for both tasks.
# Stratifying on category-priority combinations
# keeps all combinations represented.
combined_labels = (
    y_category.astype(str) + "_" + y_priority.astype(str)
)

X_train, X_test, y_cat_train, y_cat_test, y_pri_train, y_pri_test = (
    train_test_split(
        X,
        y_category,
        y_priority,
        test_size=0.20,
        random_state=42,
        stratify=combined_labels
    )
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# ---------------------------------
# 4. Define three models
# ---------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    ),

    "Linear SVM": LinearSVC(
        class_weight="balanced",
        random_state=42
    )
}

os.makedirs("models", exist_ok=True)
os.makedirs("evaluation", exist_ok=True)

results = []

# ---------------------------------
# 5. Train and evaluate both tasks
# ---------------------------------

tasks = {
    "Category": (y_cat_train, y_cat_test),
    "Priority": (y_pri_train, y_pri_test)
}

for task_name, (y_train, y_test) in tasks.items():

    print("\n" + "=" * 50)
    print("PREDICTION TASK:", task_name)
    print("=" * 50)

    for model_name, classifier in models.items():

        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2),
                max_features=5000
            )),
            ("classifier", classifier)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        )
        recall = recall_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        )
        f1 = f1_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        )

        print("\nModel:", model_name)
        print("Accuracy:", round(accuracy, 4))
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("F1-score:", round(f1, 4))

        print("\nClassification report:")
        print(classification_report(
            y_test,
            predictions,
            zero_division=0
        ))

        results.append({
            "Task": task_name,
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1
        })

        # Save the complete fitted pipeline
        safe_task = task_name.lower()
        safe_model = model_name.lower().replace(" ", "_")

        joblib.dump(
            pipeline,
            f"models/{safe_task}_{safe_model}.joblib"
        )

        # Save confusion matrix
        labels = sorted(y_test.unique())

        cm = confusion_matrix(
            y_test,
            predictions,
            labels=labels
        )

        plt.figure(figsize=(7, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels
        )

        plt.title(f"{task_name} - {model_name}")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()

        plt.savefig(
            f"evaluation/{safe_task}_{safe_model}_cm.png"
        )

        plt.close()

# ---------------------------------
# 6. Save model comparison results
# ---------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    "evaluation/model_comparison.csv",
    index=False
)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

print("\nAll models trained and saved successfully!")
