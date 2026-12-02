"""Steps 2-6 - Clean, TF-IDF, train 3 models per target, evaluate, plot, save the best.
Usage:  python train.py                       (uses data/incidents.csv)
        python train.py --data my_file.csv    (your own dataset)"""
import argparse
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from eda import run_eda
from preprocess import clean_text


def make_models():
    return {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1),
    }


def load_and_clean(path):
    df = pd.read_csv(path)
    if "title" not in df.columns:
        df["title"] = ""
    df = df.dropna(subset=["description", "category", "priority"])           # missing values
    df = df.drop_duplicates(subset=["title", "description", "category", "priority"]).reset_index(drop=True)
    df["raw"] = df["title"].fillna("") + " " + df["description"]
    df["text"] = df["raw"].apply(clean_text)                                  # cleaning + stemming
    df = df[df["text"].str.len() > 0]
    return df


def main(data_path="data/incidents.csv"):
    os.makedirs("results", exist_ok=True); os.makedirs("models", exist_ok=True)
    df = load_and_clean(data_path)
    print(f"Rows after cleaning: {len(df)}")
    run_eda(df)

    rows, best, chosen = [], {}, {}
    for target in ["category", "priority"]:
        X_train, X_test, y_train, y_test = train_test_split(
            df["text"], df[target], test_size=0.2, stratify=df[target], random_state=42)
        labels = sorted(df[target].unique())
        best_score = -1
        for name, clf in make_models().items():
            pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2)), ("clf", clf)])
            cv = cross_val_score(pipe, X_train, y_train, cv=5, scoring="f1_macro")
            pipe.fit(X_train, y_train)
            pred = pipe.predict(X_test)
            rep = classification_report(y_test, pred, output_dict=True, zero_division=0)
            row = {
                "target": target, "model": name,
                "accuracy": accuracy_score(y_test, pred),
                "precision_macro": precision_score(y_test, pred, average="macro", zero_division=0),
                "recall_macro": recall_score(y_test, pred, average="macro", zero_division=0),
                "f1_macro": f1_score(y_test, pred, average="macro", zero_division=0),
                "f1_weighted": f1_score(y_test, pred, average="weighted", zero_division=0),
                "cv_f1_mean": float(np.mean(cv)), "cv_f1_std": float(np.std(cv)),
                "p1_recall": rep.get("P1", {}).get("recall", np.nan) if target == "priority" else np.nan,
            }
            rows.append(row)
            tag = f"{target}_{name.replace(' ', '_').lower()}"
            with open(f"results/report_{tag}.txt", "w") as f:
                f.write(f"{name} - {target}\n\n" + classification_report(y_test, pred, zero_division=0))
            cm = confusion_matrix(y_test, pred, labels=labels)
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
            ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"{name} - {target}")
            fig.tight_layout(); fig.savefig(f"results/cm_{tag}.png", dpi=120); plt.close(fig)
            print(f"{target:9s} {name:20s} acc={row['accuracy']:.3f} f1={row['f1_macro']:.3f} "
                  f"cv_f1={row['cv_f1_mean']:.3f}+-{row['cv_f1_std']:.3f}")
            if row["f1_macro"] > best_score:
                best_score, best[target] = row["f1_macro"], (name, pipe)

    res = pd.DataFrame(rows).round(4)
    res.to_csv("results/model_comparison.csv", index=False)

    long = res.melt(id_vars=["target", "model"], value_vars=["accuracy", "precision_macro", "recall_macro", "f1_macro"],
                    var_name="metric", value_name="score")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, target in zip(axes, ["category", "priority"]):
        sns.barplot(data=long[long.target == target], x="model", y="score", hue="metric", ax=ax)
        ax.set_title(f"Model comparison - {target}"); ax.set_ylim(0, 1.05); ax.set_xlabel("")
    fig.tight_layout(); fig.savefig("results/model_comparison.png", dpi=120); plt.close(fig)

    for target, (name, pipe) in best.items():
        joblib.dump(pipe, f"models/{target}_model.joblib")
        chosen[target] = name
    json.dump(chosen, open("models/best_models.json", "w"))
    print("\nBest models saved:", chosen)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/incidents.csv")
    main(ap.parse_args().data)
