"""Exploratory Data Analysis plots (Matplotlib + Seaborn) -> results/eda_*.png"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer

sns.set_theme(style="whitegrid")


def run_eda(df: pd.DataFrame, out="results"):
    """df needs columns: category, priority, text (cleaned) and raw (original text)."""
    os.makedirs(out, exist_ok=True)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    sns.countplot(data=df, x="category", order=sorted(df.category.unique()), ax=ax[0], palette="Blues_d", hue="category", legend=False)
    ax[0].set_title("Incidents per category")
    sns.countplot(data=df, x="priority", order=sorted(df.priority.unique()), ax=ax[1], palette="Reds_d", hue="priority", legend=False)
    ax[1].set_title("Incidents per priority")
    fig.tight_layout(); fig.savefig(f"{out}/eda_class_distribution.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    sns.heatmap(pd.crosstab(df.category, df.priority), annot=True, fmt="d", cmap="YlOrRd", ax=ax)
    ax.set_title("Category vs Priority")
    fig.tight_layout(); fig.savefig(f"{out}/eda_category_vs_priority.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(df["raw"].str.split().str.len(), bins=20, ax=ax, color="steelblue")
    ax.set_title("Ticket length (words)"); ax.set_xlabel("words")
    fig.tight_layout(); fig.savefig(f"{out}/eda_text_length.png", dpi=120); plt.close(fig)

    cats = sorted(df.category.unique())
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, cat in zip(axes.ravel(), cats):
        cv = CountVectorizer(max_features=8)
        counts = cv.fit_transform(df.loc[df.category == cat, "text"]).sum(axis=0).A1
        top = pd.Series(counts, index=cv.get_feature_names_out()).sort_values()
        top.plot.barh(ax=ax, color="teal"); ax.set_title(f"Top words - {cat}")
    fig.tight_layout(); fig.savefig(f"{out}/eda_top_words.png", dpi=120); plt.close(fig)
