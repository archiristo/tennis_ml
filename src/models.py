import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, accuracy_score,
    roc_curve, auc, ConfusionMatrixDisplay
)
from sklearn.inspection import permutation_importance

import warnings
warnings.filterwarnings("ignore")

COURT_GREEN  = "#2D5016"
CLAY_ORANGE  = "#C8622A"
GRASS_GREEN  = "#4A7C59"
HARD_BLUE    = "#1B4F8A"
ACCENT_GOLD  = "#D4AF37"
BG_DARK      = "#0F1923"
BG_MID       = "#1A2635"
BG_LIGHT     = "#243447"
TEXT_MAIN    = "#E8E8E8"
TEXT_DIM     = "#8A9BB0"

MODEL_COLORS = {
    "Logistic Regression": "#4FC3F7",
    "SVM":                 "#FFB74D",
    "Random Forest":       "#81C784",
}


def get_models() -> dict:
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=42))
        ]),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=1.0, probability=True, random_state=42))
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=200, max_depth=8,
                min_samples_leaf=10, random_state=42, n_jobs=-1
            ))
        ]),
    }


def train_and_evaluate(feat_df: pd.DataFrame, feature_cols: list[str],
                       output_dir: Path = Path("outputs")) -> dict:
    output_dir.mkdir(exist_ok=True)

    X = feat_df[feature_cols].values
    y = feat_df["target"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Eğitim seti: {len(X_train):,} | Test seti: {len(X_test):,}")
    print(f"Hedef dağılımı — Eğitim: {y_train.mean():.3f} | Test: {y_test.mean():.3f}\n")

    models   = get_models()
    results  = {}
    cv       = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, pipeline in models.items():
        print(f"▶ {name} eğitiliyor...")
        pipeline.fit(X_train, y_train)
        y_pred  = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv,
                                    scoring="f1", n_jobs=-1)
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc     = auc(fpr, tpr)

        results[name] = {
            "pipeline":  pipeline,
            "y_pred":    y_pred,
            "y_proba":   y_proba,
            "acc":       accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall":    recall_score(y_test, y_pred),
            "f1":        f1_score(y_test, y_pred),
            "roc_auc":   roc_auc,
            "fpr":       fpr,
            "tpr":       tpr,
            "cv_mean":   cv_scores.mean(),
            "cv_std":    cv_scores.std(),
            "cm":        confusion_matrix(y_test, y_pred),
            "report":    classification_report(y_test, y_pred,
                                               target_names=["P2 Kazanır", "P1 Kazanır"]),
        }
        print(f"  Acc={results[name]['acc']:.4f} | F1={results[name]['f1']:.4f} "
              f"| AUC={roc_auc:.4f} | CV-F1={cv_scores.mean():.4f}±{cv_scores.std():.4f}\n")

    # Feature importance (Random Forest)
    rf_clf   = results["Random Forest"]["pipeline"].named_steps["clf"]
    feat_imp = rf_clf.feature_importances_

    results["_meta"] = {
        "X_test":      X_test,
        "y_test":      y_test,
        "X_train":     X_train,
        "y_train":     y_train,
        "feature_cols": feature_cols,
        "feat_imp":    feat_imp,
        "output_dir":  output_dir,
    }

    return results


def _set_ax_style(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(BG_MID)
    ax.tick_params(colors=TEXT_DIM, labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor(BG_LIGHT)
    if title:  ax.set_title(title,  color=TEXT_MAIN, fontsize=11, fontweight="bold", pad=10)
    if xlabel: ax.set_xlabel(xlabel, color=TEXT_DIM,  fontsize=9)
    if ylabel: ax.set_ylabel(ylabel, color=TEXT_DIM,  fontsize=9)


def plot_full_dashboard(results: dict, output_path: Path):
    meta     = results["_meta"]
    y_test   = meta["y_test"]
    feat_imp = meta["feat_imp"]
    feat_names = [c.replace("_", " ").title() for c in meta["feature_cols"]]
    model_names = [k for k in results if not k.startswith("_")]

    fig = plt.figure(figsize=(22, 26), facecolor=BG_DARK)
    fig.suptitle(
        "🎾  Tenis Maçı Tahmin Modeli — Sonuç Raporu",
        color=ACCENT_GOLD, fontsize=20, fontweight="bold", y=0.98
    )

    gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.42, wspace=0.38,
                           top=0.94, bottom=0.04, left=0.07, right=0.97)

    # ── Satır 0: Metrik özet kartları ──────────────────────────────────
    metric_keys = ["acc", "precision", "recall", "f1", "roc_auc", "cv_mean"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC", "CV F1"]

    ax_cards = fig.add_subplot(gs[0, :])
    ax_cards.set_facecolor(BG_DARK)
    ax_cards.axis("off")
    ax_cards.set_title("Model Karşılaştırması — Temel Metrikler",
                        color=TEXT_MAIN, fontsize=13, fontweight="bold", loc="left")

    card_w, card_h = 0.095, 0.72
    x_start = 0.0
    for mi, mname in enumerate(model_names):
        color = MODEL_COLORS[mname]
        for ki, (mk, ml) in enumerate(zip(metric_keys, metric_labels)):
            val = results[mname][mk]
            cx = x_start + ki * (card_w + 0.008)
            cy = 0.05
            rect = FancyBboxPatch((cx, cy), card_w, card_h,
                                  boxstyle="round,pad=0.01",
                                  facecolor=BG_LIGHT, edgecolor=color,
                                  linewidth=1.5, transform=ax_cards.transAxes, clip_on=False)
            ax_cards.add_patch(rect)
            ax_cards.text(cx + card_w/2, cy + card_h - 0.08, ml,
                          ha="center", va="top", color=TEXT_DIM, fontsize=7.5,
                          transform=ax_cards.transAxes)
            ax_cards.text(cx + card_w/2, cy + card_h/2, f"{val:.4f}",
                          ha="center", va="center", color=color,
                          fontsize=14, fontweight="bold",
                          transform=ax_cards.transAxes)
        ax_cards.text(x_start + len(metric_keys)*(card_w+0.008)/2, 0.88,
                      mname, ha="center", va="center",
                      color=color, fontsize=9.5, fontweight="bold",
                      transform=ax_cards.transAxes)
        x_start += len(metric_keys) * (card_w + 0.008) + 0.02

    for i, mname in enumerate(model_names):
        ax = fig.add_subplot(gs[1, i])
        ax.set_facecolor(BG_MID)
        cm = results[mname]["cm"]
        cmap = plt.cm.Blues if i == 0 else (plt.cm.Oranges if i == 1 else plt.cm.Greens)
        disp = ConfusionMatrixDisplay(cm, display_labels=["P2 Kazanır", "P1 Kazanır"])
        disp.plot(ax=ax, colorbar=False, cmap=cmap)
        ax.set_title(f"{mname}\nConfusion Matrix",
                     color=MODEL_COLORS[mname], fontsize=10, fontweight="bold")
        ax.tick_params(colors=TEXT_DIM, labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor(BG_LIGHT)
        for text in ax.texts:
            text.set_color(TEXT_MAIN)
        ax.set_xlabel("Tahmin", color=TEXT_DIM, fontsize=8)
        ax.set_ylabel("Gerçek",  color=TEXT_DIM, fontsize=8)

    # ── Satır 2 sol: ROC Curve ────────────────────────────────────────
    ax_roc = fig.add_subplot(gs[2, 0])
    _set_ax_style(ax_roc, "ROC Eğrileri", "False Positive Rate", "True Positive Rate")
    ax_roc.plot([0, 1], [0, 1], "--", color=TEXT_DIM, lw=1, label="Rastgele (AUC=0.50)")
    for mname in model_names:
        fpr, tpr = results[mname]["fpr"], results[mname]["tpr"]
        roc_auc  = results[mname]["roc_auc"]
        ax_roc.plot(fpr, tpr, color=MODEL_COLORS[mname], lw=2,
                    label=f"{mname} ({roc_auc:.3f})")
    ax_roc.legend(fontsize=7.5, facecolor=BG_LIGHT, edgecolor=BG_LIGHT, labelcolor=TEXT_MAIN)
    ax_roc.set_xlim([-0.02, 1.02]); ax_roc.set_ylim([-0.02, 1.05])

    ax_cv = fig.add_subplot(gs[2, 1])
    _set_ax_style(ax_cv, "5-Fold CV — F1 Skor", "Model", "F1 Skoru")
    means = [results[m]["cv_mean"] for m in model_names]
    stds  = [results[m]["cv_std"]  for m in model_names]
    bars  = ax_cv.bar(model_names, means, yerr=stds, capsize=5,
                      color=[MODEL_COLORS[m] for m in model_names],
                      error_kw={"ecolor": TEXT_DIM, "elinewidth": 1.5}, width=0.5)
    ax_cv.set_ylim(min(means) - 0.05, max(means) + 0.05)
    ax_cv.set_xticklabels([m.replace(" ", "\n") for m in model_names],
                          color=TEXT_DIM, fontsize=8)
    for bar, mean in zip(bars, means):
        ax_cv.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                   f"{mean:.4f}", ha="center", va="bottom",
                   color=TEXT_MAIN, fontsize=8.5, fontweight="bold")

    ax_fi = fig.add_subplot(gs[2, 2])
    _set_ax_style(ax_fi, "Random Forest — Özellik Önemleri", "Önem Skoru", "")
    sorted_idx = np.argsort(feat_imp)
    colors_fi  = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(sorted_idx)))
    ax_fi.barh([feat_names[i] for i in sorted_idx], feat_imp[sorted_idx],
               color=colors_fi)
    ax_fi.tick_params(axis="y", labelsize=8)

    ax_prf = fig.add_subplot(gs[3, :2])
    _set_ax_style(ax_prf, "Precision / Recall / F1 Karşılaştırması", "Model", "Skor")
    x      = np.arange(len(model_names))
    width  = 0.25
    metric_triples = [
        ("precision", "Precision", "#4FC3F7"),
        ("recall",    "Recall",    "#FFB74D"),
        ("f1",        "F1 Score",  "#81C784"),
    ]
    for offset, (mk, ml, mc) in enumerate(metric_triples):
        vals = [results[m][mk] for m in model_names]
        rects = ax_prf.bar(x + offset * width, vals, width, label=ml, color=mc, alpha=0.85)
        for r, v in zip(rects, vals):
            ax_prf.text(r.get_x() + r.get_width()/2, r.get_height() + 0.003,
                        f"{v:.3f}", ha="center", va="bottom", color=TEXT_MAIN, fontsize=7.5)
    ax_prf.set_xticks(x + width)
    ax_prf.set_xticklabels(model_names, color=TEXT_DIM, fontsize=9)
    ax_prf.set_ylim(0.5, 1.0)
    ax_prf.legend(fontsize=8, facecolor=BG_LIGHT, edgecolor=BG_LIGHT, labelcolor=TEXT_MAIN)

    ax_dist = fig.add_subplot(gs[3, 2])
    _set_ax_style(ax_dist, "Test Seti — Sınıf Dağılımı", "Sınıf", "Sayı")
    labels  = ["P2 Kazanır (0)", "P1 Kazanır (1)"]
    counts  = [(y_test == 0).sum(), (y_test == 1).sum()]
    colors_ = [CLAY_ORANGE, GRASS_GREEN]
    wedges, texts, autotexts = ax_dist.pie(
        counts, labels=labels, colors=colors_,
        autopct="%1.1f%%", startangle=90,
        textprops={"color": TEXT_MAIN, "fontsize": 8.5},
        wedgeprops={"edgecolor": BG_DARK, "linewidth": 2}
    )
    for at in autotexts:
        at.set_color(BG_DARK); at.set_fontweight("bold")

    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=BG_DARK)
    print(f"\n✓ Dashboard kaydedildi → {output_path}")
    return fig


def print_classification_reports(results: dict):
    model_names = [k for k in results if not k.startswith("_")]
    print("\n" + "="*65)
    print("  SINIFLANDIRMA RAPORLARI")
    print("="*65)
    for mname in model_names:
        print(f"\n{'─'*65}")
        print(f"  {mname}")
        print(f"{'─'*65}")
        print(results[mname]["report"])
