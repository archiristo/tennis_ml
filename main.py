import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.scraper   import clean_data, build_player_history, get_feature_columns
from src.simulator import load_or_simulate
from src.models    import train_and_evaluate, plot_full_dashboard, print_classification_reports

import pandas as pd
import warnings
warnings.filterwarnings("ignore")

YEARS        = list(range(2015, 2024))   
OUTPUT_DIR   = Path("outputs")
CACHE_FILE   = OUTPUT_DIR / "features_cache.csv"
DASHBOARD    = OUTPUT_DIR / "dashboard.png"


def main():
    print("Tenis Maçı Tahmin Modeli")

    OUTPUT_DIR.mkdir(exist_ok=True)

    if CACHE_FILE.exists():
        print(f"[Cache bulundu] Özellikler yükleniyor: {CACHE_FILE}")
        feat_df = pd.read_csv(CACHE_FILE)
    else:
        raw_df  = load_or_simulate(Path("data"), n_matches=80_000)
        clean   = clean_data(raw_df)
        feat_df = build_player_history(clean)
        feat_df.to_csv(CACHE_FILE, index=False)
        print(f"[Cache kaydedildi] {CACHE_FILE}")

    if CACHE_FILE.suffix == ".csv" and "match_date" in feat_df.columns:
        feat_df["match_date"] = pd.to_datetime(feat_df["match_date"], errors="coerce")

    print(f"\nVeri seti boyutu: {len(feat_df):,} maç\n")
    print(feat_df[get_feature_columns() + ["target"]].describe().round(4))
    print()

    results = train_and_evaluate(feat_df, get_feature_columns(), OUTPUT_DIR)

    print_classification_reports(results)

    plot_full_dashboard(results, DASHBOARD)

    model_names = [k for k in results if not k.startswith("_")]
    print("\n" + "="*65)
    print("  ÖZET TABLO")
    print("="*65)
    print(f"{'Model':<25} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'AUC':>7} {'CV-F1':>10}")
    print("─"*65)
    for m in model_names:
        r = results[m]
        print(f"{m:<25} {r['acc']:>7.4f} {r['precision']:>7.4f} "
              f"{r['recall']:>7.4f} {r['f1']:>7.4f} {r['roc_auc']:>7.4f} "
              f"{r['cv_mean']:>7.4f}±{r['cv_std']:.4f}")
    print("="*65)
    print(f"\nDashboard: {DASHBOARD}\n")


if __name__ == "__main__":
    main()
