import requests
import pandas as pd
import numpy as np
import io
import warnings
warnings.filterwarnings("ignore")


BASE_URL = "https://raw.githubusercontent.com/JeffSackmann/tennis_atp/master"

def download_atp_year(year: int) -> pd.DataFrame:
    """Jeff Sackmann'ın ATP CSV arşivinden bir yılın maç verisini indir."""
    url = f"{BASE_URL}/atp_matches_{year}.csv"
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text), low_memory=False)
        df["year"] = year
        print(f"  ✓ {year}: {len(df):,} maç yüklendi")
        return df
    except Exception as e:
        print(f"  ✗ {year}: {e}")
        return pd.DataFrame()


def load_atp_data(years: list[int]) -> pd.DataFrame:
    """Birden fazla yılın verisini birleştir."""
    print("ATP maç verileri indiriliyor...")
    frames = [download_atp_year(y) for y in years]
    df = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    print(f"\nToplam {len(df):,} maç yüklendi ({min(years)}–{max(years)})\n")
    return df

SURFACE_MAP = {"Clay": "clay", "Grass": "grass", "Hard": "hard", "Carpet": "hard"}

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Tarih
    df["tourney_date"] = pd.to_datetime(df["tourney_date"], format="%Y%m%d", errors="coerce")

    # Zemin normalize
    df["surface_clean"] = df["surface"].map(SURFACE_MAP).fillna("hard")

    # Sıralamalar — eksik değerleri yüksek bir sayıyla doldur (zayıf oyuncu)
    df["winner_rank"] = pd.to_numeric(df["winner_rank"], errors="coerce").fillna(500)
    df["loser_rank"]  = pd.to_numeric(df["loser_rank"],  errors="coerce").fillna(500)

    # Sadece tamamlanmış maçlar
    df = df[df["score"].notna() & ~df["score"].str.contains("W/O|RET|DEF", na=True)]

    df = df.sort_values("tourney_date").reset_index(drop=True)
    return df


def build_player_history(df: pd.DataFrame) -> pd.DataFrame:
    """
    Her maç için maç öncesi özellikleri hesapla:
      - rank farkı
      - kort zeminine göre geçmiş kazanma yüzdesi
      - son 5 maçtaki galibiyet sayısı
      - head-to-head skoru
    """
    print("Özellikler hesaplanıyor (bu biraz sürebilir)...")

    # Hem kazanan hem kaybeden için tek formatlı kayıt oluştur
    winners = df[["tourney_date", "surface_clean", "winner_name", "loser_name",
                  "winner_rank", "loser_rank"]].copy()
    winners.rename(columns={
        "winner_name": "p1", "loser_name": "p2",
        "winner_rank": "p1_rank", "loser_rank": "p2_rank"
    }, inplace=True)
    winners["p1_won"] = 1

    losers = df[["tourney_date", "surface_clean", "loser_name", "winner_name",
                 "loser_rank", "winner_rank"]].copy()
    losers.rename(columns={
        "loser_name": "p1", "winner_name": "p2",
        "loser_rank": "p1_rank", "winner_rank": "p2_rank"
    }, inplace=True)
    losers["p1_won"] = 0

    matches = pd.concat([winners, losers], ignore_index=True)
    matches = matches.sort_values("tourney_date").reset_index(drop=True)

    features = []

    # Her oyuncu için önceki maç geçmişini tut
    player_history: dict[str, list[dict]] = {}

    # Orijinal df'deki her maç sırasıyla işle
    for idx, row in df.iterrows():
        w, l = row["winner_name"], row["loser_name"]
        surface = row["surface_clean"]
        date    = row["tourney_date"]

        def calc_features(player, opponent, rank, opp_rank):
            hist = player_history.get(player, [])

            # Kort yüzdesi (ilgili zeminde)
            surf_matches = [h for h in hist if h["surface"] == surface]
            surf_win_pct = (
                sum(h["won"] for h in surf_matches) / len(surf_matches)
                if surf_matches else 0.5
            )

            # Son 5 maç galibiyet sayısı
            last5 = hist[-5:]
            last5_wins = sum(h["won"] for h in last5)

            # Head-to-head
            h2h = [h for h in hist if h["opponent"] == opponent]
            h2h_wins = sum(h["won"] for h in h2h)
            h2h_total = len(h2h)
            h2h_win_pct = h2h_wins / h2h_total if h2h_total else 0.5

            return {
                "rank": rank,
                "opp_rank": opp_rank,
                "surf_win_pct": surf_win_pct,
                "last5_wins": last5_wins,
                "h2h_win_pct": h2h_win_pct,
                "h2h_total": h2h_total,
            }

        w_feat = calc_features(w, l, row["winner_rank"], row["loser_rank"])
        l_feat = calc_features(l, w, row["loser_rank"], row["winner_rank"])

        feat_row = {
            "match_date": date,
            "surface": surface,
            "p1_name": w,
            "p2_name": l,
            # Özellik farkları (p1 = kazanan perspektifi)
            "rank_diff":        l_feat["rank"] - w_feat["rank"],        # pozitif → p1 daha iyi
            "surf_win_pct_diff": w_feat["surf_win_pct"] - l_feat["surf_win_pct"],
            "last5_diff":       w_feat["last5_wins"] - l_feat["last5_wins"],
            "h2h_win_pct_diff": w_feat["h2h_win_pct"] - l_feat["h2h_win_pct"],
            "h2h_total":        w_feat["h2h_total"] + l_feat["h2h_total"],
            # Mutlak değerler
            "p1_rank":          w_feat["rank"],
            "p2_rank":          l_feat["rank"],
            "p1_surf_pct":      w_feat["surf_win_pct"],
            "p2_surf_pct":      l_feat["surf_win_pct"],
            "p1_last5":         w_feat["last5_wins"],
            "p2_last5":         l_feat["last5_wins"],
            "target": 1,  # Bu satırda p1 = kazanan
        }
        features.append(feat_row)

        # Geçmişleri güncelle
        for player, opponent, won in [(w, l, True), (l, w, False)]:
            if player not in player_history:
                player_history[player] = []
            player_history[player].append({
                "date": date, "surface": surface,
                "opponent": opponent, "won": won
            })

        if idx % 5000 == 0 and idx > 0:
            print(f"  {idx:,} / {len(df):,} maç işlendi...")

    feat_df = pd.DataFrame(features)

    # Dengelemek için: p1/p2 rollerini rastgele çevir (bias önleme)
    rng = np.random.default_rng(42)
    flip_mask = rng.random(len(feat_df)) < 0.5
    flipped = feat_df.copy()
    flipped.loc[flip_mask, "rank_diff"]         *= -1
    flipped.loc[flip_mask, "surf_win_pct_diff"] *= -1
    flipped.loc[flip_mask, "last5_diff"]        *= -1
    flipped.loc[flip_mask, "h2h_win_pct_diff"]  *= -1
    flipped.loc[flip_mask, "target"]             = 0

    print(f"  ✓ Özellik matrisi hazır: {len(flipped):,} satır\n")
    return flipped


def get_feature_columns() -> list[str]:
    return [
        "rank_diff",
        "surf_win_pct_diff",
        "last5_diff",
        "h2h_win_pct_diff",
        "h2h_total",
        "p1_rank",
        "p2_rank",
        "p1_surf_pct",
        "p2_surf_pct",
        "p1_last5",
        "p2_last5",
    ]
