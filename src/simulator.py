import numpy as np
import pandas as pd
from pathlib import Path


SURFACES     = ["Clay", "Hard", "Grass"]
SURFACE_MIX  = [0.38, 0.50, 0.12]   # gerçek ATP turnuva dağılımı

TOP_PLAYERS = [
    "Novak Djokovic", "Rafael Nadal", "Roger Federer", "Carlos Alcaraz",
    "Daniil Medvedev", "Casper Ruud", "Stefanos Tsitsipas", "Alexander Zverev",
    "Andrey Rublev", "Jannik Sinner", "Holger Rune", "Felix Auger-Aliassime",
    "Taylor Fritz", "Frances Tiafoe", "Hubert Hurkacz",
]

# Sıralamayı taklit et: üst oyuncular daha düşük rank numarasına sahip
PLAYER_BASE_RANKS = {p: i + 1 for i, p in enumerate(TOP_PLAYERS)}

# Geri kalan oyuncular
N_OTHER = 200
OTHER_PLAYERS = [f"Player_{i:03d}" for i in range(N_OTHER)]
for i, p in enumerate(OTHER_PLAYERS):
    PLAYER_BASE_RANKS[p] = 16 + i

ALL_PLAYERS = TOP_PLAYERS + OTHER_PLAYERS


def simulate_atp_matches(n_matches: int = 80_000, seed: int = 42) -> pd.DataFrame:
    """
    Gerçekçi ATP maç kayıtları oluştur.
    Sıralama farkı, zemin, H2H ve yorgunluk etkilerini simüle eder.
    """
    rng = np.random.default_rng(seed)
    records = []

    # Oyuncu istatistikleri
    player_stats: dict[str, dict] = {}
    for p in ALL_PLAYERS:
        base_rank = PLAYER_BASE_RANKS[p]
        player_stats[p] = {
            "rank": base_rank + rng.integers(-2, 3),  # küçük varyasyon
            "clay_skill":  rng.beta(2, 2),
            "hard_skill":  rng.beta(2, 2),
            "grass_skill": rng.beta(2, 2),
            "history":     [],
        }

    n_tournaments = n_matches // 48
    match_date = pd.Timestamp("2015-01-01")

    for t_idx in range(n_tournaments):
        surface = rng.choice(SURFACES, p=SURFACE_MIX)
        t_size  = rng.integers(32, 65)
        players = rng.choice(ALL_PLAYERS, size=min(t_size, len(ALL_PLAYERS)), replace=False)
        match_date += pd.Timedelta(days=rng.integers(5, 12))

        # Roundrobin tarzı eşleşme simülasyonu
        n_rounds = max(1, min(7, len(players) // 4))
        for _ in range(n_rounds):
            shuffled = rng.permutation(players)
            for k in range(0, len(shuffled) - 1, 2):
                p1, p2 = shuffled[k], shuffled[k + 1]
                s1, s2 = player_stats[p1], player_stats[p2]

                # Kazanma olasılığı: rank, zemin becerisi, son form
                skill_key = surface.lower() + "_skill"
                surf_skill_diff = s1[skill_key] - s2[skill_key]

                rank_logit = (s2["rank"] - s1["rank"]) / 50   # pozitif → p1 avantajlı
                surf_logit = surf_skill_diff * 2.0

                # Son 5 maç formu
                last5_p1 = sum(h["won"] for h in s1["history"][-5:]) if s1["history"] else 2
                last5_p2 = sum(h["won"] for h in s2["history"][-5:]) if s2["history"] else 2
                form_logit = (last5_p1 - last5_p2) * 0.15

                # H2H
                h2h_p1 = [h for h in s1["history"] if h["opp"] == p2]
                h2h_wins_p1 = sum(h["won"] for h in h2h_p1)
                h2h_total = len(h2h_p1)
                h2h_logit = (h2h_wins_p1 / h2h_total - 0.5) * 0.8 if h2h_total else 0

                total_logit = rank_logit + surf_logit + form_logit + h2h_logit
                prob_p1_win = 1 / (1 + np.exp(-total_logit))
                p1_wins = rng.random() < prob_p1_win

                winner = p1 if p1_wins else p2
                loser  = p2 if p1_wins else p1

                records.append({
                    "tourney_date":  match_date.strftime("%Y%m%d"),
                    "surface":       surface,
                    "winner_name":   winner,
                    "loser_name":    loser,
                    "winner_rank":   player_stats[winner]["rank"],
                    "loser_rank":    player_stats[loser]["rank"],
                    "score":         f"{rng.integers(3,7)}-{rng.integers(0,5)} {rng.integers(3,7)}-{rng.integers(0,5)}",
                })

                # Geçmişleri güncelle
                for p, won in [(p1, p1_wins), (p2, not p1_wins)]:
                    opp = p2 if p == p1 else p1
                    player_stats[p]["history"].append({
                        "surface": surface, "won": won, "opp": opp
                    })
                    # Sıralamayı hafifçe güncelle
                    delta = -1 if won else 1
                    player_stats[p]["rank"] = max(1, player_stats[p]["rank"] + delta)

    df = pd.DataFrame(records)
    print(f"  ✓ {len(df):,} sentetik maç üretildi")
    return df


def load_or_simulate(data_dir: Path = Path("data"),
                     n_matches: int = 80_000) -> pd.DataFrame:
    """
    Önce data/ klasöründe gerçek CSV ara,
    yoksa sentetik üret.
    """
    csv_files = sorted(data_dir.glob("atp_matches_*.csv")) if data_dir.exists() else []
    if csv_files:
        print(f"Gerçek ATP verisi bulundu: {len(csv_files)} dosya")
        return pd.concat([pd.read_csv(f, low_memory=False) for f in csv_files], ignore_index=True)
    else:
        print("Gerçek veri bulunamadı → Sentetik veri üretiliyor...")
        return simulate_atp_matches(n_matches)
