import hashlib
import json
import os
import pickle
import threading
import time
import webbrowser
import subprocess
import zipfile
import shutil
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor

# ==============================================================================
# 1. CONSTANTES & RÉFÉRENTIEL ÉQUIPES
# ==============================================================================

CACHE_VERSION = "v4-mobile-player-props"
NBA_TEAM_IDS = set(range(1610612737, 1610612767))

TEAM_FR_LABELS = {
    1610612737: "Atlanta Hawks",
    1610612738: "Boston Celtics",
    1610612739: "Cleveland Cavaliers",
    1610612740: "New Orleans Pelicans",
    1610612741: "Chicago Bulls",
    1610612742: "Dallas Mavericks",
    1610612743: "Denver Nuggets",
    1610612744: "Golden State Warriors",
    1610612745: "Houston Rockets",
    1610612746: "LA Clippers",
    1610612747: "Los Angeles Lakers",
    1610612748: "Miami Heat",
    1610612749: "Milwaukee Bucks",
    1610612750: "Minnesota Timberwolves",
    1610612751: "Brooklyn Nets",
    1610612752: "New York Knicks",
    1610612753: "Orlando Magic",
    1610612754: "Indiana Pacers",
    1610612755: "Philadelphia 76ers",
    1610612756: "Phoenix Suns",
    1610612757: "Portland Trail Blazers",
    1610612758: "Sacramento Kings",
    1610612759: "San Antonio Spurs",
    1610612760: "Oklahoma City Thunder",
    1610612761: "Toronto Raptors",
    1610612762: "Utah Jazz",
    1610612763: "Memphis Grizzlies",
    1610612764: "Washington Wizards",
    1610612765: "Detroit Pistons",
    1610612766: "Charlotte Hornets",
}

TEAM_COLS = [
    "gameId",
    "gameDateTimeEst",
    "teamId",
    "opponentTeamId",
    "gameType",
    "home",
    "teamScore",
    "opponentScore",
    "assists",
    "reboundsTotal",
    "threePointersMade",
    "fieldGoalsAttempted",
    "freeThrowsAttempted",
    "turnovers",
    "reboundsOffensive",
    "q1Points",
    "q2Points",
    "q3Points",
    "q4Points",
]

PLAYER_COLS = [
    "firstName",
    "lastName",
    "personId",
    "gameId",
    "gameDateTimeEst",
    "playerteamId",
    "opponentteamId",
    "gameType",
    "numMinutes",
    "points",
    "assists",
    "reboundsTotal",
    "threePointersMade",
]

BACKTEST_COLUMNS = [
    "gameId",
    "date",
    "season",
    "gameType",
    "homeId",
    "awayId",
    "homeTeam",
    "awayTeam",
    "h_rest",
    "a_rest",
    "is_b2b",
    "prob_home",
    "confidence",
    "pred_win_h",
    "actual_win_h",
    "correct",
    "pred_margin",
    "actual_margin",
    "err_margin",
    "pred_total",
    "actual_total",
    "err_total",
    "pred_h_score",
    "actual_h_score",
    "pred_a_score",
    "actual_a_score",
    "err_ht1",
    "err_ht2",
    "err_q_mean",
]



# ==============================================================================
# ACTUALISATION AUTOMATIQUE KAGGLE + NETTOYAGE DES DONNEES
# ==============================================================================

KAGGLE_DATASET = "eoinamoore/historical-nba-data-and-player-box-scores"
DATA_DIR = Path(os.getenv("NBA_DATA_DIR", str(Path(__file__).resolve().parent / "data")))
TEAM_FILE = DATA_DIR / "TeamStatistics.csv"
PLAYER_FILE = DATA_DIR / "PlayerStatistics_2022-2023_et_plus.csv"
REFRESH_MARKER = DATA_DIR / ".kaggle_last_successful_refresh.json"
KAGGLE_SETTINGS_URL = "https://www.kaggle.com/settings"
PLAYER_CUTOFF = pd.Timestamp("2022-07-01")
TEAM_CUTOFF = pd.Timestamp("2021-10-01")
CHUNK_SIZE = 100_000
_REFRESH_LOCK = threading.Lock()
_LAST_REFRESH_DAY = None
_LAST_REFRESH_AT = None


def _write_filtered_csv(source: Path, destination: Path, wanted_columns: list[str],
                        cutoff: pd.Timestamp, date_candidates=("gameDateTimeEst", "gameDate")):
    """Nettoie un CSV volumineux par blocs, sans charger le fichier entier en mémoire."""
    header = pd.read_csv(source, nrows=0).columns.tolist()
    date_col = next((c for c in date_candidates if c in header), None)
    if date_col is None:
        raise ValueError(f"Aucune colonne de date trouvée dans {source.name}: {date_candidates}")

    # Compatibilité avec les deux variantes de nom de date du dataset.
    required = [c for c in wanted_columns if c in header]
    missing = [c for c in wanted_columns if c not in header and c != "gameDateTimeEst"]
    if missing:
        raise ValueError(f"Colonnes manquantes dans {source.name}: {', '.join(missing)}")
    usecols = list(dict.fromkeys(required + [date_col]))
    if date_col == "gameDate" and "gameDateTimeEst" in wanted_columns:
        # On normalise ensuite gameDate vers le nom attendu par le moteur.
        pass

    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_destination = destination.with_suffix(destination.suffix + ".tmp")
    if temp_destination.exists():
        temp_destination.unlink()

    first = True
    kept = 0
    for chunk in pd.read_csv(source, usecols=usecols, chunksize=CHUNK_SIZE, low_memory=False):
        dates = pd.to_datetime(chunk[date_col], errors="coerce")
        mask = dates.notna() & (dates >= cutoff)
        chunk = chunk.loc[mask].copy()
        if chunk.empty:
            continue
        if date_col != "gameDateTimeEst":
            chunk["gameDateTimeEst"] = dates.loc[mask].astype(str)
        # Reconstituer uniquement les colonnes attendues par le moteur.
        for col in wanted_columns:
            if col not in chunk.columns:
                chunk[col] = pd.NA
        chunk = chunk[wanted_columns]
        chunk.to_csv(temp_destination, mode="w" if first else "a",
                     header=first, index=False)
        first = False
        kept += len(chunk)

    if first:
        raise ValueError(f"Aucune ligne valide conservée dans {source.name}.")
    temp_destination.replace(destination)
    return kept


def refresh_kaggle_data(force=False):
    global _LAST_REFRESH_DAY, _LAST_REFRESH_AT
    """
    Télécharge le snapshot Kaggle dans un dossier temporaire, nettoie les deux CSV,
    puis remplace les fichiers actifs uniquement après validation.
    Kaggle doit être authentifié côté serveur (KAGGLE_USERNAME/KAGGLE_KEY ou kaggle.json).
    """
    # Cache glissant de 24 heures, conservé sur le disque persistant.
    now = datetime.now(ZoneInfo("Europe/Paris"))
    now_ts = now.timestamp()
    cache_ttl_seconds = 24 * 60 * 60

    def cache_is_valid():
        global _LAST_REFRESH_DAY, _LAST_REFRESH_AT
        if not (TEAM_FILE.exists() and PLAYER_FILE.exists()):
            return False
        if _LAST_REFRESH_AT is not None and 0 <= now_ts - _LAST_REFRESH_AT < cache_ttl_seconds:
            return True
        try:
            saved = json.loads(REFRESH_MARKER.read_text(encoding="utf-8"))
            saved_ts = float(saved.get("updated_at_unix", 0))
            age = now_ts - saved_ts
            if saved_ts > 0 and 0 <= age < cache_ttl_seconds:
                _LAST_REFRESH_AT = saved_ts
                _LAST_REFRESH_DAY = now.date()
                return True
        except (OSError, ValueError, json.JSONDecodeError, AttributeError):
            pass
        return False

    if not force and cache_is_valid():
        return {"updated": False, "reason": "cache_valid_24h", "valid_for_seconds":
                max(0, int(cache_ttl_seconds - (now_ts - (_LAST_REFRESH_AT or now_ts))))}

    with _REFRESH_LOCK:
        # Double vérification sous verrou : deux analyses simultanées ne lancent
        # jamais deux téléchargements pour la même fenêtre de 24 heures.
        if not force and cache_is_valid():
            return {"updated": False, "reason": "cache_valid_24h"}

        kaggle_user = os.getenv("KAGGLE_USERNAME")
        kaggle_key = os.getenv("KAGGLE_KEY")
        if kaggle_user and kaggle_key:
            kaggle_dir = Path.home() / ".kaggle"
            kaggle_dir.mkdir(parents=True, exist_ok=True)
            cred = kaggle_dir / "kaggle.json"
            cred.write_text(json.dumps({"username": kaggle_user, "key": kaggle_key}), encoding="utf-8")
            try:
                os.chmod(cred, 0o600)
            except OSError:
                pass

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        temp_dir = DATA_DIR / f".kaggle_download_{int(time.time())}"
        temp_dir.mkdir(parents=True, exist_ok=True)
        try:
            for filename in ("TeamStatistics.csv", "PlayerStatistics.csv"):
                cmd = ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET,
                       "-f", filename, "-p", str(temp_dir), "--unzip", "-o", "-q"]
                subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=1800)

            team_source = next((p for p in temp_dir.rglob("TeamStatistics.csv")), None)
            player_source = next((p for p in temp_dir.rglob("PlayerStatistics.csv")), None)
            if team_source is None or player_source is None:
                found = [p.name for p in temp_dir.rglob("*.csv")]
                raise FileNotFoundError(
                    "Le téléchargement Kaggle ne contient pas les CSV attendus "
                    f"TeamStatistics.csv et PlayerStatistics.csv. CSV trouvés: {found[:20]}"
                )

            staged_team = temp_dir / "TeamStatistics.cleaned.csv"
            staged_player = temp_dir / "PlayerStatistics.cleaned.csv"
            n_team = _write_filtered_csv(team_source, staged_team, TEAM_COLS, TEAM_CUTOFF)
            n_player = _write_filtered_csv(player_source, staged_player, PLAYER_COLS, PLAYER_CUTOFF)

            # Vérification structurelle avant remplacement des fichiers actifs.
            pd.read_csv(staged_team, nrows=2)
            pd.read_csv(staged_player, nrows=2)
            staged_team.replace(TEAM_FILE)
            staged_player.replace(PLAYER_FILE)

            # Les snapshots précédents et les ZIP temporaires sont supprimés.
            for old in DATA_DIR.glob(".kaggle_download_*"):
                if old.is_dir():
                    shutil.rmtree(old, ignore_errors=True)
            for cache in DATA_DIR.glob(".nba_predictor_cache_*.pkl"):
                try:
                    cache.unlink()
                except OSError:
                    pass

            _LAST_REFRESH_AT = datetime.now(ZoneInfo("Europe/Paris")).timestamp()
            _LAST_REFRESH_DAY = datetime.now(ZoneInfo("Europe/Paris")).date()
            REFRESH_MARKER.write_text(
                json.dumps({"updated_at": datetime.now(ZoneInfo("Europe/Paris")).isoformat(),
                            "updated_at_unix": _LAST_REFRESH_AT,
                            "team_rows": n_team, "player_rows": n_player}, ensure_ascii=False),
                encoding="utf-8"
            )
            return {"updated": True, "team_rows": n_team, "player_rows": n_player,
                    "updated_at": datetime.now(ZoneInfo("Europe/Paris")).isoformat()}
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or exc.stdout or str(exc))[-1200:]
            raise RuntimeError(
                "Téléchargement Kaggle impossible. Vérifie l'installation de kaggle "
                "et les identifiants API Kaggle côté serveur. Détail: " + detail
            ) from exc
        finally:
            if temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)


def find_csv_file(candidates):
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def compute_dataset_signature(team_path: str, player_path: str) -> str:
    h = hashlib.sha256()
    h.update(CACHE_VERSION.encode("utf-8"))
    for path in (team_path, player_path):
        st = os.stat(path)
        h.update(f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8"))
    return h.hexdigest()[:16]


def load_and_clean_data(team_path: str, player_path: str):
    ts = pd.read_csv(team_path, usecols=TEAM_COLS, low_memory=False)
    ts["dt"] = pd.to_datetime(ts["gameDateTimeEst"], errors="coerce")
    ts = ts[
        ts["teamId"].isin(NBA_TEAM_IDS)
        & ts["opponentTeamId"].isin(NBA_TEAM_IDS)
        & (~ts["gameType"].isin(["All-Star Game", "Preseason"]))
        & (ts["dt"] >= "2021-10-01")
    ].copy()

    ts = (
        ts.sort_values(["dt", "gameId", "teamId"])
        .drop_duplicates(subset=["gameId", "teamId"], keep="last")
        .reset_index(drop=True)
    )

    num_cols_team = [
        "teamScore",
        "opponentScore",
        "assists",
        "reboundsTotal",
        "threePointersMade",
        "fieldGoalsAttempted",
        "freeThrowsAttempted",
        "turnovers",
        "reboundsOffensive",
        "q1Points",
        "q2Points",
        "q3Points",
        "q4Points",
        "home",
    ]
    for col in num_cols_team:
        ts[col] = pd.to_numeric(ts[col], errors="coerce")

    # Estimation des possessions : FGA + 0.44 * FTA - ORB + TOV
    ts["poss"] = (
        ts["fieldGoalsAttempted"].fillna(88.0)
        + 0.44 * ts["freeThrowsAttempted"].fillna(22.0)
        - ts["reboundsOffensive"].fillna(10.0)
        + ts["turnovers"].fillna(14.0)
    ).clip(75.0, 125.0)

    ts["off_rtg"] = 100.0 * ts["teamScore"] / ts["poss"]
    ts["def_rtg"] = 100.0 * ts["opponentScore"] / ts["poss"]

    ps = pd.read_csv(player_path, usecols=PLAYER_COLS, low_memory=False)
    ps["dt"] = pd.to_datetime(ps["gameDateTimeEst"], errors="coerce")
    ps = ps[
        ps["playerteamId"].isin(NBA_TEAM_IDS)
        & ps["opponentteamId"].isin(NBA_TEAM_IDS)
        & (~ps["gameType"].isin(["All-Star Game", "Preseason"]))
    ].copy()

    ps = (
        ps.sort_values(["dt", "gameId", "personId"])
        .drop_duplicates(subset=["gameId", "personId"], keep="last")
        .reset_index(drop=True)
    )

    for col in ["numMinutes", "points", "assists", "reboundsTotal", "threePointersMade"]:
        ps[col] = pd.to_numeric(ps[col], errors="coerce").fillna(0.0)

    ps["playerName"] = (
        ps["firstName"].fillna("").str.strip() + " " + ps["lastName"].fillna("").str.strip()
    ).str.strip()

    return ts, ps


# ==============================================================================
# 2. MOTEUR ROLLING WINDOW SANS LOOKAHEAD & APPRENTISSAGE RÉGULARISÉ
# ==============================================================================

class NBAPredictionEngine:
    def __init__(self, ts: pd.DataFrame, ps: pd.DataFrame, max_workers: int | None = None):
        self.ts = ts
        self.ps = ps
        self.max_workers = max_workers or min(8, (os.cpu_count() or 4))
        self.backtest_df: pd.DataFrame = pd.DataFrame(columns=BACKTEST_COLUMNS)
        self.final_team_state: dict = {}
        self.final_player_state: dict = {}
        self.final_league_avg: dict = {}
        self.models: dict = {}
        self.build_seconds: float = 0.0

    def _init_team_state(self):
        state = {}
        for tid in NBA_TEAM_IDS:
            state[tid] = {
                "elo": 1500.0,
                "games": 0,
                "last_dt": None,
                "off_short": 114.0,
                "off_long": 114.0,
                "def_short": 114.0,
                "def_long": 114.0,
                "pace_short": 99.0,
                "pace_long": 99.0,
                "margin_var": 144.0,
                "q_for": np.array([28.5, 28.5, 28.5, 28.5], dtype=float),
                "q_ag": np.array([28.5, 28.5, 28.5, 28.5], dtype=float),
                "reb_allowed": 43.5,
                "ast_allowed": 26.0,
                "fg3_allowed": 13.0,
            }
        return state

    def _build_matchup_features(self, h_st, a_st, h_rest, a_rest, league_avg):
        h_b2b = 1.0 if h_rest <= 1.5 else 0.0
        a_b2b = 1.0 if a_rest <= 1.5 else 0.0
        rest_diff = float(np.clip(h_rest - a_rest, -4.0, 4.0))

        exp_pace = 0.5 * (
            0.5 * (h_st["pace_short"] + h_st["pace_long"])
            + 0.5 * (a_st["pace_short"] + a_st["pace_long"])
        )

        h_off = 0.5 * (h_st["off_short"] + h_st["off_long"])
        h_def = 0.5 * (h_st["def_short"] + h_st["def_long"])
        a_off = 0.5 * (a_st["off_short"] + a_st["off_long"])
        a_def = 0.5 * (a_st["def_short"] + a_st["def_long"])

        exp_h_rtg = h_off + a_def - league_avg["rtg"]
        exp_a_rtg = a_off + h_def - league_avg["rtg"]

        exp_h_pts = exp_h_rtg * exp_pace / 100.0
        exp_a_pts = exp_a_rtg * exp_pace / 100.0

        return np.array(
            [
                1.0,
                (h_st["elo"] - a_st["elo"]) / 100.0,
                h_st["off_short"] - a_st["def_short"],
                a_st["off_short"] - h_st["def_short"],
                h_st["off_long"] - a_st["def_long"],
                a_st["off_long"] - h_st["def_long"],
                exp_h_pts - exp_a_pts,
                exp_h_pts + exp_a_pts,
                exp_pace,
                rest_diff,
                h_b2b,
                a_b2b,
                (h_st["games"] - a_st["games"]) / 82.0,
            ],
            dtype=float,
        )

    def _fit_models(self, X, y_margin, y_total, y_win, y_qh, y_qa, pool: ThreadPoolExecutor):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if X.shape[0] < 10 or len(np.unique(y_win)) < 2:
            return None

        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)

        def fit_clf():
            m = LogisticRegression(C=0.5, max_iter=500)
            m.fit(Xs, y_win)
            return m

        def fit_ridge(alpha, target):
            m = Ridge(alpha=alpha)
            m.fit(Xs, target)
            return m

        fut_clf = pool.submit(fit_clf)
        fut_margin = pool.submit(fit_ridge, 25.0, y_margin)
        fut_total = pool.submit(fit_ridge, 25.0, y_total)
        fut_qh = [pool.submit(fit_ridge, 30.0, y_qh[:, q]) for q in range(4)]
        fut_qa = [pool.submit(fit_ridge, 30.0, y_qa[:, q]) for q in range(4)]

        return {
            "scaler": scaler,
            "clf": fut_clf.result(),
            "reg_margin": fut_margin.result(),
            "reg_total": fut_total.result(),
            "reg_qh": [f.result() for f in fut_qh],
            "reg_qa": [f.result() for f in fut_qa],
        }

    def _predict_with_models(self, models, feat, h_st, a_st):
        Xs = models["scaler"].transform(feat.reshape(1, -1))
        prob_home = float(models["clf"].predict_proba(Xs)[0, 1])
        pred_margin = float(models["reg_margin"].predict(Xs)[0])
        pred_total = float(models["reg_total"].predict(Xs)[0])

        prob_from_margin = 1.0 / (1.0 + np.exp(-pred_margin / 6.8))
        prob_home = 0.55 * prob_home + 0.45 * prob_from_margin

        pred_h_score = 0.5 * (pred_total + pred_margin)
        pred_a_score = 0.5 * (pred_total - pred_margin)

        raw_qh = np.array([float(models["reg_qh"][q].predict(Xs)[0]) for q in range(4)], dtype=float)
        raw_qa = np.array([float(models["reg_qa"][q].predict(Xs)[0]) for q in range(4)], dtype=float)

        prior_qh = 0.5 * (h_st["q_for"] + a_st["q_ag"])
        prior_qa = 0.5 * (a_st["q_for"] + h_st["q_ag"])

        qh = np.clip(0.65 * raw_qh + 0.35 * prior_qh, 10.0, 50.0)
        qa = np.clip(0.65 * raw_qa + 0.35 * prior_qa, 10.0, 50.0)

        if qh.sum() > 0:
            qh = qh * (pred_h_score / qh.sum())
        if qa.sum() > 0:
            qa = qa * (pred_a_score / qa.sum())

        edge_strength = abs(2.0 * prob_home - 1.0)
        combined_std = float(np.sqrt(0.5 * (h_st["margin_var"] + a_st["margin_var"])))
        stability = float(np.clip(1.0 - (combined_std - 10.0) / 14.0, 0.25, 1.0))

        short_edge = (h_st["off_short"] - h_st["def_short"]) - (a_st["off_short"] - a_st["def_short"])
        long_edge = (h_st["off_long"] - h_st["def_long"]) - (a_st["off_long"] - a_st["def_long"])
        coherence = 1.0 if np.sign(short_edge) == np.sign(long_edge) else 0.78

        confidence = float(
            100.0
            * np.clip(
                (0.62 * (edge_strength ** 0.75) + 0.38 * stability) * coherence,
                0.05,
                0.98,
            )
        )

        return {
            "prob_home": prob_home,
            "pred_winner_home": int(prob_home >= 0.5),
            "confidence": confidence,
            "pred_margin": pred_margin,
            "pred_total": pred_total,
            "pred_h_score": pred_h_score,
            "pred_a_score": pred_a_score,
            "pred_qh": qh,
            "pred_qa": qa,
            "pred_h_ht1": float(qh[0] + qh[1]),
            "pred_a_ht1": float(qa[0] + qa[1]),
            "pred_h_ht2": float(qh[2] + qh[3]),
            "pred_a_ht2": float(qa[2] + qa[3]),
        }

    def run_rolling_backtest(self):
        t_start = time.perf_counter()
        home_df = self.ts[self.ts["home"] == 1].copy()
        away_df = self.ts[self.ts["home"] == 0].copy()

        games = (
            pd.merge(home_df, away_df, on="gameId", suffixes=("_h", "_a"))
            .sort_values(["dt_h", "gameId"])
            .reset_index(drop=True)
        )

        state = self._init_team_state()
        league_avg = {"rtg": 114.0, "pace": 99.0}

        X_hist, y_margin_hist, y_total_hist, y_win_hist = [], [], [], []
        y_qh_hist, y_qa_hist = [], []
        records = []
        current_models = None
        eval_cutoff = pd.Timestamp("2022-10-01")
        min_train_samples = 60
        last_fit_len = 0

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for row in games.itertuples(index=False):
                hid = int(row.teamId_h)
                aid = int(row.teamId_a)
                dt = row.dt_h

                if pd.isna(dt) or pd.isna(row.teamScore_h) or pd.isna(row.teamScore_a):
                    continue

                h_st = state[hid]
                a_st = state[aid]

                h_rest = (
                    4.0
                    if h_st["last_dt"] is None
                    else min(7.0, (dt - h_st["last_dt"]).total_seconds() / 86400.0)
                )
                a_rest = (
                    4.0
                    if a_st["last_dt"] is None
                    else min(7.0, (dt - a_st["last_dt"]).total_seconds() / 86400.0)
                )

                feat = self._build_matchup_features(h_st, a_st, h_rest, a_rest, league_avg)

                # Entraînement strictement sur le passé (t' < t)
                n_hist = len(X_hist)
                if n_hist >= min_train_samples and (current_models is None or (n_hist - last_fit_len) >= 250):
                    w_start = max(0, n_hist - 2200)
                    fitted = self._fit_models(
                        X_hist[w_start:],
                        np.asarray(y_margin_hist[w_start:], dtype=float),
                        np.asarray(y_total_hist[w_start:], dtype=float),
                        np.asarray(y_win_hist[w_start:], dtype=int),
                        np.asarray(y_qh_hist[w_start:], dtype=float),
                        np.asarray(y_qa_hist[w_start:], dtype=float),
                        pool,
                    )
                    if fitted is not None:
                        current_models = fitted
                        last_fit_len = n_hist

                h_score = float(row.teamScore_h)
                a_score = float(row.teamScore_a)
                margin = h_score - a_score
                win_h = 1.0 if margin > 0 else 0.0

                has_q = (
                    pd.notna(row.q1Points_h)
                    and pd.notna(row.q2Points_h)
                    and pd.notna(row.q3Points_h)
                    and pd.notna(row.q4Points_h)
                    and pd.notna(row.q1Points_a)
                    and pd.notna(row.q2Points_a)
                    and pd.notna(row.q3Points_a)
                    and pd.notna(row.q4Points_a)
                )

                if current_models is not None and dt >= eval_cutoff:
                    pred = self._predict_with_models(current_models, feat, h_st, a_st)
                    actual_total = h_score + a_score
                    actual_win_h = int(margin > 0)
                    season_str = (
                        f"{dt.year}-{str(dt.year + 1)[2:]}"
                        if dt.month >= 10
                        else f"{dt.year - 1}-{str(dt.year)[2:]}"
                    )

                    rec = {
                        "gameId": int(row.gameId),
                        "date": dt.strftime("%Y-%m-%d"),
                        "season": season_str,
                        "gameType": row.gameType_h if pd.notna(row.gameType_h) else "Regular Season",
                        "homeId": hid,
                        "awayId": aid,
                        "homeTeam": TEAM_FR_LABELS.get(hid, str(hid)),
                        "awayTeam": TEAM_FR_LABELS.get(aid, str(aid)),
                        "h_rest": round(h_rest, 1),
                        "a_rest": round(a_rest, 1),
                        "is_b2b": int(h_rest <= 1.5 or a_rest <= 1.5),
                        "prob_home": round(pred["prob_home"], 4),
                        "confidence": round(pred["confidence"], 1),
                        "pred_win_h": pred["pred_winner_home"],
                        "actual_win_h": actual_win_h,
                        "correct": int(pred["pred_winner_home"] == actual_win_h),
                        "pred_margin": round(pred["pred_margin"], 1),
                        "actual_margin": round(margin, 1),
                        "err_margin": round(abs(pred["pred_margin"] - margin), 2),
                        "pred_total": round(pred["pred_total"], 1),
                        "actual_total": round(actual_total, 1),
                        "err_total": round(abs(pred["pred_total"] - actual_total), 2),
                        "pred_h_score": round(pred["pred_h_score"], 1),
                        "actual_h_score": round(h_score, 1),
                        "pred_a_score": round(pred["pred_a_score"], 1),
                        "actual_a_score": round(a_score, 1),
                    }

                    if has_q:
                        act_qh = np.array(
                            [row.q1Points_h, row.q2Points_h, row.q3Points_h, row.q4Points_h],
                            dtype=float,
                        )
                        act_qa = np.array(
                            [row.q1Points_a, row.q2Points_a, row.q3Points_a, row.q4Points_a],
                            dtype=float,
                        )
                        rec["err_ht1"] = round(
                            abs(
                                (pred["pred_h_ht1"] + pred["pred_a_ht1"])
                                - (act_qh[0] + act_qh[1] + act_qa[0] + act_qa[1])
                            ),
                            2,
                        )
                        rec["err_ht2"] = round(
                            abs(
                                (pred["pred_h_ht2"] + pred["pred_a_ht2"])
                                - (act_qh[2] + act_qh[3] + act_qa[2] + act_qa[3])
                            ),
                            2,
                        )
                        rec["err_q_mean"] = round(
                            float(
                                np.mean(np.abs(pred["pred_qh"] - act_qh) + np.abs(pred["pred_qa"] - act_qa)) / 2.0
                            ),
                            2,
                        )
                    else:
                        rec["err_ht1"] = None
                        rec["err_ht2"] = None
                        rec["err_q_mean"] = None

                    records.append(rec)

                # --- MISE À JOUR POST-MATCH (t -> t+1) ---
                qh_obs = (
                    np.array([row.q1Points_h, row.q2Points_h, row.q3Points_h, row.q4Points_h], dtype=float)
                    if has_q
                    else np.full(4, h_score / 4.0, dtype=float)
                )
                qa_obs = (
                    np.array([row.q1Points_a, row.q2Points_a, row.q3Points_a, row.q4Points_a], dtype=float)
                    if has_q
                    else np.full(4, a_score / 4.0, dtype=float)
                )

                X_hist.append(feat)
                y_margin_hist.append(margin)
                y_total_hist.append(h_score + a_score)
                y_win_hist.append(int(win_h))
                y_qh_hist.append(qh_obs)
                y_qa_hist.append(qa_obs)

                elo_diff = (h_st["elo"] + 65.0) - a_st["elo"]
                exp_win = 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))
                mov_mult = np.log(abs(margin) + 1.0) * (
                    2.2 / ((elo_diff * 0.001 if win_h else -elo_diff * 0.001) + 2.2)
                )
                k_elo = 20.0 * float(mov_mult)
                h_st["elo"] += k_elo * (win_h - exp_win)
                a_st["elo"] -= k_elo * (win_h - exp_win)

                a_s, a_l = 0.25, 0.06
                h_off, h_def, h_pace = float(row.off_rtg_h), float(row.def_rtg_h), float(row.poss_h)
                a_off, a_def, a_pace = float(row.off_rtg_a), float(row.def_rtg_a), float(row.poss_a)

                h_st["off_short"] = (1 - a_s) * h_st["off_short"] + a_s * h_off
                h_st["off_long"] = (1 - a_l) * h_st["off_long"] + a_l * h_off
                h_st["def_short"] = (1 - a_s) * h_st["def_short"] + a_s * h_def
                h_st["def_long"] = (1 - a_l) * h_st["def_long"] + a_l * h_def
                h_st["pace_short"] = (1 - a_s) * h_st["pace_short"] + a_s * h_pace
                h_st["pace_long"] = (1 - a_l) * h_st["pace_long"] + a_l * h_pace

                a_st["off_short"] = (1 - a_s) * a_st["off_short"] + a_s * a_off
                a_st["off_long"] = (1 - a_l) * a_st["off_long"] + a_l * a_off
                a_st["def_short"] = (1 - a_s) * a_st["def_short"] + a_s * a_def
                a_st["def_long"] = (1 - a_l) * a_st["def_long"] + a_l * a_def
                a_st["pace_short"] = (1 - a_s) * a_st["pace_short"] + a_s * a_pace
                a_st["pace_long"] = (1 - a_l) * a_st["pace_long"] + a_l * a_pace

                h_st["margin_var"] = 0.88 * h_st["margin_var"] + 0.12 * (margin ** 2)
                a_st["margin_var"] = 0.88 * a_st["margin_var"] + 0.12 * (margin ** 2)

                if has_q:
                    h_st["q_for"] = 0.85 * h_st["q_for"] + 0.15 * qh_obs
                    h_st["q_ag"] = 0.85 * h_st["q_ag"] + 0.15 * qa_obs
                    a_st["q_for"] = 0.85 * a_st["q_for"] + 0.15 * qa_obs
                    a_st["q_ag"] = 0.85 * a_st["q_ag"] + 0.15 * qh_obs

                if pd.notna(row.reboundsTotal_a):
                    h_st["reb_allowed"] = 0.88 * h_st["reb_allowed"] + 0.12 * float(row.reboundsTotal_a)
                    a_st["reb_allowed"] = 0.88 * a_st["reb_allowed"] + 0.12 * float(row.reboundsTotal_h)
                if pd.notna(row.assists_a):
                    h_st["ast_allowed"] = 0.88 * h_st["ast_allowed"] + 0.12 * float(row.assists_a)
                    a_st["ast_allowed"] = 0.88 * a_st["ast_allowed"] + 0.12 * float(row.assists_h)
                if pd.notna(row.threePointersMade_a):
                    h_st["fg3_allowed"] = 0.88 * h_st["fg3_allowed"] + 0.12 * float(row.threePointersMade_a)
                    a_st["fg3_allowed"] = 0.88 * a_st["fg3_allowed"] + 0.12 * float(row.threePointersMade_h)

                league_avg["rtg"] = 0.995 * league_avg["rtg"] + 0.005 * 0.5 * (h_off + a_off)
                league_avg["pace"] = 0.995 * league_avg["pace"] + 0.005 * 0.5 * (h_pace + a_pace)

                h_st["games"] += 1
                a_st["games"] += 1
                h_st["last_dt"] = dt
                a_st["last_dt"] = dt

            w_start = max(0, len(X_hist) - 2200)
            self.models = self._fit_models(
                X_hist[w_start:],
                np.asarray(y_margin_hist[w_start:], dtype=float),
                np.asarray(y_total_hist[w_start:], dtype=float),
                np.asarray(y_win_hist[w_start:], dtype=int),
                np.asarray(y_qh_hist[w_start:], dtype=float),
                np.asarray(y_qa_hist[w_start:], dtype=float),
                pool,
            )

        self.final_team_state = state
        self.final_league_avg = league_avg
        self.backtest_df = (
            pd.DataFrame(records, columns=BACKTEST_COLUMNS) if records else pd.DataFrame(columns=BACKTEST_COLUMNS)
        )
        self._compute_player_states()
        self.build_seconds = round(time.perf_counter() - t_start, 2)

    def _compute_player_states(self):
        max_dt = self.ps["dt"].max()
        cutoff_dt = max_dt - pd.Timedelta(days=120)
        recent_ps = self.ps[self.ps["dt"] >= cutoff_dt].sort_values(["dt", "gameId"])

        p_state = {}
        for row in recent_ps.itertuples(index=False):
            pid = int(row.personId)
            tid = int(row.playerteamId)
            mins = float(row.numMinutes)
            dt = row.dt

            if pid not in p_state:
                p_state[pid] = {
                    "personId": pid,
                    "name": row.playerName,
                    "teamId": tid,
                    "last_dt": dt,
                    "games_played": 0,
                    "min_ema": mins if mins > 0 else 12.0,
                    "ast_pm_s": (float(row.assists) / mins) if mins > 4 else 0.10,
                    "ast_pm_l": (float(row.assists) / mins) if mins > 4 else 0.10,
                    "reb_pm_s": (float(row.reboundsTotal) / mins) if mins > 4 else 0.18,
                    "reb_pm_l": (float(row.reboundsTotal) / mins) if mins > 4 else 0.18,
                    "fg3_pm_s": (float(row.threePointersMade) / mins) if mins > 4 else 0.05,
                    "fg3_pm_l": (float(row.threePointersMade) / mins) if mins > 4 else 0.05,
                    "pts_pm_s": (float(row.points) / mins) if mins > 4 else 0.40,
                    "pts_pm_l": (float(row.points) / mins) if mins > 4 else 0.40,
                }
            st = p_state[pid]
            st["teamId"] = tid
            st["last_dt"] = dt

            if mins > 2.0:
                st["games_played"] += 1
                st["min_ema"] = 0.72 * st["min_ema"] + 0.28 * mins
                ast_pm = float(row.assists) / mins
                reb_pm = float(row.reboundsTotal) / mins
                fg3_pm = float(row.threePointersMade) / mins
                pts_pm = float(row.points) / mins

                st["pts_pm_s"] = 0.75 * st["pts_pm_s"] + 0.25 * pts_pm
                st["pts_pm_l"] = 0.92 * st["pts_pm_l"] + 0.08 * pts_pm
                st["ast_pm_s"] = 0.75 * st["ast_pm_s"] + 0.25 * ast_pm
                st["ast_pm_l"] = 0.92 * st["ast_pm_l"] + 0.08 * ast_pm
                st["reb_pm_s"] = 0.75 * st["reb_pm_s"] + 0.25 * reb_pm
                st["reb_pm_l"] = 0.92 * st["reb_pm_l"] + 0.08 * reb_pm
                st["fg3_pm_s"] = 0.75 * st["fg3_pm_s"] + 0.25 * fg3_pm
                st["fg3_pm_l"] = 0.92 * st["fg3_pm_l"] + 0.08 * fg3_pm
            else:
                st["min_ema"] *= 0.88

        self.final_player_state = p_state
        self._train_player_prop_models()

    PLAYER_FEATURES = (
        [f"{stat}_mean_{window}" for stat in
         ["minutes", "points", "assists", "reboundsTotal", "threePointersMade"]
         for window in (3, 5, 10, 20)]
        + [f"{stat}_std_5" for stat in
           ["points", "assists", "reboundsTotal", "threePointersMade"]]
        + ["rest_days", "games_last_30"]
    )

    def _player_features_from_history(self, history: pd.DataFrame):
        """Features calculées exclusivement sur les matchs antérieurs au match prédit."""
        if history.empty:
            return None
        h = history.sort_values("dt")
        last_dt = h["dt"].iloc[-1]
        row = {}
        mapping = {
            "minutes": "numMinutes",
            "points": "points",
            "assists": "assists",
            "reboundsTotal": "reboundsTotal",
            "threePointersMade": "threePointersMade",
        }
        for feature, column in mapping.items():
            values = pd.to_numeric(h[column], errors="coerce").dropna()
            if values.empty:
                values = pd.Series([0.0])
            for window in (3, 5, 10, 20):
                row[f"{feature}_mean_{window}"] = float(values.tail(window).mean())
            if feature != "minutes":
                row[f"{feature}_std_5"] = float(values.tail(5).std(ddof=0) or 0.0)
        if len(h) >= 2:
            rest = (last_dt - h["dt"].iloc[-2]).total_seconds() / 86400.0
        else:
            rest = 4.0
        row["rest_days"] = float(np.clip(rest, 0, 14))
        row["games_last_30"] = int((h["dt"] >= last_dt - pd.Timedelta(days=30)).sum())
        return row

    def _train_player_prop_models(self):
        """
        Modèles globaux indépendants du modèle de vainqueur.
        Les variables sont décalées d'un match: aucune statistique du match cible
        n'entre dans ses propres variables explicatives.
        """
        self.player_prop_models = {}
        self.player_prop_mae = {}
        self.player_histories = {}
        ps = self.ps.sort_values(["personId", "dt", "gameId"]).copy()
        for pid, group in ps.groupby("personId", sort=False):
            self.player_histories[int(pid)] = group.copy()

        if ps.empty:
            return

        grouped = ps.groupby("personId", sort=False)
        source_map = {
            "minutes": "numMinutes",
            "points": "points",
            "assists": "assists",
            "reboundsTotal": "reboundsTotal",
            "threePointersMade": "threePointersMade",
        }
        feature_frame = pd.DataFrame(index=ps.index)
        for feature, column in source_map.items():
            values = pd.to_numeric(ps[column], errors="coerce").fillna(0.0)
            shifted = values.groupby(ps["personId"], sort=False).shift(1)
            for window in (3, 5, 10, 20):
                feature_frame[f"{feature}_mean_{window}"] = (
                    shifted.groupby(ps["personId"], sort=False)
                    .rolling(window, min_periods=1).mean()
                    .reset_index(level=0, drop=True)
                )
            if feature != "minutes":
                feature_frame[f"{feature}_std_5"] = (
                    shifted.groupby(ps["personId"], sort=False)
                    .rolling(5, min_periods=2).std()
                    .reset_index(level=0, drop=True)
                ).fillna(0.0)

        prev_dt = grouped["dt"].shift(1)
        feature_frame["rest_days"] = (
            (ps["dt"] - prev_dt).dt.total_seconds() / 86400.0
        ).fillna(4.0).clip(0, 14)
        feature_frame["games_last_30"] = 0.0
        # Compte glissant des apparitions précédentes sur 30 jours.
        for pid, idx in grouped.groups.items():
            dates = ps.loc[idx, "dt"]
            counts = []
            prior_dates = []
            for dt in dates:
                counts.append(sum((dt - old).days <= 30 for old in prior_dates))
                prior_dates.append(dt)
            feature_frame.loc[idx, "games_last_30"] = counts

        feature_frame = feature_frame.replace([np.inf, -np.inf], np.nan)
        valid = feature_frame.notna().all(axis=1)
        valid &= ps["dt"].notna()
        # Exiger un minimum de trois apparitions antérieures.
        prior_games = grouped.cumcount()
        valid &= prior_games >= 3

        targets = {
            "points": "points",
            "assists": "assists",
            "rebounds": "reboundsTotal",
            "three_pm": "threePointersMade",
        }
        sample = ps.loc[valid].copy().sort_values(["dt", "gameId", "personId"])
        X = feature_frame.loc[sample.index, self.PLAYER_FEATURES].astype(float)
        if len(X) < 500:
            return
        # Limite la taille d'entraînement pour rester raisonnable sur un hébergement mobile/web.
        if len(X) > 160_000:
            keep = np.linspace(0, len(X) - 1, 160_000).astype(int)
            X = X.iloc[keep]
            sample = sample.iloc[keep]

        split = max(1, int(len(X) * 0.85))
        for name, target_col in targets.items():
            y = pd.to_numeric(sample[target_col], errors="coerce").fillna(0.0).clip(lower=0)
            model = HistGradientBoostingRegressor(
                max_iter=110, learning_rate=0.055, max_leaf_nodes=15,
                l2_regularization=4.0, min_samples_leaf=35,
                random_state=42
            )
            if split < len(X) - 100:
                validation_model = HistGradientBoostingRegressor(
                    max_iter=90, learning_rate=0.055, max_leaf_nodes=15,
                    l2_regularization=4.0, min_samples_leaf=35,
                    random_state=42
                )
                validation_model.fit(X.iloc[:split], y.iloc[:split])
                val_pred = np.clip(validation_model.predict(X.iloc[split:]), 0, None)
                self.player_prop_mae[name] = round(float(np.mean(np.abs(val_pred - y.iloc[split:]))), 2)
            model.fit(X, y)
            self.player_prop_models[name] = model

    def predict_matchup(self, home_id: int, away_id: int, h_rest: float, a_rest: float):
        h_st = self.final_team_state[home_id]
        a_st = self.final_team_state[away_id]
        feat = self._build_matchup_features(h_st, a_st, h_rest, a_rest, self.final_league_avg)
        pred = self._predict_with_models(self.models, feat, h_st, a_st)

        pace_factor = float(feat[8]) / self.final_league_avg["pace"]
        h_players = self._predict_team_players(home_id, a_st, pace_factor, h_rest)
        a_players = self._predict_team_players(away_id, h_st, pace_factor, a_rest)

        qh = [round(float(x), 1) for x in pred["pred_qh"]]
        qa = [round(float(x), 1) for x in pred["pred_qa"]]

        return {
            "home_id": home_id,
            "away_id": away_id,
            "home_team": TEAM_FR_LABELS[home_id],
            "away_team": TEAM_FR_LABELS[away_id],
            "winner": TEAM_FR_LABELS[home_id] if pred["pred_winner_home"] == 1 else TEAM_FR_LABELS[away_id],
            "win_prob": round(
                (pred["prob_home"] if pred["pred_winner_home"] == 1 else 1.0 - pred["prob_home"]) * 100.0, 1
            ),
            "prob_home": round(pred["prob_home"] * 100.0, 1),
            "confidence": round(pred["confidence"], 1),
            "margin": round(pred["pred_margin"], 1),
            "total": round(pred["pred_total"], 1),
            "home_score": round(pred["pred_h_score"], 1),
            "away_score": round(pred["pred_a_score"], 1),
            "qh": qh,
            "qa": qa,
            "ht1": [round(qh[0] + qh[1], 1), round(qa[0] + qa[1], 1)],
            "ht2": [round(qh[2] + qh[3], 1), round(qa[2] + qa[3], 1)],
            "home_players": h_players,
            "away_players": a_players,
        }

    def _predict_team_players(self, team_id: int, opp_st: dict, pace_factor: float, rest_days: float):
        team_last_dt = self.final_team_state[team_id]["last_dt"]
        candidates = [
            p
            for p in self.final_player_state.values()
            if p["teamId"] == team_id
            and p["games_played"] >= 3
            and (team_last_dt - p["last_dt"]).days <= 25
            and p["min_ema"] >= 8.0
        ]
        candidates.sort(key=lambda x: x["min_ema"], reverse=True)
        top_rotation = candidates[:10]

        total_min = sum(p["min_ema"] for p in top_rotation)
        min_scale = (232.0 / total_min) if total_min > 245.0 else 1.0
        b2b_fatigue = 0.96 if rest_days <= 1.5 else 1.0

        ast_factor = float(np.clip(opp_st["ast_allowed"] / 26.0, 0.88, 1.12))
        reb_factor = float(np.clip(opp_st["reb_allowed"] / 43.5, 0.88, 1.12))
        fg3_factor = float(np.clip(opp_st["fg3_allowed"] / 13.0, 0.85, 1.15))

        results = []
        for p in top_rotation:
            proj_min = min(39.5, p["min_ema"] * min_scale)
            ast_rate = 0.55 * p["ast_pm_s"] + 0.45 * p["ast_pm_l"]
            reb_rate = 0.55 * p["reb_pm_s"] + 0.45 * p["reb_pm_l"]
            fg3_rate = 0.55 * p["fg3_pm_s"] + 0.45 * p["fg3_pm_l"]

            hist = self.player_histories.get(p["personId"], pd.DataFrame())
            feature_row = self._player_features_from_history(hist)
            model_values = {}
            if feature_row and self.player_prop_models:
                x = pd.DataFrame([feature_row], columns=self.PLAYER_FEATURES).fillna(0.0)
                for key, model in self.player_prop_models.items():
                    model_values[key] = max(0.0, float(model.predict(x)[0]))

            # Les modèles prédisent les volumes par match; on ajuste ensuite au temps
            # de jeu projeté, au rythme et au profil défensif adverse.
            base_minutes = max(8.0, float(feature_row["minutes_mean_10"])) if feature_row else proj_min
            minute_ratio = float(np.clip(proj_min / base_minutes, 0.55, 1.45))
            pred_points = model_values.get("points", proj_min * (0.55 * p.get("pts_pm_s", 0.0) + 0.45 * p.get("pts_pm_l", 0.0)))
            pred_ast = model_values.get("assists", proj_min * ast_rate)
            pred_reb = model_values.get("rebounds", proj_min * reb_rate)
            pred_3pm = model_values.get("three_pm", proj_min * fg3_rate)

            results.append(
                {
                    "player": p["name"],
                    "minutes": round(proj_min, 1),
                    "points": round(pred_points * minute_ratio * pace_factor * b2b_fatigue, 1),
                    "assists": round(pred_ast * minute_ratio * pace_factor * ast_factor * b2b_fatigue, 1),
                    "rebounds": round(pred_reb * minute_ratio * pace_factor * reb_factor * b2b_fatigue, 1),
                    "three_pm": round(pred_3pm * minute_ratio * pace_factor * fg3_factor * b2b_fatigue, 1),
                    "model_mae": self.player_prop_mae,
                }
            )
        return results

    def query_backtest(
        self,
        season: str = "Toutes",
        game_type: str = "Tous",
        team: str = "Toutes",
        min_conf: float = 0.0,
        b2b_mode: str = "Tous",
    ):
        empty_kpis = {
            "count": 0,
            "accuracy": 0.0,
            "brier": 0.0,
            "avg_conf": 0.0,
            "mae_margin": 0.0,
            "mae_total": 0.0,
            "mae_ht1": 0.0,
            "mae_ht2": 0.0,
            "mae_q": 0.0,
        }
        df = self.backtest_df
        if df is None or df.empty or "correct" not in df.columns:
            return {"kpis": empty_kpis, "rows": []}

        mask = pd.Series(True, index=df.index)
        if season and season != "Toutes":
            mask &= df["season"] == season
        if game_type and game_type != "Tous":
            mask &= df["gameType"] == game_type
        if team and team != "Toutes":
            mask &= (df["homeTeam"] == team) | (df["awayTeam"] == team)
        if min_conf > 0:
            mask &= df["confidence"] >= min_conf
        if b2b_mode == "Sans back-to-back":
            mask &= df["is_b2b"] == 0
        elif b2b_mode == "Avec back-to-back":
            mask &= df["is_b2b"] == 1

        sub = df[mask]
        n = len(sub)
        if n == 0:
            return {"kpis": empty_kpis, "rows": []}

        kpis = {
            "count": int(n),
            "accuracy": round(float(sub["correct"].mean() * 100.0), 2),
            "brier": round(float(np.mean((sub["prob_home"] - sub["actual_win_h"]) ** 2)), 4),
            "avg_conf": round(float(sub["confidence"].mean()), 1),
            "mae_margin": round(float(sub["err_margin"].mean()), 2),
            "mae_total": round(float(sub["err_total"].mean()), 2),
            "mae_ht1": round(float(sub["err_ht1"].dropna().mean()), 2) if sub["err_ht1"].notna().any() else 0.0,
            "mae_ht2": round(float(sub["err_ht2"].dropna().mean()), 2) if sub["err_ht2"].notna().any() else 0.0,
            "mae_q": round(float(sub["err_q_mean"].dropna().mean()), 2) if sub["err_q_mean"].notna().any() else 0.0,
        }

        recent_rows = sub.iloc[::-1].head(400).to_dict(orient="records")
        return {"kpis": kpis, "rows": recent_rows}


def get_or_build_engine() -> NBAPredictionEngine:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not TEAM_FILE.exists() or not PLAYER_FILE.exists():
        refresh_kaggle_data(force=True)

    team_path = str(TEAM_FILE)
    player_path = str(PLAYER_FILE)
    sig = compute_dataset_signature(team_path, player_path)
    cache_path = str(DATA_DIR / f".nba_predictor_cache_{sig}.pkl")

    if os.path.exists(cache_path):
        try:
            with open(cache_path, "rb") as f:
                cached = pickle.load(f)
            if isinstance(cached, NBAPredictionEngine) and "correct" in cached.backtest_df.columns:
                cached.build_seconds = 0.02
                return cached
        except Exception:
            try:
                os.remove(cache_path)
            except OSError:
                pass

    ts, ps = load_and_clean_data(team_path, player_path)
    engine = NBAPredictionEngine(ts, ps)
    engine.run_rolling_backtest()

    with open(cache_path, "wb") as f:
        pickle.dump(engine, f, protocol=pickle.HIGHEST_PROTOCOL)
    return engine


# ==============================================================================
# 3. INTERFACE WEB MODERNE (SANS TKINTER)
# ==============================================================================

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
<meta name="theme-color" content="#090d16" />
<meta name="apple-mobile-web-app-capable" content="yes" />
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent" />
<meta name="apple-mobile-web-app-title" content="NBA Predictor" />
<link rel="manifest" href="/manifest.webmanifest" />
<link rel="apple-touch-icon" href="/icon-192.png" />
<title>NBA Quant Predictor & Rolling Backtest</title>
<style>
  :root {
    --bg: #090d16;
    --panel: #111827;
    --panel-2: #172033;
    --border: rgba(148, 163, 184, 0.16);
    --text: #f8fafc;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --accent-2: #818cf8;
    --ok: #22c55e;
    --warn: #f59e0b;
    --bad: #ef4444;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: radial-gradient(circle at top right, rgba(56,189,248,0.08), transparent 40%),
                radial-gradient(circle at top left, rgba(129,140,248,0.08), transparent 40%),
                var(--bg);
    color: var(--text);
    min-height: 100vh;
    padding: 24px;
  }
  .container { max-width: 1360px; margin: 0 auto; }
  header {
    display: flex; justify-content: space-between; align-items: center;
    flex-wrap: wrap; gap: 16px; margin-bottom: 22px;
    padding: 18px 22px; background: var(--panel); border: 1px solid var(--border);
    border-radius: 16px;
  }
  .brand h1 { font-size: 1.35rem; font-weight: 700; letter-spacing: -0.02em; }
  .brand p { color: var(--muted); font-size: 0.88rem; margin-top: 4px; }
  .badge {
    background: rgba(56, 189, 248, 0.12); color: var(--accent);
    border: 1px solid rgba(56, 189, 248, 0.3); padding: 6px 12px;
    border-radius: 999px; font-size: 0.8rem; font-weight: 600;
  }
  .tabs { display: flex; gap: 10px; margin-bottom: 18px; }
  .tab-btn {
    background: var(--panel); color: var(--muted); border: 1px solid var(--border);
    padding: 10px 18px; border-radius: 12px; cursor: pointer; font-weight: 600;
    transition: all 0.15s ease;
  }
  .tab-btn.active {
    background: linear-gradient(135deg, var(--accent), var(--accent-2));
    color: #06101d; border-color: transparent;
  }
  .panel {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 16px; padding: 20px; margin-bottom: 18px;
  }
  .controls-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px; align-items: end;
  }
  label { display: block; font-size: 0.78rem; color: var(--muted); margin-bottom: 6px; font-weight: 600; }
  input, select {
    width: 100%; background: var(--panel-2); color: var(--text);
    border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px;
    font-size: 0.92rem; outline: none;
  }
  input:focus, select:focus { border-color: var(--accent); }
  .search-select { position: relative; }
  .dropdown-list {
    position: absolute; top: calc(100% + 4px); left: 0; right: 0;
    max-height: 220px; overflow-y: auto; background: #0d1424;
    border: 1px solid rgba(56,189,248,0.35); border-radius: 10px;
    z-index: 40; display: none; box-shadow: 0 14px 30px rgba(0,0,0,0.5);
  }
  .dropdown-list.open { display: block; }
  .dropdown-item { padding: 9px 12px; cursor: pointer; font-size: 0.9rem; }
  .dropdown-item:hover { background: rgba(56,189,248,0.16); color: var(--accent); }
  button.primary {
    background: linear-gradient(135deg, var(--accent), var(--accent-2));
    color: #050b14; border: none; border-radius: 10px; padding: 11px 18px;
    font-weight: 700; cursor: pointer; font-size: 0.92rem; width: 100%;
  }
  button.primary:hover { filter: brightness(1.08); }
  .api-key-help { display:flex; flex-direction:column; gap:6px; align-items:flex-start; }
  .secondary-link { display:inline-flex; align-items:center; justify-content:center; padding:11px 14px; border:1px solid var(--border, #334155); border-radius:10px; color:#dbeafe; text-decoration:none; font-weight:650; background:#172235; }
  .api-key-help small { color:#9aa9bd; line-height:1.45; max-width:440px; }
  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
    gap: 14px; margin-bottom: 18px;
  }
  .kpi {
    background: var(--panel-2); border: 1px solid var(--border);
    border-radius: 14px; padding: 15px;
  }
  .kpi .k-label { font-size: 0.76rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi .k-val { font-size: 1.45rem; font-weight: 800; margin-top: 6px; }
  .kpi .k-sub { font-size: 0.8rem; color: var(--muted); margin-top: 4px; }
  .conf-bar-wrap {
    height: 8px; background: rgba(255,255,255,0.08); border-radius: 999px;
    overflow: hidden; margin-top: 8px;
  }
  .conf-bar-fill {
    height: 100%; background: linear-gradient(90deg, var(--warn), var(--accent), var(--ok));
    transition: width 0.25s ease;
  }
  table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
  th, td { padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; }
  th { color: var(--muted); font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.04em; }
  td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
  .players-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 18px; }
  .pill-ok { color: var(--ok); font-weight: 700; }
  .pill-bad { color: var(--bad); font-weight: 700; }
  .hidden { display: none; }
  .table-wrap { overflow-x: auto; max-height: 460px; overflow-y: auto; }
  @media (max-width: 700px) {
    body { padding: 10px; padding-top: max(10px, env(safe-area-inset-top)); }
    header { padding: 14px; border-radius: 13px; }
    .brand h1 { font-size: 1.08rem; }
    .brand p { font-size: .76rem; line-height: 1.4; }
    .tabs { overflow-x: auto; }
    .tab-btn { white-space: nowrap; padding: 10px 12px; font-size: .82rem; }
    .panel { padding: 13px; border-radius: 13px; }
    .controls-grid { grid-template-columns: 1fr 1fr; gap: 10px; }
    .controls-grid > div:last-child { grid-column: 1 / -1; }
    .kpi-grid { grid-template-columns: 1fr 1fr; gap: 9px; }
    .kpi { padding: 11px; }
    .kpi .k-val { font-size: 1.12rem; }
    .players-grid { grid-template-columns: minmax(0, 1fr); gap: 0; }
    table { font-size: .78rem; min-width: 540px; }
    th, td { padding: 8px; }
  }
  @media (max-width: 380px) {
    .controls-grid { grid-template-columns: 1fr; }
    .controls-grid > div:last-child { grid-column: auto; }
    .kpi-grid { grid-template-columns: 1fr 1fr; }
  }
</style>
</head>
<body>
<div class="container">
  <header>
    <div class="brand">
      <h1>NBA Quant Predictor & Rolling Backtest</h1>
      <p>Prédictions de match • Scores • Points, passes, rebonds et tirs à 3 points des joueurs</p>
    </div>
    <div class="badge" id="engineBadge">Chargement...</div>
  </header>

  <div class="tabs">
    <button class="tab-btn active" data-tab="predTab">Prédiction de Match</button>
    <button class="tab-btn" data-tab="btTab">Backtest Rolling Window & Filtres</button>
  </div>

  <section id="predTab">
    <div class="panel">
      <div class="controls-grid">
        <div class="search-select">
          <label for="homeSearch">Équipe Domicile (recherche)</label>
          <input id="homeSearch" type="text" autocomplete="off" placeholder="Tape un nom d'équipe..." />
          <div id="homeDropdown" class="dropdown-list"></div>
        </div>
        <div>
          <label for="homeRest">Repos Domicile (jours)</label>
          <input id="homeRest" type="number" min="1" max="7" step="1" value="2" />
        </div>
        <div class="search-select">
          <label for="awaySearch">Équipe Extérieur (recherche)</label>
          <input id="awaySearch" type="text" autocomplete="off" placeholder="Tape un nom d'équipe..." />
          <div id="awayDropdown" class="dropdown-list"></div>
        </div>
        <div>
          <label for="awayRest">Repos Extérieur (jours)</label>
          <input id="awayRest" type="number" min="1" max="7" step="1" value="2" />
        </div>
        <div>
          <button class="primary" id="btnPredict">Prédire le match</button>
        </div>
        <div class="api-key-help">
          <a class="secondary-link" href="https://www.kaggle.com/settings" target="_blank" rel="noopener noreferrer">
            Créer / récupérer ma clé API Kaggle ↗
          </a>
          <small>La clé est à renseigner dans les variables d’environnement de l’hébergement, jamais dans l’application mobile.</small>
        </div>
      </div>
    </div>

    <div class="kpi-grid">
      <div class="kpi">
        <div class="k-label">Vainqueur Prédit</div>
        <div class="k-val" id="kpiWinner">—</div>
        <div class="k-sub" id="kpiWinProb">—</div>
      </div>
      <div class="kpi">
        <div class="k-label">Indice de Confiance</div>
        <div class="k-val" id="kpiConf">—</div>
        <div class="conf-bar-wrap"><div class="conf-bar-fill" id="confBar" style="width:0%"></div></div>
      </div>
      <div class="kpi">
        <div class="k-label">Écart Projeté (Dom - Ext)</div>
        <div class="k-val" id="kpiMargin">—</div>
        <div class="k-sub" id="kpiScore">—</div>
      </div>
      <div class="kpi">
        <div class="k-label">Total de Points Projeté</div>
        <div class="k-val" id="kpiTotal">—</div>
        <div class="k-sub" id="kpiHalfSplit">—</div>
      </div>
    </div>

    <div class="panel">
      <h3 style="margin-bottom:12px; font-size:1rem;">Projection Quart-Temps, Mi-Temps & Total</h3>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Équipe</th>
              <th class="num">Q1</th>
              <th class="num">Q2</th>
              <th class="num">1re MT</th>
              <th class="num">Q3</th>
              <th class="num">Q4</th>
              <th class="num">2e MT</th>
              <th class="num">Total</th>
            </tr>
          </thead>
          <tbody id="periodsBody"></tbody>
        </table>
      </div>
    </div>

    <div class="players-grid">
      <div class="panel">
        <h3 style="margin-bottom:12px; font-size:1rem;" id="homePlayersTitle">Joueurs — Domicile</h3>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Joueur</th>
                <th class="num">Min</th>
                <th class="num">Points</th>
                <th class="num">Passes (AST)</th>
                <th class="num">Rebonds (REB)</th>
                <th class="num">3 Pts (3PM)</th>
              </tr>
            </thead>
            <tbody id="homePlayersBody"></tbody>
          </table>
        </div>
      </div>
      <div class="panel">
        <h3 style="margin-bottom:12px; font-size:1rem;" id="awayPlayersTitle">Joueurs — Extérieur</h3>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Joueur</th>
                <th class="num">Min</th>
                <th class="num">Points</th>
                <th class="num">Passes (AST)</th>
                <th class="num">Rebonds (REB)</th>
                <th class="num">3 Pts (3PM)</th>
              </tr>
            </thead>
            <tbody id="awayPlayersBody"></tbody>
          </table>
        </div>
      </div>
    </div>
    <div class="panel" style="margin-top:0">
      <h3 style="margin-bottom:8px; font-size:1rem;">Contrôle qualité — modèles joueurs</h3>
      <p id="playerModelMetrics" style="color:var(--muted); font-size:.84rem; line-height:1.5;">
        MAE de validation chronologique : chargement...
      </p>
      <p style="color:var(--muted); font-size:.78rem; margin-top:6px;">
        MAE = erreur absolue moyenne en statistiques par joueur et par match. Elle mesure une validation passée, pas une garantie pour le prochain match.
      </p>
    </div>
  </section>

  <section id="btTab" class="hidden">
    <div class="panel">
      <div class="controls-grid">
        <div>
          <label for="fltSeason">Saison</label>
          <select id="fltSeason"></select>
        </div>
        <div>
          <label for="fltType">Type de match</label>
          <select id="fltType"></select>
        </div>
        <div>
          <label for="fltTeam">Équipe</label>
          <select id="fltTeam"></select>
        </div>
        <div>
          <label for="fltB2B">Fatigue / Back-to-back</label>
          <select id="fltB2B">
            <option value="Tous">Tous</option>
            <option value="Sans back-to-back">Sans back-to-back</option>
            <option value="Avec back-to-back">Avec back-to-back</option>
          </select>
        </div>
        <div>
          <label for="fltConf">Confiance min (%)</label>
          <input id="fltConf" type="number" min="0" max="95" step="5" value="0" />
        </div>
        <div>
          <button class="primary" id="btnFilter">Filtrer le backtest</button>
        </div>
      </div>
    </div>

    <div class="kpi-grid">
      <div class="kpi">
        <div class="k-label">Précision Vainqueur</div>
        <div class="k-val" id="btAcc">—</div>
        <div class="k-sub" id="btCount">—</div>
      </div>
      <div class="kpi">
        <div class="k-label">MAE Écart / Total</div>
        <div class="k-val" id="btMaeMargin">—</div>
        <div class="k-sub" id="btMaeTotal">—</div>
      </div>
      <div class="kpi">
        <div class="k-label">MAE Mi-Temps (MT1 / MT2)</div>
        <div class="k-val" id="btMaeHt">—</div>
        <div class="k-sub" id="btMaeQ">—</div>
      </div>
      <div class="kpi">
        <div class="k-label">Brier Score / Conf. Moy.</div>
        <div class="k-val" id="btBrier">—</div>
        <div class="k-sub" id="btAvgConf">—</div>
      </div>
    </div>

    <div class="panel">
      <h3 style="margin-bottom:12px; font-size:1rem;">Historique Backtest Hors-Échantillon (400 plus récents filtrés)</h3>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Date</th>
              <th>Saison</th>
              <th>Domicile</th>
              <th>Extérieur</th>
              <th class="num">Repos</th>
              <th>Prédit</th>
              <th class="num">Conf.</th>
              <th class="num">Prédit</th>
              <th class="num">Réel</th>
              <th class="num">Err. Écart</th>
              <th class="num">Err. Total</th>
              <th class="num">Statut</th>
            </tr>
          </thead>
          <tbody id="btBody"></tbody>
        </table>
      </div>
    </div>
  </section>
</div>

<script>
let TEAMS = [];
let selectedHome = "Boston Celtics";
let selectedAway = "Denver Nuggets";

function setupSearchable(inputId, dropdownId, initialVal, onSelect) {
  const inp = document.getElementById(inputId);
  const dd = document.getElementById(dropdownId);
  inp.value = initialVal;

  function renderList(filterText) {
    const q = filterText.trim().toLowerCase();
    const matches = TEAMS.filter(t => t.toLowerCase().includes(q));
    const list = matches.length ? matches : TEAMS;
    dd.innerHTML = list.map(t => `<div class="dropdown-item" data-val="${t}">${t}</div>`).join("");
    dd.querySelectorAll(".dropdown-item").forEach(el => {
      el.addEventListener("mousedown", (e) => {
        e.preventDefault();
        inp.value = el.dataset.val;
        dd.classList.remove("open");
        onSelect(el.dataset.val);
      });
    });
  }

  inp.addEventListener("focus", () => { renderList(inp.value); dd.classList.add("open"); });
  inp.addEventListener("input", () => { renderList(inp.value); dd.classList.add("open"); });
  inp.addEventListener("blur", () => setTimeout(() => dd.classList.remove("open"), 140));
}

async function initApp() {
  const metaRes = await fetch("/api/meta");
  const meta = await metaRes.json();
  TEAMS = meta.teams;
  document.getElementById("engineBadge").textContent =
    `Prêt • ${meta.backtest_count} matchs backtestés (${meta.build_seconds}s)`;

  setupSearchable("homeSearch", "homeDropdown", selectedHome, v => selectedHome = v);
  setupSearchable("awaySearch", "awayDropdown", selectedAway, v => selectedAway = v);

  fillSelect("fltSeason", ["Toutes", ...meta.seasons]);
  fillSelect("fltType", ["Tous", ...meta.game_types]);
  fillSelect("fltTeam", ["Toutes", ...TEAMS]);

  await runPrediction();
  await runBacktest();
}

function fillSelect(id, options) {
  const sel = document.getElementById(id);
  sel.innerHTML = options.map(o => `<option value="${o}">${o}</option>`).join("");
}

async function runPrediction() {
  const h = document.getElementById("homeSearch").value.trim() || selectedHome;
  const a = document.getElementById("awaySearch").value.trim() || selectedAway;
  const hr = document.getElementById("homeRest").value || 2;
  const ar = document.getElementById("awayRest").value || 2;

  const res = await fetch(`/api/predict?home=${encodeURIComponent(h)}&away=${encodeURIComponent(a)}&h_rest=${hr}&a_rest=${ar}`);
  const data = await res.json();
  if (data.error) { alert(data.error); return; }

  document.getElementById("kpiWinner").textContent = data.winner;
  document.getElementById("kpiWinProb").textContent = `Probabilité estimée : ${data.win_prob}%`;
  document.getElementById("kpiConf").textContent = `${data.confidence} / 100`;
  document.getElementById("confBar").style.width = `${data.confidence}%`;
  const signMargin = data.margin >= 0 ? `+${data.margin}` : `${data.margin}`;
  document.getElementById("kpiMargin").textContent = `${signMargin} pts`;
  document.getElementById("kpiScore").textContent = `${data.home_team} ${data.home_score} — ${data.away_score} ${data.away_team}`;
  document.getElementById("kpiTotal").textContent = `${data.total} pts`;
  document.getElementById("kpiHalfSplit").textContent =
    `MT1 : ${(data.ht1[0] + data.ht1[1]).toFixed(1)} pts • MT2 : ${(data.ht2[0] + data.ht2[1]).toFixed(1)} pts`;

  const pBody = document.getElementById("periodsBody");
  pBody.innerHTML = `
    <tr>
      <td><strong>${data.home_team} (Dom.)</strong></td>
      <td class="num">${data.qh[0]}</td><td class="num">${data.qh[1]}</td><td class="num"><strong>${data.ht1[0]}</strong></td>
      <td class="num">${data.qh[2]}</td><td class="num">${data.qh[3]}</td><td class="num"><strong>${data.ht2[0]}</strong></td>
      <td class="num"><strong>${data.home_score}</strong></td>
    </tr>
    <tr>
      <td><strong>${data.away_team} (Ext.)</strong></td>
      <td class="num">${data.qa[0]}</td><td class="num">${data.qa[1]}</td><td class="num"><strong>${data.ht1[1]}</strong></td>
      <td class="num">${data.qa[2]}</td><td class="num">${data.qa[3]}</td><td class="num"><strong>${data.ht2[1]}</strong></td>
      <td class="num"><strong>${data.away_score}</strong></td>
    </tr>
    <tr>
      <td><span style="color:var(--accent)">TOTAL COMBINÉ</span></td>
      <td class="num">${(data.qh[0]+data.qa[0]).toFixed(1)}</td>
      <td class="num">${(data.qh[1]+data.qa[1]).toFixed(1)}</td>
      <td class="num"><strong>${(data.ht1[0]+data.ht1[1]).toFixed(1)}</strong></td>
      <td class="num">${(data.qh[2]+data.qa[2]).toFixed(1)}</td>
      <td class="num">${(data.qh[3]+data.qa[3]).toFixed(1)}</td>
      <td class="num"><strong>${(data.ht2[0]+data.ht2[1]).toFixed(1)}</strong></td>
      <td class="num"><strong style="color:var(--accent)">${data.total}</strong></td>
    </tr>
  `;

  document.getElementById("homePlayersTitle").textContent = `Joueurs — ${data.home_team} (Domicile)`;
  document.getElementById("awayPlayersTitle").textContent = `Joueurs — ${data.away_team} (Extérieur)`;
  renderPlayers("homePlayersBody", data.home_players);
  renderPlayers("awayPlayersBody", data.away_players);
  const mae = data.home_players?.[0]?.model_mae || {};
  const metricNames = {points: "Points", assists: "Passes", rebounds: "Rebonds", three_pm: "3 points"};
  const metricText = Object.keys(metricNames)
    .map(key => `${metricNames[key]} : ${mae[key] == null ? "indisponible" : mae[key]}`)
    .join(" • ");
  document.getElementById("playerModelMetrics").textContent =
    `MAE de validation chronologique (statistiques/match) — ${metricText}`;
}

function renderPlayers(tbodyId, list) {
  const tb = document.getElementById(tbodyId);
  tb.innerHTML = list.map(p => `
    <tr>
      <td>${p.player}</td>
      <td class="num">${p.minutes}</td>
      <td class="num">${p.points ?? "—"}</td>
      <td class="num">${p.assists}</td>
      <td class="num">${p.rebounds}</td>
      <td class="num">${p.three_pm}</td>
    </tr>
  `).join("");
}

async function runBacktest() {
  const params = new URLSearchParams({
    season: document.getElementById("fltSeason").value,
    game_type: document.getElementById("fltType").value,
    team: document.getElementById("fltTeam").value,
    b2b: document.getElementById("fltB2B").value,
    min_conf: document.getElementById("fltConf").value || 0,
  });
  const res = await fetch(`/api/backtest?${params.toString()}`);
  const data = await res.json();
  const k = data.kpis;

  document.getElementById("btAcc").textContent = `${k.accuracy}%`;
  document.getElementById("btCount").textContent = `${k.count} matchs évalués`;
  document.getElementById("btMaeMargin").textContent = `${k.mae_margin} pts`;
  document.getElementById("btMaeTotal").textContent = `MAE Total : ${k.mae_total} pts`;
  document.getElementById("btMaeHt").textContent = `${k.mae_ht1} / ${k.mae_ht2}`;
  document.getElementById("btMaeQ").textContent = `MAE par quart-temps : ${k.mae_q} pts`;
  document.getElementById("btBrier").textContent = `${k.brier}`;
  document.getElementById("btAvgConf").textContent = `Confiance moyenne : ${k.avg_conf}%`;

  const tb = document.getElementById("btBody");
  tb.innerHTML = data.rows.map(r => {
    const wName = r.pred_win_h === 1 ? r.homeTeam : r.awayTeam;
    const statusHtml = r.correct === 1
      ? `<span class="pill-ok">OK</span>`
      : `<span class="pill-bad">Échec</span>`;
    return `
      <tr>
        <td>${r.date}</td>
        <td>${r.season}</td>
        <td>${r.homeTeam}</td>
        <td>${r.awayTeam}</td>
        <td class="num">${r.h_rest}j / ${r.a_rest}j</td>
        <td>${wName}</td>
        <td class="num">${r.confidence}%</td>
        <td class="num">${r.pred_h_score.toFixed(0)}-${r.pred_a_score.toFixed(0)}</td>
        <td class="num">${r.actual_h_score.toFixed(0)}-${r.actual_a_score.toFixed(0)}</td>
        <td class="num">${r.err_margin}</td>
        <td class="num">${r.err_total}</td>
        <td class="num">${statusHtml}</td>
      </tr>
    `;
  }).join("");
}

document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("predTab").classList.toggle("hidden", btn.dataset.tab !== "predTab");
    document.getElementById("btTab").classList.toggle("hidden", btn.dataset.tab !== "btTab");
  });
});

document.getElementById("btnPredict").addEventListener("click", runPrediction);
document.getElementById("btnFilter").addEventListener("click", runBacktest);

if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => navigator.serviceWorker.register("/service-worker.js").catch(() => {}));
}
initApp();
</script>
</body>
</html>
"""


def start_server(engine: NBAPredictionEngine, host: str = "0.0.0.0", port: int = 8765):
    engine_box = {"engine": engine}
    label_to_id = {v: k for k, v in TEAM_FR_LABELS.items()}
    sorted_teams = sorted(TEAM_FR_LABELS.values())
    seasons = (
        sorted(engine.backtest_df["season"].dropna().unique().tolist())
        if engine.backtest_df is not None and "season" in engine.backtest_df.columns
        else []
    )
    game_types = (
        sorted(engine.backtest_df["gameType"].dropna().unique().tolist())
        if engine.backtest_df is not None and "gameType" in engine.backtest_df.columns
        else []
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send_json(self, payload, status=200):
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)

            if parsed.path == "/health":
                raw = b"ok"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if parsed.path == "/manifest.webmanifest":
                raw = json.dumps({
                    "name": "NBA Quant Predictor",
                    "short_name": "NBA Predictor",
                    "start_url": "/",
                    "display": "standalone",
                    "background_color": "#090d16",
                    "theme_color": "#090d16",
                    "icons": [
                        {"src": "/icon-192.png", "sizes": "192x192", "type": "image/png"},
                        {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png"}
                    ]
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/manifest+json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if parsed.path == "/service-worker.js":
                raw = b"const CACHE='nba-predictor-shell-v1'; self.addEventListener('install',e=>e.waitUntil(caches.open(CACHE).then(c=>c.addAll(['/','/manifest.webmanifest'])))); self.addEventListener('fetch',e=>{if(e.request.method==='GET' && new URL(e.request.url).origin===location.origin && !new URL(e.request.url).pathname.startsWith('/api/')) e.respondWith(caches.match(e.request).then(r=>r||fetch(e.request)));});"
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript")
                self.send_header("Service-Worker-Allowed", "/")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if parsed.path in ("/icon-192.png", "/icon-512.png"):
                # Icône générée par le script de build dans le dossier assets.
                icon_path = Path(__file__).resolve().parent / "assets" / parsed.path.lstrip("/")
                if icon_path.exists():
                    raw = icon_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                else:
                    self.send_response(404); self.end_headers()
                return

            if parsed.path in ("/", "/index.html"):
                raw = HTML_TEMPLATE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if parsed.path == "/api/meta":
                engine = engine_box["engine"]
                self._send_json(
                    {
                        "teams": sorted_teams,
                        "seasons": seasons,
                        "game_types": game_types,
                        "backtest_count": int(len(engine.backtest_df)) if engine.backtest_df is not None else 0,
                        "build_seconds": engine.build_seconds,
                    }
                )
                return

            if parsed.path == "/api/predict":
                # Première analyse de la journée: actualisation des CSV puis reconstruction.
                try:
                    refresh_result = refresh_kaggle_data(force=False)
                    if refresh_result.get("updated"):
                        engine_box["engine"] = get_or_build_engine()
                except Exception as exc:
                    self._send_json({"error": f"Actualisation des données impossible: {exc}"}, status=503)
                    return
                engine = engine_box["engine"]
                home_name = qs.get("home", ["Boston Celtics"])[0].strip()
                away_name = qs.get("away", ["Denver Nuggets"])[0].strip()
                if home_name not in label_to_id or away_name not in label_to_id:
                    self._send_json({"error": "Équipe invalide."}, status=400)
                    return
                if home_name == away_name:
                    self._send_json({"error": "Choisis deux équipes différentes."}, status=400)
                    return
                try:
                    h_rest = float(np.clip(float(qs.get("h_rest", [2])[0]), 1.0, 7.0))
                    a_rest = float(np.clip(float(qs.get("a_rest", [2])[0]), 1.0, 7.0))
                except ValueError:
                    self._send_json({"error": "Jours de repos invalides."}, status=400)
                    return

                pred = engine.predict_matchup(label_to_id[home_name], label_to_id[away_name], h_rest, a_rest)
                self._send_json(pred)
                return

            if parsed.path == "/api/backtest":
                engine = engine_box["engine"]
                season = qs.get("season", ["Toutes"])[0]
                game_type = qs.get("game_type", ["Tous"])[0]
                team = qs.get("team", ["Toutes"])[0]
                b2b = qs.get("b2b", ["Tous"])[0]
                try:
                    min_conf = float(qs.get("min_conf", [0])[0])
                except ValueError:
                    min_conf = 0.0

                out = engine.query_backtest(
                    season=season,
                    game_type=game_type,
                    team=team,
                    min_conf=min_conf,
                    b2b_mode=b2b,
                )
                self._send_json(out)
                return

            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}"
    print(f"Serveur prêt sur le port {port}. Pour l'installation PWA, publier derrière HTTPS.")
    print("En local: http://127.0.0.1:" + str(port))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    eng = get_or_build_engine()
    start_server(eng, host=os.getenv("HOST", "0.0.0.0"),
                 port=int(os.getenv("PORT", "8765")))
