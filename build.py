"""Construit site/data.json : prochain match de chaque équipe + projections joueurs."""
import importlib, json, shutil, subprocess, tempfile
from pathlib import Path
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd
from scipy.stats import nbinom, poisson
from sklearn.ensemble import HistGradientBoostingRegressor

try: m = importlib.import_module("nba_predictor_mobile_2")
except ModuleNotFoundError: m = importlib.import_module("nba_predictor_mobile")

STATS = {"points": "Points", "assists": "Passes", "reboundsTotal": "Rebonds", "threePointersMade": "3 points"}
SCHEDULE = "LeagueSchedule26_27.csv"

def schedule(today):
    d = Path(tempfile.mkdtemp())
    subprocess.run(["kaggle","datasets","download","-d",m.KAGGLE_DATASET,"-f",SCHEDULE,"-p",str(d),"--unzip","-q"], check=True)
    s = pd.read_csv(next(d.rglob("*.csv")))
    low = {c.lower(): c for c in s.columns}
    def col(*names):
        for n in names:
            if n in low: return low[n]
        raise SystemExit(f"Colonne {names} absente. Colonnes : {list(s.columns)}")
    s = pd.DataFrame({"gid": s[col("gameid")], "home": s[col("hometeamid")], "away": s[col("awayteamid")],
        "date": s[col("gamedatetimeest","gamedatetime","gamedateest","gamedate")].astype(str).str[:10]})
    s["date"] = pd.to_datetime(s["date"], errors="coerce")
    s = s.dropna().sort_values("date")
    seen, games = set(), []
    for g in s[s.date >= today].itertuples():
        h, a = int(g.home), int(g.away)
        if h in m.NBA_TEAM_IDS and a in m.NBA_TEAM_IDS and not {h, a} <= seen:
            games.append((g.gid, g.date, h, a)); seen |= {h, a}
    return games, seen

def features(df, stat):
    df = df.sort_values(["personId","day","gameId"]).copy()
    g = df.groupby("personId")
    X = pd.DataFrame(index=df.index)
    for c in (stat, "numMinutes"):
        past = g[c].shift()
        for w in (3, 5, 10, 25):
            X[f"{c}{w}"] = past.groupby(df.personId).transform(lambda v: v.rolling(w, min_periods=1).mean())
        X[f"{c}_ewm"] = past.groupby(df.personId).transform(lambda v: v.ewm(halflife=5).mean())
        X[f"{c}_std"] = past.groupby(df.personId).transform(lambda v: v.rolling(10, min_periods=3).std())
    X["per_min"] = X[f"{stat}10"] / X["numMinutes10"].clip(lower=1)
    X["rest"] = g["day"].diff().dt.days.clip(0, 10)
    X["home"] = df["home"]
    X["n"] = g.cumcount()
    # ce que l'adversaire concède et son rythme, sur ses 15 matchs précédents
    opp = df.groupby(["opponentteamId","day","gameId"])[stat].sum(min_count=1).reset_index()
    opp["allowed"] = opp.groupby("opponentteamId")[stat].transform(lambda v: v.shift().rolling(15, min_periods=5).mean())
    X["opp"] = df[["opponentteamId","gameId"]].merge(opp[["opponentteamId","gameId","allowed"]], how="left")["allowed"].values
    return df, X

def main():
    today = pd.Timestamp(datetime.now(ZoneInfo("America/New_York")).date())
    m.refresh_kaggle_data(force=True)
    ts, ps = m.load_and_clean_data(str(m.TEAM_FILE), str(m.PLAYER_FILE))
    engine = m.NBAPredictionEngine(ts, ps); engine.run_rolling_backtest()   # moteur de match inchangé
    games, _ = schedule(today)
    if not games: raise SystemExit("Aucun match à venir dans le calendrier.")

    ps = ps[ps.numMinutes > 0].copy()
    ps["day"] = pd.to_datetime(ps.gameDateTimeEst.astype(str).str[:10])
    ps = ps.merge(ts[["gameId","teamId","home"]].rename(columns={"teamId":"playerteamId"}), how="left")
    latest = ps.sort_values("day").groupby("personId").tail(1)
    fut, rest = [], {}
    for gid, date, h, a in games:
        for team, other, home in ((h, a, 1), (a, h, 0)):
            last = ps.loc[ps.playerteamId == team, "day"].max()
            rest[team] = min(max((date - last).days, 1), 7)
            roster = latest[(latest.playerteamId == team) & (latest.day >= last - pd.Timedelta(days=14))]
            for p in roster.itertuples():
                fut.append(dict(personId=p.personId, playerName=p.playerName, gameId=gid, day=date,
                    playerteamId=team, opponentteamId=other, home=home, future=True))
    all_rows = pd.concat([ps.assign(future=False), pd.DataFrame(fut)], ignore_index=True)

    players, quality, pbt = {}, {}, {}
    for stat, label in STATS.items():
        df, X = features(all_rows, stat)
        past = (~df.future.astype(bool)) & (X.n >= 5)
        days = df.loc[past, "day"]; cut = days.quantile(0.85)
        train, test = past & (df.day < cut), past & (df.day >= cut)
        model = HistGradientBoostingRegressor(loss="poisson", learning_rate=0.03, max_iter=400,
                    max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1.0, random_state=0)
        model.fit(X[train], df.loc[train, stat])
        mu = np.clip(model.predict(X[test]), 0.05, None); y = df.loc[test, stat].values
        alpha = max(float(np.sum((y - mu)**2 - mu) / np.sum(mu**2)), 0.0)
        def dist(v): return poisson(v) if alpha < 1e-6 else nbinom(1/alpha, 1/(1 + alpha*v))
        # calibration : lignes proposées à 70 % sur des matchs jamais vus
        k = dist(mu).ppf(0.30) - 1; ok = k >= 0
        quality[label] = {"erreur": round(float(np.mean(abs(y - mu))), 2),
            "moyenne10": round(float(np.mean(abs(y - X.loc[test, f"{stat}10"]))), 2),
            "annonce": round(float(dist(mu[ok]).sf(k[ok]).mean()*100)) if ok.any() else None,
            "reel": round(float(np.mean(y[ok] > k[ok])*100)) if ok.any() else None}
        season = df.day.dt.year - (df.day.dt.month < 10)
        for yr in sorted(season[past].unique())[-2:]:
            tr, te = past & (season < yr), past & (season == yr) & (X.numMinutes10 >= 15)
            if tr.sum() < 1000 or not te.any(): continue
            model.fit(X[tr], df.loc[tr, stat])
            for r, v, y in zip(df[te].itertuples(), model.predict(X[te]), df.loc[te, stat]):
                row = pbt.setdefault((r.gameId, int(r.personId)), {"s": f"{yr}-{str(yr+1)[2:]}", "d": str(r.day.date()),
                    "n": r.playerName, "t": m.TEAM_FR_LABELS[int(r.playerteamId)], "o": m.TEAM_FR_LABELS[int(r.opponentteamId)], "v": {}})
                row["v"][label] = [round(float(v), 2), int(y), round(max(alpha, 1e-4), 4)]
        model.fit(X[past], df.loc[past, stat])
        f = df.future.astype(bool) & (X.numMinutes10 >= 15) & (X.n >= 5)
        for r, v in zip(df[f].itertuples(), np.clip(model.predict(X[f]), 0.05, None)):
            e = players.setdefault(int(r.personId), {"nom": r.playerName, "equipe": int(r.playerteamId), "stats": {}})
            sf = dist(v).sf(np.arange(0, 60))          # sf[k] = P(X > k) = over k,5
            e["stats"][label] = {"attendu": round(float(v), 1), "p": [round(float(x), 3) for x in sf if x >= 0.4]}

    out = []
    for gid, date, h, a in games:
        if h not in engine.final_team_state or a not in engine.final_team_state: continue
        r = engine.predict_matchup(h, a, rest[h], rest[a])
        out.append({"date": date.strftime("%d/%m"), "dom": r["home_team"], "ext": r["away_team"],
            "vainqueur": r["winner"], "proba": r["win_prob"], "score": [r["home_score"], r["away_score"]],
            "joueurs": sorted([p for p in players.values() if p["equipe"] in (h, a)],
                              key=lambda p: -p["stats"].get("Points", {}).get("attendu", 0))})
    site = Path("site"); site.mkdir(exist_ok=True)
    # icônes et manifeste (installation sur Android)
    import base64
    (site/"assets").mkdir(exist_ok=True)
    for name, b64 in ICONS.items(): (site/"assets"/name).write_bytes(base64.b64decode(b64))
    def dump(name, obj): (site/name).write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    dump("manifest.json", {"name": "NBA Predictor", "short_name": "NBA", "start_url": "./", "display": "standalone",
         "background_color": "#111111", "theme_color": "#111111",
         "icons": [{"src": f"assets/icon-{n}.png", "sizes": f"{n}x{n}", "type": "image/png"} for n in (192, 512)]})
    cols = ["date","season","gameType","homeTeam","awayTeam","h_rest","a_rest","is_b2b","prob_home","confidence","actual_win_h","correct",
            "pred_h_score","pred_a_score","actual_h_score","actual_a_score","err_margin","err_total","err_ht1","err_ht2","err_q_mean"]
    bt = engine.backtest_df.reindex(columns=cols)
    dump("bt.json", json.loads(bt.to_json(orient="records", double_precision=3)))
    dump("pbt.json", list(pbt.values()))
    # prédiction libre : toutes les affiches, repos de 1 à 4 jours
    engine._predict_team_players = lambda *a: []
    ids = sorted(engine.final_team_state, key=lambda i: m.TEAM_FR_LABELS[i])
    grid = {}
    for h in ids:
        for a in ids:
            if h == a: continue
            for hr in range(1, 5):
                for ar in range(1, 5):
                    r = engine.predict_matchup(h, a, hr, ar)
                    grid[f"{h}-{a}-{hr}-{ar}"] = [r["prob_home"], r["home_score"], r["away_score"], r["qh"], r["qa"]]
    dump("pred.json", {"equipes": [[i, m.TEAM_FR_LABELS[i]] for i in ids], "grille": grid,
         "joueurs": list(players.values())})
    shutil.copy("index.html", site)
    if Path("assets").is_dir(): shutil.copytree("assets", site/"assets", dirs_exist_ok=True)
    (site/"data.json").write_text(json.dumps({"genere": datetime.now(timezone.utc).isoformat(),
        "matchs": out, "qualite": quality}, ensure_ascii=False, allow_nan=False), encoding="utf-8")

ICONS = {'app-192.png': 'iVBORw0KGgoAAAANSUhEUgAAAMAAAADACAIAAADdvvtQAAAFCElEQVR4nO3dzXXbSBREYcjHIWjrhQJxKhOcU5lQJhEvcIzDAWESQDX5qh7ut/Sfuh8vG5AlGx+fXz8n4Kxv1QtANgKChIAgISBICAgSAoKEgCAhIEgICBICgoSAICEgSAgIEgKChIAgISBICAgSAoKEgCAhIEgICBICgoSAICEgSAgIEgKChIAgISBICAgSAoKEgCAhIEgICBICgoSAICEgSAgIku/VC3Dx3z//rn7kx6/1/197+2vuf/aarhvQfTHKb79sT9cKSIxm5598qZguEdDrunn84a5QUvOA3pzO5kfvnVHPgGq7Wel9IHULyCqdlZYHUqu/B3KuZxGxyP2anEBZr0qnoyg+oKx0bvXIKPsSllvPIn0LwQGlj34RvZHIS1j0xDflXs7yTqB+9SwStxYWUOKID4nbYFhAcBMWUOJdwiFxGwwLaAoc8X6JW8sLaMocdFfuAcXdVJ62+a7w3751QPP4NofY7BB6UI95Q74B3Q6ud0NPN+LckGlAziN7j9UEbAdiGtC9rodQ6K3PwjGgv40vaKyKrO3bBXR0TNGH0NHFGzbkFdDTAXW9kC3OTaCQV0CX0qN7o4B2vrcaH0LKBKoYBbSf1QTP6VH85BNQgyZEhybgMy6LgIaMI+g9PWSpJg1ZBHSCyfhGyd1OfUADZxdxCA1cpEN29QGd5jC+IaI3EhwQHBQHNPzNZ34VG7688tMr+wQqH58ufQuVAaXPzkTtGLNPoE22VzHbhSniA4o+xqIXPysLqMHsfBQOM/4EQq2eARnebRguaYgOAYVeDUOXvVITUI/ZWakaaYcTCIUICBICgoSAICkI6BW3e3ueN1jo8cMPRym5j+YEgoSAICEgSAgIEgKC5OPzy+izFcThBIKEgCAhIEgICBICgqTgiYUv+pLN8K83DfwD3/O1sM0P9GqcQJAQECQEBElBQK+4Tr/tJuOc93y7Usm3QHECQUJAkBAQJAQESU1AVt/x3kPVSDucQKE5hi57pUNA96w+h58ZLmmIngHhbcoC6nGAmygcZvwJFB1i9OJn8QHds73bsF2YojKgBu8/B7VjzD6BGiSYvoXigPo9O+Kxfs8GyT6BUC44oPI33yjRG6kPqNkT/J5q9oTG+oDOcZjdQLnbsQio01OM9+j0lGqLgCabcRQ6NAGfcbkEdIjP+E4LOi8fMwpoZxabv6zH66FMoIpRQFfTI3qvgJ6+txofP7NzEyjkFdB0fEDR9RxdvFs9k2FA09/HZDi+V8javmNAm7pevDa34NnKJtOAgib4IqsJ2A7ENKDp/yPrevzMnm7Etp7JOaDpz+B61zN7cCFzrmcyD2iyH99AoTdD7gFtanb8RMsLqHE9iVsLCyhxxIfEbTAsILgJC8j/plIUt8GwgKbAEe+XuLWC/6leNw867nbhgcR0Znkn0CJ36CvRGwkOaAof/Sx9C5GXsFu5l7P0dGbxAc2yMuqRziz7ErYS8cJELHK/JifQwvkoapbOrFtAs+WlciipZTeLngEtag+k3unMmgc0e/OBdIVuFpcIaHH70o6N6VLR3LpWQLdWL3mDf6JV4uPzi0HgvFZ/D4T3IyBICAgSAoKEgCAhIEgICBICgoSAICEgSAgIEgKChIAgISBICAgSAoKEgCAhIEgICBICgoSAICEgSAgIEgKChIAgISBICAgSAoKEgCAhIEgICBICgoSAICEgSAgIEgKChIAg+Q09S4wLq4cxYgAAAABJRU5ErkJggg==', 'app-512.png': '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', 'manifest.json': 'eyJuYW1lIjogIk5CQSBQcmVkaWN0b3IiLCAic2hvcnRfbmFtZSI6ICJOQkEiLCAic3RhcnRfdXJsIjogIi4uLyIsICJzY29wZSI6ICIuLi8iLCAiZGlzcGxheSI6ICJzdGFuZGFsb25lIiwgImJhY2tncm91bmRfY29sb3IiOiAiIzE0MjEzZCIsICJ0aGVtZV9jb2xvciI6ICIjMTQyMTNkIiwgImljb25zIjogW3sic3JjIjogImFwcC0xOTIucG5nIiwgInNpemVzIjogIjE5MngxOTIiLCAidHlwZSI6ICJpbWFnZS9wbmcifSwgeyJzcmMiOiAiYXBwLTUxMi5wbmciLCAic2l6ZXMiOiAiNTEyeDUxMiIsICJ0eXBlIjogImltYWdlL3BuZyJ9XX0='}

if __name__ == "__main__": main()
