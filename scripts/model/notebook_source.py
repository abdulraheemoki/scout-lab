# %% [markdown]
# # ⚽ Premier League Recruitment Model (free version)
#
# A free, homemade take on the "Jamestown Index" idea from Football Insights.
# For **every Premier League club**, it:
#
# 1. pulls per-90 stats for players across 20+ leagues (free FotMob public data),
# 2. scores each player's **dominance** (percentile in his league + position, adjusted for league strength),
# 3. builds each PL club's **style profile** (possession, press, directness, crossing, chance creation...),
# 4. finds each club's **squad gaps** (weak, old, thin or injured positions),
# 5. profiles each club's **recent signings** (its "recruitment fingerprint"),
# 6. ranks targets = **weighted dominance + style fit**, filtered by age and budget,
# 7. groups players into **k-means clusters** (player "types").
#
# **How to use:** Runtime ▸ Run all. Then change the settings in the next cell (club, position, weights) and re-run from the "Shortlist" section.
#
# Everything here uses free data and free tools. No API keys needed.

# %%
# ===================== SETTINGS: change these =====================
CLUB_TO_INSPECT   = "Brighton & Hove Albion"   # any current PL club (see the club list printed below)
POSITION_TO_INSPECT = None                     # None = use the club's biggest need, or one of: "GK","CB","FB","CM","AM/W","ST"

W_DOMINANCE = 0.60        # weight on how dominant the player is in his league
W_FIT       = 0.40        # weight on how well his style fits the club
MAX_AGE     = 26          # oldest target allowed
MIN_MINUTES = 900         # minimum minutes (last season + this season) to be considered
TOP_N       = 5           # targets per club per need position
NEEDS_PER_CLUB = 2        # how many need positions to fill per club
INCLUDE_GK_IN_NEEDS = False  # keeper stats are thin in free data (see README), so GK is left out of automatic needs
LEAGUE_FLOOR = 0.55       # floor of the league-strength lift (Premier League = 1.0)
FINGERPRINT_WEIGHT = 0.35 # how much the club's own recent signings shape its "ideal player" (0 = ignore)
USE_BUDGET_FILTER = True  # only show targets whose market value <= BUDGET_SHARE x club squad value
BUDGET_SHARE = 0.15
EXCLUDE_CLUBS = ["Arsenal", "Manchester City", "Liverpool", "Chelsea", "Manchester United",
                 "Tottenham Hotspur", "Real Madrid", "Barcelona", "Bayern München", "Paris Saint-Germain"]
FETCH_CONTRACTS = True    # look up contract end dates for PL squads + targets (slower, optional)
# SCOUT_REFRESH=1 (set by scripts/refresh.py) re-downloads even when cached CSVs exist.
REFRESH_DATA = __import__("os").environ.get("SCOUT_REFRESH", "0") == "1"
DATA_DIR, OUT_DIR, CHART_DIR = "data", "outputs", "outputs/charts"
# =================================================================

# %%
import os, json, time, math, re, warnings, threading
# www.fotmob.com/api signs each request. scripts/ is on the path when refresh runs.
from fotmob import signed_headers as _fotmob_headers
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
for d in (DATA_DIR, OUT_DIR, CHART_DIR): os.makedirs(d, exist_ok=True)
# Optional offline mode: if you uploaded the snapshot zip (from the project folder), unpack it so nothing needs downloading.
SNAPSHOT_ZIP = "pl_recruitment_data_snapshot.zip"
if os.path.exists(SNAPSHOT_ZIP) and not os.path.exists(f"{DATA_DIR}/player_stats_long.csv"):
    import zipfile; zipfile.ZipFile(SNAPSHOT_ZIP).extractall(DATA_DIR); print("Using the uploaded data snapshot.")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/json,text/plain,*/*",
    "Accept-Language": "en-GB,en;q=0.9",
    "Referer": "https://www.fotmob.com/",
}
# One session per thread. A shared Session is not safe under the download pool.
_TLS = threading.local()
# Final outcomes only (not each retry): used to abort a refresh that is being blocked.
FETCH_STATS = {"ok": 0, "404": 0, "403": 0, "429": 0, "err": 0}
_COOL_LOCK = threading.Lock()
_COOL_UNTIL = {"t": 0.0}

def _session():
    s = getattr(_TLS, "s", None)
    if s is None:
        s = requests.Session(); s.headers.update(HEADERS); _TLS.s = s
    return s

def _wait_cool():
    while True:
        with _COOL_LOCK:
            delay = _COOL_UNTIL["t"] - time.time()
        if delay <= 0:
            return
        time.sleep(min(delay, 5))

def _cool_off(seconds):
    with _COOL_LOCK:
        _COOL_UNTIL["t"] = max(_COOL_UNTIL["t"], time.time() + seconds)

class FotmobBlocked(RuntimeError):
    """Too many 403/429 responses to keep downloading. The live site must stay as it is."""

def _missing_object(response):
    """Some stat files 403 with an S3 AccessDenied body. That file is absent, not a ban."""
    body = response.content[:400]
    return b"AccessDenied" in body or body.lstrip().startswith(b"<?xml")

def get_json(url, tries=6):
    """Download JSON with polite retries. Returns None if it keeps failing.

    404, and an S3 AccessDenied on one stat file, are real misses. Other 403/429
    responses pause every download and retry: a burst sometimes gets a short block.
    A run of real blocks aborts the refresh instead of publishing a thin dataset.
    """
    blocked = FETCH_STATS.get("403", 0) + FETCH_STATS.get("429", 0)
    if blocked >= 25:
        raise FotmobBlocked(f"FotMob is blocking this runner ({FETCH_STATS}); last URL {url}")
    last = None
    for i in range(tries):
        _wait_cool()
        try:
            r = _session().get(url, timeout=30, headers=_fotmob_headers(url))
            if r.status_code == 200:
                FETCH_STATS["ok"] += 1
                return r.json()
            last = r.status_code
            if r.status_code == 404 or (r.status_code == 403 and _missing_object(r)):
                FETCH_STATS["404"] += 1
                return None
            if r.status_code in (403, 408, 429, 500, 502, 503, 520, 522):
                if i == 0:
                    print(f"  ! {r.status_code} on {url}; pausing", flush=True)
                _cool_off(8 * (i + 1))
            else:
                FETCH_STATS["err"] += 1
                return None
        except Exception:
            last = "err"
        time.sleep(min(20, 2 * (i + 1)))
    key = "403" if last == 403 else "429" if last == 429 else "err"
    print(f"  ! giving up ({last}) on {url}", flush=True)
    FETCH_STATS[key] = FETCH_STATS.get(key, 0) + 1
    return None

def cached(name, builder):
    """Load data/<name>.csv if it exists, otherwise build it and save it."""
    path = f"{DATA_DIR}/{name}.csv"
    if os.path.exists(path) and not REFRESH_DATA:
        return pd.read_csv(path)
    df = builder(); df.to_csv(path, index=False); return df

# %% [markdown]
# ## 1. Which free sources work?
# Quick health check. When this was built (Nov 2026): **FotMob public JSON worked**; Understat showed a maintenance page;
# FBref, Sofascore, Transfermarkt and WhoScored blocked scripted requests (HTTP 403); ClubElo's API returned errors (HTTP 500).
# The model only *needs* FotMob. If ClubElo is up, it's shown as a cross-check of league strength.

# %%
def status(url):
    try: return SESSION.get(url, timeout=15).status_code
    except Exception as e: return type(e).__name__
SOURCES = {
    "FotMob (used)": "https://www.fotmob.com/api/data/leagues?id=47",
    "Understat": "https://understat.com/league/EPL",
    "FBref": "https://fbref.com/en/comps/9/Premier-League-Stats",
    "ClubElo": f"http://api.clubelo.com/{pd.Timestamp.today().date()}",
    "Sofascore": "https://api.sofascore.com/api/v1/unique-tournament/17/seasons",
    "Transfermarkt": "https://www.transfermarkt.com/premier-league/startseite/wettbewerb/GB1",
}
source_status = {k: status(v) for k, v in SOURCES.items()}
print(pd.Series(source_status, name="HTTP status"))

# %% [markdown]
# ## 2. Leagues and seasons
# 23 leagues FotMob publishes full player stat tables for (with xG). For each league we use the **current season + the previous one**
# (e.g. 2025/26 + 2026/27, or 2025 + 2026 for calendar-year leagues like Brazil and MLS).

# %%
LEAGUES = {  # FotMob league id: (name, country)
    47: ("Premier League", "ENG"), 48: ("Championship", "ENG"), 87: ("LaLiga", "ESP"), 54: ("Bundesliga", "GER"),
    55: ("Serie A", "ITA"), 53: ("Ligue 1", "FRA"), 57: ("Eredivisie", "NED"), 61: ("Liga Portugal", "POR"),
    40: ("Belgian Pro League", "BEL"), 268: ("Brasileirão Série A", "BRA"), 130: ("MLS", "USA"),
    64: ("Scottish Premiership", "SCO"), 38: ("Austrian Bundesliga", "AUT"), 69: ("Swiss Super League", "SUI"),
    46: ("Danish Superliga", "DEN"), 71: ("Süper Lig", "TUR"), 59: ("Eliteserien", "NOR"), 67: ("Allsvenskan", "SWE"),
    135: ("Greek Super League", "GRE"), 140: ("LaLiga2", "ESP"), 146: ("2. Bundesliga", "GER"), 110: ("Ligue 2", "FRA"),
    86: ("Serie B", "ITA"), 252: ("HNL", "CRO"), 196: ("Ekstraklasa", "POL"),
}

def build_seasons():
    rows = []
    for lid, (lname, cc) in LEAGUES.items():
        d = get_json(f"https://www.fotmob.com/api/data/leagues?id={lid}")
        if not d: print("  ! could not load", lname); continue
        seen = set()
        for idx, link in enumerate(d["stats"]["seasonStatLinks"]):
            if link["TournamentId"] in seen: continue
            seen.add(link["TournamentId"])
            rows.append(dict(league_id=lid, league=lname, country=cc, season=link["Name"], season_idx=len(seen) - 1,
                             base=link["RelativePath"].replace("topstats.json", "")))
            if len(seen) == 2: break
    return pd.DataFrame(rows)

seasons = cached("seasons", build_seasons)
print(seasons.groupby("season_idx").season.agg(lambda s: sorted(set(s))))
print(len(seasons.league_id.unique()), "leagues loaded")

# %% [markdown]
# ## 3. Player stats
# We download FotMob's full stat tables (every player, not just the top 3) and turn them into **per-90** numbers over both seasons.
# Some FotMob tables are per-90 already, some are totals, some are averages. The code handles each kind.

# %%
# stat name -> kind ("p90" = table value is per 90; "tot" = season total; "avg" = an average like rating)
PLAYER_STATS = {
    "mins_played": "tot", "rating": "avg", "goals": "tot", "goal_assist": "tot", "expected_goals": "tot",
    "expected_goalsontarget": "tot", "expected_assists": "tot", "big_chance_created": "tot", "total_att_assist": "tot",
    "penalty_won": "tot", "big_chance_missed": "tot", "clean_sheet": "tot", "_goals_prevented": "tot",
    "_save_percentage": "avg", "total_scoring_att": "p90", "ontarget_scoring_att": "p90", "accurate_pass": "p90",
    "accurate_long_balls": "p90", "lbp_total": "p90", "won_contest": "p90", "defensive_contributions": "p90",
    "total_tackle": "p90", "interception": "p90", "effective_clearance": "p90", "outfielder_block": "p90",
    "ball_recovery": "p90", "poss_won_att_3rd": "p90", "saves": "p90",
}

def fetch_stat(job):
    row, stat = job
    d = get_json(f"https://data.fotmob.com/{row['base']}{stat}.json")
    if not d or not d.get("TopLists"): return []
    lst = d["TopLists"][0]["StatList"]
    thr = min((x.get("MinutesPlayed") or 0) for x in lst) if lst else 0
    return [dict(league_id=row["league_id"], season_idx=row["season_idx"], stat=stat,
                 player_id=x["ParticiantId"], player=x["ParticipantName"], team_id=x["TeamId"], team=x["TeamName"],
                 value=x["StatValue"], minutes=x.get("MinutesPlayed"), matches=x.get("MatchesPlayed"),
                 positions=",".join(map(str, x.get("Positions") or [])), list_min_minutes=thr) for x in lst]

def build_player_long():
    jobs = [(r, s) for _, r in seasons.iterrows() for s in PLAYER_STATS]
    print(f"Downloading {len(jobs)} stat tables...", flush=True)
    done = {"n": 0}
    def wrapped(job):
        rows = fetch_stat(job)
        done["n"] += 1
        if done["n"] % 150 == 0 or done["n"] == len(jobs):
            print(f"  stat tables {done['n']}/{len(jobs)}", flush=True)
        return rows
    with ThreadPoolExecutor(4) as ex:
        out = [row for res in ex.map(wrapped, jobs) for row in res]
    return pd.DataFrame(out)

player_long = cached("player_stats_long", build_player_long)
print(f"{len(player_long):,} stat rows, {player_long.player_id.nunique():,} players")

# %%
def aggregate_players(long):
    """One row per (player, league): per-90 stats over current + previous season."""
    mins = long[long.stat == "mins_played"][["league_id", "season_idx", "player_id", "player", "team_id", "team", "value", "positions"]]
    mins = mins.rename(columns={"value": "season_minutes"})
    # best known position list per player-season (mins table sometimes lacks it)
    pos = (long[long.positions.fillna("") != ""].groupby(["league_id", "season_idx", "player_id"]).positions.first())
    mins = mins.set_index(["league_id", "season_idx", "player_id"])
    mins["positions"] = pos.reindex(mins.index).fillna(mins["positions"].fillna(""))
    mins = mins.reset_index()
    base = mins.copy()
    for stat, kind in PLAYER_STATS.items():
        if stat == "mins_played": continue
        s = long[long.stat == stat]
        if s.empty:
            base[f"{stat}__tot"] = np.nan; base[f"{stat}__cov"] = 0; continue
        thr = s.groupby(["league_id", "season_idx"]).list_min_minutes.min()
        s = s.set_index(["league_id", "season_idx", "player_id"])
        key = list(zip(base.league_id, base.season_idx, base.player_id))
        val = s["value"].reindex(key).values
        present = ~pd.isna(val)
        exists = pd.Series(list(zip(base.league_id, base.season_idx))).map(lambda k: k in thr.index).values
        t = pd.Series(list(zip(base.league_id, base.season_idx))).map(thr).fillna(np.inf).values
        # a player missing from a table counts as zero only if he played enough minutes to have been listed
        covered = present | (exists & (base.season_minutes.values >= t) & (kind != "avg"))
        v = np.where(present, val.astype(float), 0.0)
        m = base.season_minutes.values.astype(float)
        if kind == "p90": total = v * m / 90
        elif kind == "tot": total = v
        else: total = v * m   # avg: minute-weighted
        base[f"{stat}__tot"] = np.where(covered, total, 0.0)
        base[f"{stat}__cov"] = np.where(covered, m, 0.0)
    # roll up both seasons per player + league
    tot_cols = [c for c in base.columns if c.endswith("__tot") or c.endswith("__cov")]
    base = base.sort_values("season_idx")   # season_idx 0 = current season, so "first" = latest
    g = base.groupby(["player_id", "league_id"])
    agg = g[tot_cols + ["season_minutes"]].sum()
    agg["player"] = g.player.first(); agg["stats_team_id"] = g.team_id.first(); agg["stats_team"] = g.team.first()
    agg["positions"] = g.positions.first()
    agg["minutes_this_season"] = base[base.season_idx == 0].groupby(["player_id", "league_id"]).season_minutes.sum().reindex(agg.index).fillna(0)
    agg = agg.reset_index().rename(columns={"season_minutes": "minutes"})
    for stat, kind in PLAYER_STATS.items():
        if stat == "mins_played": continue
        cov = agg[f"{stat}__cov"]
        if kind == "avg": agg[stat] = np.where(cov > 0, agg[f"{stat}__tot"] / cov.replace(0, np.nan), np.nan)
        else: agg[stat] = np.where(cov > 0, agg[f"{stat}__tot"] / cov.replace(0, np.nan) * 90, np.nan)
    agg = agg.rename(columns={"_goals_prevented": "goals_prevented", "_save_percentage": "save_pct", "clean_sheet": "clean_sheets"})
    return agg.drop(columns=tot_cols)

players = aggregate_players(player_long)
players["league"] = players.league_id.map(lambda i: LEAGUES[i][0])
print(players.shape); players.sort_values("minutes", ascending=False).head(3)

# %% [markdown]
# ### Positions
# FotMob position codes are grid slots (row = depth on the pitch, column = left/right). We map each player's **main** slot to 6 groups:
# **GK, CB, FB** (full-backs and wing-backs), **CM** (holding + central midfield), **AM/W** (number 10s and wingers), **ST**.

# %%
def pos_group(pid):
    try: pid = int(str(pid).split(",")[0])
    except Exception: return None
    row, col = pid // 10, pid % 10
    edge = col in (1, 2, 8, 9)
    if row == 1: return "GK"
    if row in (3, 4): return "FB" if edge else "CB"
    if row in (5, 6): return "FB" if edge else "CM"
    if row == 7: return "AM/W" if edge else "CM"
    if row in (8, 9): return "AM/W"
    if row >= 10: return "ST"
    return None

# %% [markdown]
# ## 4. Current squads (ages, market values, injuries) and recent transfers
# FotMob team pages give every squad player's age, position and estimated market value, plus each club's transfers in and out.
# We load every team that appears in this season's stats (~400 teams).

# %%
def fetch_team(tid):
    d = get_json(f"https://www.fotmob.com/api/data/teams?id={tid}")
    if not d: return None
    sq, tr = [], []
    try:
        for grp in d["squad"]["squad"]:
            if grp["title"] == "coach": continue
            for m in grp["members"]:
                sq.append(dict(player_id=m["id"], name=m["name"], team_id=tid, team_name=d["details"]["name"],
                               age=m.get("age"), dob=m.get("dateOfBirth"), market_value_eur=m.get("transferValue"),
                               squad_positions=m.get("positionIds"), injured=bool(m.get("injury")),
                               injury_note=(m.get("injury") or {}).get("expectedReturn")))
    except Exception: pass
    try:
        for kind, lst in d["transfers"]["data"].items():
            for x in lst:
                tr.append(dict(team_id=tid, kind=kind, player_id=x.get("playerId"), name=x.get("name"),
                               date=(x.get("transferDate") or "")[:10], from_club=x.get("fromClubFullName"),
                               from_club_id=x.get("fromClubId"), to_club=x.get("toClubFullName"), on_loan=x.get("onLoan"),
                               fee_eur=(x.get("fee") or {}).get("value")))
    except Exception: pass
    return sq, tr

def build_squads_and_transfers():
    cur = player_long[player_long.season_idx == 0]
    tids = sorted(cur.team_id.dropna().astype(int).unique())
    print(f"Loading {len(tids)} squads...", flush=True)
    with ThreadPoolExecutor(4) as ex: res = list(ex.map(fetch_team, tids))
    failed = [i for i, row in enumerate(res) if row is None]
    if failed:
        print(f"retrying {len(failed)} squads slowly...", flush=True)
        time.sleep(8)
        for i in failed:
            time.sleep(0.4)
            res[i] = fetch_team(tids[i])
    still = [tids[i] for i, row in enumerate(res) if row is None]
    if len(still) > 15:
        raise FotmobBlocked(f"{len(still)} team pages failed after a retry, first ids {still[:8]}")
    res = [row if row is not None else ([], []) for row in res]
    sq = pd.DataFrame([r for s, _ in res for r in s]); tr = pd.DataFrame([r for _, t in res for r in t])
    tr.to_csv(f"{DATA_DIR}/transfers.csv", index=False)
    return sq

squads = cached("squads", build_squads_and_transfers)
transfers = pd.read_csv(f"{DATA_DIR}/transfers.csv")
team_league = (player_long[player_long.season_idx == 0].groupby("team_id").league_id.agg(lambda s: s.mode().iloc[0]))
squads["team_league_id"] = squads.team_id.map(team_league)
squads = squads.sort_values("team_league_id", key=lambda s: s.map({47: 0}).fillna(1)).drop_duplicates("player_id")
print(len(squads), "squad players |", len(transfers), "transfer records")

# %%
# attach age / current club / value to each player row
sq = squads.set_index("player_id")
players["age"] = players.player_id.map(sq.age)
players["current_team"] = players.player_id.map(sq.team_name).fillna(players.stats_team)
players["current_team_id"] = players.player_id.map(sq.team_id).fillna(players.stats_team_id)
players["market_value_eur"] = players.player_id.map(sq.market_value_eur)
players["injured"] = players.player_id.map(sq.injured)
first_pos = players.player_id.map(sq.squad_positions).fillna(players.positions)
players["pos_group"] = first_pos.map(pos_group)
players = players[players.pos_group.notna()].copy()
print(players.pos_group.value_counts())

# %% [markdown]
# ## 5. League strength
# Top flights use the **UEFA five-year country coefficient**, not squad market value.
# The raw ratio is the country's coefficient divided by England's, so the Premier League
# is 1.0. That ratio is lifted with `LEAGUE_FLOOR`: a ratio of 0 would score 0.55 and
# England stays at 1.0, so a coefficient that is a quarter of England's is not crushed
# toward 0.25.
#
# Second divisions have no UEFA coefficient. A flat 75% of the country's top-flight ratio
# put the Championship (0.888) above Ligue 1, Liga Portugal and the Eredivisie. They now
# take their multiplier from the Opta Power Rankings league average (the mean of every
# club's 0–100 team rating). A straight line is fitted to the top flights, Opta rating
# against the UEFA multiplier, and the Championship, Serie B, LaLiga2, 2. Bundesliga and
# Ligue 2 are read off that line. MLS and the Brasileirão are outside UEFA and use the
# same line, because Opta publishes a league average for both.

# %%
# Five-year association coefficients for the 2027 ranking (seasons 2022/23 through 2026/27;
# the 2026/27 column is still a partial season). Source: Bert Kassies,
# https://kassiesa.net/uefa/data/method5/crank2027.html
# Last-Modified 26 November 2026, 22:00 UTC. Read on 30 November 2026.
# UEFA's own five-year table the same day (uefa.com homepage, "Association club coefficients
# — five-year coefficients") had the same order, with England at 109.019 after a slightly
# earlier cut of the partial 2026/27 season. These points move after each European round.
UEFA_COEFFICIENT = {  # model country code -> five-year points
    "ENG": 109.227, "ITA": 93.446, "ESP": 87.899, "GER": 86.259, "FRA": 73.653,
    "POR": 70.150, "BEL": 65.375, "NED": 57.395, "TUR": 54.675, "GRE": 47.612,
    "POL": 46.125, "DEN": 42.306, "NOR": 41.612, "SUI": 32.200, "AUT": 30.050,
    "CRO": 27.906, "SCO": 27.250, "SWE": 27.000,
}
# Opta Power Rankings league averages (mean club rating, 0–100). The Analyst explains
# the method at https://theanalyst.com/articles/strongest-football-leagues-in-the-world-opta-power-rankings
# That page's table did not come through on 1 December 2026 (Cloudflare challenge; the
# article HTML was last modified 27 July 2026 and contains no ratings). The numbers
# below are the Opta league averages published 23 November 2026 at
# https://www.sportscompany.com.tr/blog/opta-dunyanin-en-guclu-100-futbol-ligini-acikladi
# (the page attributes the table to Opta). Read on 1 December 2026.
OPTA_LEAGUE_RATING = {
    "Premier League": 92.4, "Bundesliga": 87.1, "LaLiga": 87.0, "Serie A": 86.0, "Ligue 1": 85.9,
    "Brasileirão Série A": 84.2, "Belgian Pro League": 83.6, "Liga Portugal": 82.4,
    "Championship": 81.2, "Eredivisie": 81.1, "Süper Lig": 80.8, "Eliteserien": 80.5,
    "Ekstraklasa": 80.2, "MLS": 80.1, "Danish Superliga": 79.9, "Swiss Super League": 79.7,
    "LaLiga2": 79.6, "Greek Super League": 79.4, "Austrian Bundesliga": 78.9, "HNL": 78.6,
    "2. Bundesliga": 78.5, "Allsvenskan": 78.0, "Serie B": 75.8, "Scottish Premiership": 75.7,
    "Ligue 2": 75.4,
}
# No UEFA coefficient. Multiplier is the Opta line, not a share of the top flight.
OPTA_FIT_LEAGUES = {
    "Championship", "Serie B", "LaLiga2", "2. Bundesliga", "Ligue 2",
    "MLS", "Brasileirão Série A",
}

def _ratio_to_multiplier(ratio):
    """Lift an England-relative ratio onto [LEAGUE_FLOOR, 1]. England stays 1.0."""
    return LEAGUE_FLOOR + (1.0 - LEAGUE_FLOOR) * float(ratio)

def build_league_strength():
    """One row per league in LEAGUES. Top flights stay on the UEFA lift.

    Championship, Serie B, LaLiga2, 2. Bundesliga, Ligue 2, MLS and the
    Brasileirão take a least-squares line of Opta league rating to the
    UEFA multiplier of the top flights, clipped to [LEAGUE_FLOOR, 1].
    """
    names = {name for name, _cc in LEAGUES.values()}
    unknown = OPTA_FIT_LEAGUES - names
    if unknown:
        raise KeyError(f"Opta fit names a league that is not scraped: {sorted(unknown)}")
    missing_opta = names - set(OPTA_LEAGUE_RATING)
    if missing_opta:
        raise KeyError(f"no Opta league rating for {sorted(missing_opta)}")
    england = UEFA_COEFFICIENT["ENG"]
    uefa_mult = {}
    for lname, cc in (pair for pair in LEAGUES.values() if pair[0] not in OPTA_FIT_LEAGUES):
        if cc not in UEFA_COEFFICIENT:
            raise KeyError(f"no UEFA coefficient for {lname} ({cc})")
        uefa_mult[lname] = _ratio_to_multiplier(UEFA_COEFFICIENT[cc] / england)
    order = list(uefa_mult)
    slope, intercept = np.polyfit(
        np.array([OPTA_LEAGUE_RATING[n] for n in order], float),
        np.array([uefa_mult[n] for n in order], float),
        1,
    )

    def from_opta(lname):
        raw = float(intercept + slope * OPTA_LEAGUE_RATING[lname])
        return float(np.clip(raw, LEAGUE_FLOOR, 1.0))

    rows = []
    for lid, (lname, cc) in LEAGUES.items():
        if lname in OPTA_FIT_LEAGUES:
            rows.append(dict(league_id=lid, league=lname, country=cc, kind="opta",
                             coefficient=np.nan, ratio=np.nan, opta=OPTA_LEAGUE_RATING[lname],
                             multiplier=from_opta(lname)))
        else:
            ratio = UEFA_COEFFICIENT[cc] / england
            rows.append(dict(league_id=lid, league=lname, country=cc, kind="uefa",
                             coefficient=UEFA_COEFFICIENT[cc], ratio=ratio, opta=OPTA_LEAGUE_RATING[lname],
                             multiplier=uefa_mult[lname]))
    return pd.DataFrame(rows), float(slope), float(intercept)

league_strength, _opta_slope, _opta_intercept = build_league_strength()
league_strength = league_strength.sort_values(["multiplier", "league"], ascending=[False, True]).reset_index(drop=True)
if len(league_strength) != len(LEAGUES) or league_strength.multiplier.isna().any():
    raise RuntimeError("every scraped league needs a strength multiplier")
_mult = league_strength.set_index("league").multiplier
if abs(float(_mult["Premier League"]) - 1.0) > 1e-9:
    raise RuntimeError("Premier League multiplier is not 1")
if (league_strength.multiplier < LEAGUE_FLOOR - 1e-9).any() or (league_strength.multiplier > 1 + 1e-9).any():
    raise RuntimeError("a league multiplier fell outside the 0.55–1 scale")
# The Championship has to sit below these three. A 0.75 top-flight share did not.
for _other in ("Ligue 1", "Eredivisie", "Liga Portugal"):
    if float(_mult["Championship"]) >= float(_mult[_other]):
        raise RuntimeError(
            f"Championship multiplier {float(_mult['Championship']):.3f} is not below {_other} ({float(_mult[_other]):.3f})"
        )

if source_status.get("ClubElo") == 200:   # optional cross-check, not an input
    try:
        elo = pd.read_csv(SOURCES["ClubElo"])
        print("ClubElo mean Elo of top-flight clubs by country:\n", elo[elo.Level == 1].groupby("Country").Elo.mean().sort_values(ascending=False).round(0).head(15))
    except Exception as e: print("ClubElo cross-check failed:", e)
league_strength.to_csv(f"{OUT_DIR}/league_strength.csv", index=False)
print(f"Opta fit: multiplier = {_opta_intercept:.4f} + {_opta_slope:.4f} × rating")
print(league_strength[["league", "kind", "opta", "coefficient", "multiplier"]].assign(
    opta=lambda d: d.opta.round(1), coefficient=lambda d: d.coefficient.round(3), multiplier=lambda d: d.multiplier.round(3)
).to_string(index=False))

# %% [markdown]
# ## 6. Dominance score
# For each position we pick the stats that show **quality** (weights below). Every stat becomes a **percentile within the player's own league and position**
# (players with at least `MIN_MINUTES`). The weighted average percentile is the *raw dominance*. Multiplied by the league multiplier, it becomes **dominance (0–100)**.

# %%
STYLE_FEATURES = {   # stats used to describe HOW a player plays (for style fit + clustering)
    "GK": ["saves", "goals_prevented", "save_pct", "clean_sheets", "accurate_pass", "accurate_long_balls"],
    "CB": ["total_tackle", "interception", "effective_clearance", "outfielder_block", "ball_recovery", "accurate_pass",
           "lbp_total", "accurate_long_balls", "poss_won_att_3rd", "won_contest", "expected_goals"],
    "FB": ["total_tackle", "interception", "ball_recovery", "effective_clearance", "poss_won_att_3rd", "accurate_pass", "lbp_total",
           "accurate_long_balls", "won_contest", "total_att_assist", "expected_assists"],
    "CM": ["accurate_pass", "lbp_total", "accurate_long_balls", "total_att_assist", "expected_assists", "won_contest",
           "total_tackle", "interception", "ball_recovery", "poss_won_att_3rd", "expected_goals", "total_scoring_att"],
    "AM/W": ["expected_goals", "total_scoring_att", "expected_assists", "total_att_assist", "big_chance_created", "won_contest",
             "accurate_pass", "lbp_total", "poss_won_att_3rd", "defensive_contributions"],
    "ST": ["expected_goals", "total_scoring_att", "ontarget_scoring_att", "expected_goalsontarget", "expected_assists",
           "total_att_assist", "won_contest", "accurate_pass", "poss_won_att_3rd", "defensive_contributions"],
}
DOMINANCE_WEIGHTS = {  # stats used to judge HOW GOOD a player is
    "GK": {"goals_prevented": 3, "save_pct": 2, "clean_sheets": 1, "rating": 2},
    "CB": {"defensive_contributions": 1, "interception": 0.5, "effective_clearance": 0.5, "outfielder_block": 0.5,
           "ball_recovery": 0.5, "accurate_pass": 1, "lbp_total": 1, "rating": 2},
    "FB": {"defensive_contributions": 1, "total_tackle": 0.5, "interception": 0.5, "expected_assists": 1, "total_att_assist": 1,
           "accurate_pass": 0.5, "lbp_total": 0.5, "won_contest": 0.5, "rating": 2},
    "CM": {"accurate_pass": 1, "lbp_total": 1, "expected_assists": 1, "total_att_assist": 0.5, "defensive_contributions": 1,
           "ball_recovery": 0.5, "interception": 0.5, "total_tackle": 0.5, "rating": 2},
    "AM/W": {"goals": 1, "expected_goals": 1.5, "expected_assists": 1.5, "total_att_assist": 1, "big_chance_created": 1,
             "won_contest": 1, "poss_won_att_3rd": 0.5, "rating": 2},
    "ST": {"goals": 2, "expected_goals": 2, "expected_goalsontarget": 1, "expected_assists": 1, "total_att_assist": 0.5,
           "won_contest": 0.5, "rating": 2},
}
LABELS = {"saves": "saves", "goals_prevented": "goals prevented", "save_pct": "save %", "clean_sheets": "clean sheets",
          "accurate_pass": "accurate passes", "accurate_long_balls": "accurate long balls", "total_tackle": "tackles",
          "interception": "interceptions", "effective_clearance": "clearances", "outfielder_block": "blocks",
          "ball_recovery": "recoveries", "lbp_total": "line-breaking passes", "poss_won_att_3rd": "final-third ball wins",
          "won_contest": "successful dribbles", "expected_goals": "xG", "total_att_assist": "chances created",
          "expected_assists": "xA", "total_scoring_att": "shots", "big_chance_created": "big chances created",
          "defensive_contributions": "defensive actions", "ontarget_scoring_att": "shots on target",
          "expected_goalsontarget": "xGOT", "goals": "goals", "rating": "FotMob rating"}
ALL_FEATS = sorted({f for v in STYLE_FEATURES.values() for f in v} | {f for v in DOMINANCE_WEIGHTS.values() for f in v})

pool = players[players.minutes >= MIN_MINUTES].copy()
for f in ALL_FEATS:   # percentile within league + position group; missing data -> neutral 50
    pool[f"pct_{f}"] = pool.groupby(["league_id", "pos_group"])[f].rank(pct=True) * 100
    pool[f"pct_{f}"] = pool[f"pct_{f}"].fillna(50)

def raw_dominance(r):
    w = DOMINANCE_WEIGHTS[r.pos_group]
    return sum(r[f"pct_{f}"] * wt for f, wt in w.items()) / sum(w.values())

pool["dominance_raw"] = pool.apply(raw_dominance, axis=1)
pool["league_multiplier"] = pool.league_id.map(league_strength.set_index("league_id").multiplier).fillna(LEAGUE_FLOOR)
pool["dominance"] = (pool.dominance_raw * pool.league_multiplier).round(1)
# percentile of dominance inside his own league + position (used for "top 10%" checks)
pool["dom_pct_in_league"] = (pool.groupby(["league_id", "pos_group"]).dominance_raw.rank(pct=True) * 100).round(1)
# if a player has rows in two leagues (moved), keep the one with more minutes
pool = pool.sort_values("minutes", ascending=False).drop_duplicates("player_id").reset_index(drop=True)
print(len(pool), "players with >=", MIN_MINUTES, "minutes")
pool.sort_values("dominance", ascending=False)[["player", "current_team", "league", "pos_group", "age", "minutes", "dominance_raw", "dominance"]].head(10)

# %% [markdown]
# ## 7. Club style profiles (all 20 PL clubs)
# Team stats from FotMob for this season (70%) blended with last season (30%, if the club was in the PL).
# Each style dimension is turned into a z-score versus the other 19 clubs (0 = league average, +1 = well above average).
# Note: FotMob does not publish PPDA, so **pressing = possession won in the final third per match**.

# %%
TEAM_STATS = ["possession_percentage_team", "accurate_pass_team", "accurate_long_balls_team", "accurate_cross_team",
              "poss_won_att_3rd_team", "total_tackle_team", "interception_team", "expected_goals_team",
              "expected_goals_conceded_team", "touches_in_opp_box_team", "big_chance_team", "squad_value_team"]

def build_team_stats():
    rows = []
    for _, r in seasons[seasons.league_id == 47].iterrows():
        for s in TEAM_STATS:
            d = get_json(f"https://data.fotmob.com/{r['base']}{s}.json")
            if not d: continue
            t = d["TopLists"][0]; per_match = "per match" in (t.get("Title") or "").lower() or s == "possession_percentage_team"
            for x in t["StatList"]:
                v = x["StatValue"]
                if not per_match and s != "squad_value_team" and x.get("MatchesPlayed"): v = v / x["MatchesPlayed"]
                rows.append(dict(season_idx=r["season_idx"], team_id=x["TeamId"], team=x["ParticipantName"], stat=s, value=v))
    return pd.DataFrame(rows)

team_long = cached("pl_team_stats", build_team_stats)
tw = team_long.pivot_table(index=["team_id", "season_idx"], columns="stat", values="value").reset_index()
cur_ids = tw[tw.season_idx == 0].team_id.unique()
names = team_long[team_long.season_idx == 0].drop_duplicates("team_id").set_index("team_id").team

def style_dims(df):
    o = pd.DataFrame(index=df.index)
    o["possession"] = df.possession_percentage_team
    o["directness"] = df.accurate_long_balls_team / df.accurate_pass_team
    o["crossing"] = df.accurate_cross_team
    o["pressing"] = df.poss_won_att_3rd_team
    o["defensive_activity"] = df.total_tackle_team + df.interception_team
    o["chance_volume"] = df.expected_goals_team
    o["box_presence"] = df.touches_in_opp_box_team
    o["big_chances"] = df.big_chance_team
    return o

cur = tw[tw.season_idx == 0].set_index("team_id"); prev = tw[tw.season_idx == 1].set_index("team_id")
dcur, dprev = style_dims(cur), style_dims(prev)
blend = dcur.copy()
common = dcur.index.intersection(dprev.index)
blend.loc[common] = 0.7 * dcur.loc[common] + 0.3 * dprev.loc[common]
style_z = (blend - blend.mean()) / blend.std()
club_style = blend.round(3).add_suffix("_raw").join(style_z.round(2))
club_style.insert(0, "club", club_style.index.map(names))
club_style["squad_value_eur"] = cur.squad_value_team
# Some FotMob tables use a different spelling (e.g. "Brighton & Hove Albion" vs "Brighton and Hove Albion"); we match on team id.
club_style.to_csv(f"{OUT_DIR}/club_style_profiles.csv")
PL_CLUBS = dict(zip(club_style.index, club_style.club))
print("Current PL clubs:", ", ".join(sorted(PL_CLUBS.values())))
club_style[["club"] + list(style_z.columns)].sort_values("possession", ascending=False)

# %% [markdown]
# ### From team style to the player a club wants
# Each style dimension pushes the "ideal player" for each position towards certain stats. For example, a high **possession** team wants
# centre-backs with more accurate passes and line-breaking passes. A high-**pressing** team wants forwards who win the ball in the final third.
# A **direct** team wants accurate long balls. Edit `STYLE_TO_TRAITS` to change the logic.

# %%
STYLE_TO_TRAITS = {
    "possession": {"accurate_pass": 1.0, "lbp_total": 0.8, "won_contest": 0.4, "accurate_long_balls": -0.3, "effective_clearance": -0.6, "outfielder_block": -0.4},
    "directness": {"accurate_long_balls": 1.0, "accurate_pass": -0.5, "effective_clearance": 0.3},
    "crossing": {"total_att_assist": 0.6, "expected_assists": 0.6, "expected_goals": 0.3, "ontarget_scoring_att": 0.2},
    "pressing": {"poss_won_att_3rd": 1.0, "total_tackle": 0.5, "ball_recovery": 0.4, "defensive_contributions": 0.5, "interception": 0.3},
    "defensive_activity": {"total_tackle": 0.6, "interception": 0.6, "outfielder_block": 0.3, "effective_clearance": 0.3},
    "chance_volume": {"expected_goals": 0.7, "total_scoring_att": 0.5, "expected_assists": 0.5, "expected_goalsontarget": 0.4},
    "box_presence": {"expected_goals": 0.5, "won_contest": 0.3, "total_att_assist": 0.3},
    "big_chances": {"big_chance_created": 0.7, "expected_assists": 0.4, "expected_goals": 0.3},
}
BASE_PULL = 0.6   # every club also wants a player who is good at the core stats of the role

def ideal_vector(team_id, pg):
    feats = STYLE_FEATURES[pg]; z = style_z.loc[team_id]
    dw = DOMINANCE_WEIGHTS[pg]
    v = np.array([BASE_PULL * (1.0 if f in dw else 0.3) for f in feats])
    for dim, traits in STYLE_TO_TRAITS.items():
        v += np.array([z[dim] * traits.get(f, 0) * 0.5 for f in feats])
    return v

def player_matrix(df, pg):
    """Player style as centred percentiles in [-1, 1]."""
    return (df[[f"pct_{f}" for f in STYLE_FEATURES[pg]]].values - 50) / 50

def unit(v):
    n = np.linalg.norm(v); return v / n if n else v

# %% [markdown]
# ## 8. Recruitment fingerprint: who did each club actually sign?
# For each PL club's signings since June 2025 (FotMob lists roughly the last year of transfers), we look up their stats from **last season at their old club** (if that league is covered).
# The average style of those signings, per position, is blended into the club's "ideal player" (`FINGERPRINT_WEIGHT`).
# This is also our version of the video's test: **were the signings dominant the season before they joined?**

# %%
ins = transfers[(transfers.kind == "Players in") & transfers.team_id.isin(PL_CLUBS.keys()) & (transfers.date >= "2025-06-01")]
ins = ins.drop_duplicates(["team_id", "player_id"])
# Use LAST season only (the season before they joined), as in the video
prev = aggregate_players(player_long[player_long.season_idx == 1])
prev["league"] = prev.league_id.map(lambda i: LEAGUES[i][0])
prev["pos_group"] = prev.positions.map(pos_group)
prev = prev[prev.pos_group.notna() & (prev.minutes >= MIN_MINUTES)].copy()
for f in ALL_FEATS:
    prev[f"pct_{f}"] = (prev.groupby(["league_id", "pos_group"])[f].rank(pct=True) * 100).fillna(50)
prev["dominance_raw"] = prev.apply(raw_dominance, axis=1)
prev["dom_pct_in_league"] = prev.groupby(["league_id", "pos_group"]).dominance_raw.rank(pct=True) * 100
prev["dominance"] = prev.dominance_raw * prev.league_id.map(league_strength.set_index("league_id").multiplier).fillna(LEAGUE_FLOOR)

sig_rows = []
for _, t in ins.iterrows():
    cand = prev[(prev.player_id == t.player_id) & (prev.stats_team_id != t.team_id)]
    if cand.empty: continue
    r = cand.sort_values("minutes", ascending=False).iloc[0]
    sig_rows.append(dict(club_id=t.team_id, club=PL_CLUBS[t.team_id], player=t["name"], player_id=t.player_id, date=t.date,
                         from_club=t.from_club, stats_league=r.league, pos_group=r.pos_group, minutes=int(r.minutes),
                         dom_pct_in_league=round(r.dom_pct_in_league, 1), dominance=round(r.dominance, 1), fee_eur=t.fee_eur, on_loan=t.on_loan,
                         **{f"pct_{f}": r[f"pct_{f}"] for f in ALL_FEATS}))
signings = pd.DataFrame(sig_rows)
signings[[c for c in signings.columns if not c.startswith("pct_")]].to_csv(f"{OUT_DIR}/signings_validation.csv", index=False)
print(f"{len(signings)} PL signings since June 2025 have pre-move stats in our data")
print(f"Median 'dominance percentile in their old league': {signings.dom_pct_in_league.median():.0f}")
print(f"Share in the top 10% of their old league + position: {(signings.dom_pct_in_league >= 90).mean():.0%}")
signings.groupby("club").agg(n=("player", "size"), median_pct=("dom_pct_in_league", "median"), top10_share=("dom_pct_in_league", lambda s: (s >= 90).mean())).round(2).sort_values("median_pct", ascending=False)

# %%
def club_ideal(team_id, pg):
    v = unit(ideal_vector(team_id, pg))
    s = signings[(signings.club_id == team_id) & (signings.pos_group == pg)] if len(signings) else pd.DataFrame()
    if FINGERPRINT_WEIGHT > 0 and len(s):
        fp = unit(player_matrix(s, pg).mean(axis=0))
        w = FINGERPRINT_WEIGHT * min(len(s), 3) / 3
        v = unit((1 - w) * v + w * fp)
    return v

# %% [markdown]
# ## 9. Squad gaps for every PL club
# For each position group, the "starters" are the players with the most PL minutes this season. A position is a **need** if the starters are
# weak by the model, old, thinly covered, out of contract soon, or injured.

# %%
STARTERS = {"GK": 1, "CB": 2, "FB": 2, "CM": 2, "AM/W": 3, "ST": 1}

def fetch_contract(pid):
    d = get_json(f"https://www.fotmob.com/api/data/playerData?id={int(pid)}")
    try: return pid, (d.get("contractEnd") or {}).get("utcTime", "")[:10] or None
    except Exception: return pid, None

pl_squads = squads[squads.team_id.isin(PL_CLUBS.keys())].copy()
pl_squads["pos_group"] = pl_squads.squad_positions.map(pos_group)
contracts = {}
if FETCH_CONTRACTS:
    path = f"{DATA_DIR}/contracts.csv"
    if os.path.exists(path) and not REFRESH_DATA:
        contracts = pd.read_csv(path).set_index("player_id").contract_end.to_dict()
    todo = [p for p in pl_squads.player_id if p not in contracts]
    if todo:
        with ThreadPoolExecutor(4) as ex: contracts.update(dict(ex.map(fetch_contract, todo)))
        pd.DataFrame(list(contracts.items()), columns=["player_id", "contract_end"]).to_csv(path, index=False)
pl_squads["contract_end"] = pl_squads.player_id.map(contracts)

pl_rows = players[players.league_id == 47].set_index("player_id")
pl_squads["pl_minutes_this_season"] = pl_squads.player_id.map(pl_rows.minutes_this_season).fillna(0)
dom_map = pool.set_index("player_id").dominance
pl_squads["dominance"] = pl_squads.player_id.map(dom_map)
soon = (pd.Timestamp.today() + pd.DateOffset(months=19)).strftime("%Y-%m-%d")   # contract ends by the summer after next

need_rows = []
for tid, club in PL_CLUBS.items():
    s = pl_squads[pl_squads.team_id == tid]
    for pg, n in STARTERS.items():
        g = s[s.pos_group == pg].sort_values("pl_minutes_this_season", ascending=False)
        st = g.head(n)
        quality = st.dominance.fillna(40).mean() if len(st) else 0
        age_risk = (st.age >= 30).mean() if len(st) else 1
        depth_short = max(0, 2 * n - (g.age < 34).sum()) / (2 * n)
        contract_risk = st.contract_end.fillna("9999").lt(soon).mean() if len(st) else 0
        injury = st.injured.mean() if len(st) else 0
        score = 0.55 * (100 - quality) + 20 * age_risk + 15 * depth_short + 10 * contract_risk + 5 * injury
        need_rows.append(dict(club_id=tid, club=club, pos_group=pg, need_score=round(score, 1), starter_quality=round(quality, 1),
                              starters=", ".join(f"{r['name']} ({int(r.age) if pd.notna(r.age) else '?'})" for _, r in st.iterrows()),
                              starters_avg_age=round(st.age.mean(), 1) if len(st) else None, squad_count=len(g),
                              age_risk=round(age_risk, 2), depth_shortfall=round(depth_short, 2), contract_risk=round(contract_risk, 2),
                              injured_starters=int(st.injured.sum()) if len(st) else 0))
needs = pd.DataFrame(need_rows).sort_values(["club", "need_score"], ascending=[True, False])
if not INCLUDE_GK_IN_NEEDS:
    needs = needs[needs.pos_group != "GK"]
needs["need_rank"] = needs.groupby("club").cumcount() + 1
needs.to_csv(f"{OUT_DIR}/club_needs.csv", index=False)
needs[needs.need_rank <= NEEDS_PER_CLUB][["club", "pos_group", "need_score", "starter_quality", "starters"]]

# %% [markdown]
# ## 10. Shortlists: weighted dominance + style fit
# **Score = `W_DOMINANCE` × dominance + `W_FIT` × style fit**, where style fit is the cosine similarity (scaled 0–100) between the player's stat shape
# and the club's ideal player for that position. Filters: age ≤ `MAX_AGE`, not already at the club, not at the clubs in `EXCLUDE_CLUBS`,
# and (optionally) market value ≤ `BUDGET_SHARE` × the club's squad value.

# %%
excl_ids = set(squads[squads.team_name.isin(EXCLUDE_CLUBS)].team_id)
missing = [c for c in EXCLUDE_CLUBS if c not in set(squads.team_name)]
if missing: print("Note: these EXCLUDE_CLUBS names were not found in the data:", missing)

def reason(r, pg, ideal):
    feats = STYLE_FEATURES[pg]
    contrib = sorted(zip(feats, (np.array([r[f"pct_{f}"] for f in feats]) - 50) / 50 * ideal), key=lambda x: -x[1])[:2]
    def fmt(f):
        unit_ = "%" if f == "save_pct" else "/90"
        return f"{LABELS[f]} {r[f]:.2f}{unit_} ({ordinal(r[f'pct_{f}'])} pct)"
    bits = [fmt(f) for f, _ in contrib if pd.notna(r[f])]
    return f"{top_share(r.dom_pct_in_league)} of {r.league} {pg}s by dominance; style match: " + ", ".join(bits)

def ordinal(x):
    n = int(round(x)); suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"

def top_share(pct):
    return f"Top {max(1, int(math.ceil(100 - pct)))}%"

def shortlist(team_id, pg, n=TOP_N):
    club = PL_CLUBS[team_id]; ideal = club_ideal(team_id, pg)
    c = pool[(pool.pos_group == pg) & (pool.age <= MAX_AGE) & (pool.current_team_id != team_id) & ~pool.current_team_id.isin(excl_ids)].copy()
    if USE_BUDGET_FILTER and pd.notna(club_style.loc[team_id, "squad_value_eur"]):
        cap = BUDGET_SHARE * club_style.loc[team_id, "squad_value_eur"]
        c = c[c.market_value_eur.isna() | (c.market_value_eur <= cap)]
    M = player_matrix(c, pg)
    norms = np.linalg.norm(M, axis=1); norms[norms == 0] = 1
    c["style_fit"] = ((M @ ideal / norms + 1) * 50).round(1)
    c["score"] = (W_DOMINANCE * c.dominance + W_FIT * c.style_fit).round(1)
    c = c.sort_values(["score", "dominance"], ascending=False, kind="mergesort").head(n).copy()  # ties: higher dominance first
    c["why"] = [reason(r, pg, ideal) for _, r in c.iterrows()]
    c.insert(0, "for_club", club); c.insert(1, "need_position", pg)
    return c

def nice(df):
    df = df.assign(current_league=df.current_team_id.map(team_league).map(lambda i: LEAGUES.get(i, ("?",))[0] if pd.notna(i) else "?"))
    out = df[["for_club", "need_position", "player", "current_team", "current_league", "league", "age", "minutes", "market_value_eur",
              "dominance", "dom_pct_in_league", "style_fit", "score", "why"]].copy()
    out["market_value_eur"] = (out.market_value_eur / 1e6).round(1)
    return out.rename(columns={"market_value_eur": "value_€m", "league": "stats_league"})

all_lists = []
for tid, club in PL_CLUBS.items():
    for pg in needs[(needs.club_id == tid) & (needs.need_rank <= NEEDS_PER_CLUB)].pos_group:
        all_lists.append(shortlist(tid, pg))
short = pd.concat(all_lists)
if FETCH_CONTRACTS:
    todo = [p for p in short.player_id.unique() if p not in contracts]
    with ThreadPoolExecutor(4) as ex: contracts.update(dict(ex.map(fetch_contract, todo)))
    pd.DataFrame(list(contracts.items()), columns=["player_id", "contract_end"]).to_csv(f"{DATA_DIR}/contracts.csv", index=False)
final = nice(short); final.insert(9, "contract_end", short.player_id.map(contracts).values)
final.to_csv(f"{OUT_DIR}/shortlists_all_clubs.csv", index=False)
print(f"Saved {len(final)} rows for {final.for_club.nunique()} clubs -> {OUT_DIR}/shortlists_all_clubs.csv")
final.head(10)

# %% [markdown]
# ### Look at one club / position
# Change `CLUB_TO_INSPECT` and `POSITION_TO_INSPECT` in the settings cell, then run this cell.

# %%
def club_id(name):
    m = [k for k, v in PL_CLUBS.items() if name.lower() in v.lower()]
    if not m: raise ValueError(f"'{name}' not found. Options: {sorted(PL_CLUBS.values())}")
    return m[0]
tid = club_id(CLUB_TO_INSPECT)
pg = POSITION_TO_INSPECT or needs[(needs.club_id == tid)].sort_values("need_score", ascending=False).pos_group.iloc[0]
print(PL_CLUBS[tid], "| position:", pg)
print(needs[needs.club_id == tid][["pos_group", "need_score", "starter_quality", "starters"]].to_string(index=False))
nice(shortlist(tid, pg, n=10))

# %% [markdown]
# ## 11. Player types (k-means clustering)
# Like the video: group players at each position into types by their style stats. Each cluster is named after the stats it is highest in.

# %%
cl_rows = []
for pg, feats in STYLE_FEATURES.items():
    sub = pool[pool.pos_group == pg]
    if len(sub) < 30: continue
    X = StandardScaler().fit_transform(sub[[f"pct_{f}" for f in feats]])
    k = 4 if pg == "GK" else 5
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    cent = pd.DataFrame(km.cluster_centers_, columns=feats)
    names_k = {i: f"{pg}: high " + " + ".join(LABELS[f] for f in cent.loc[i].sort_values(ascending=False).index[:2]) for i in range(k)}
    cl_rows.append(sub[["player_id", "player", "current_team", "league", "pos_group", "age", "dominance"]].assign(cluster=[names_k[i] for i in km.labels_]))
clusters = pd.concat(cl_rows); clusters.to_csv(f"{OUT_DIR}/player_clusters.csv", index=False)
clusters.groupby(["pos_group", "cluster"]).size().rename("players").to_frame()

# %% [markdown]
# ## 12. Charts and sample club summaries (Arsenal, Manchester United, Brighton)

# %%
plt.rcParams.update({"figure.facecolor": "white", "font.size": 10})
def scatter_chart(tid, pg, fname):
    ideal = club_ideal(tid, pg)
    c = pool[(pool.pos_group == pg) & (pool.age <= MAX_AGE) & (pool.current_team_id != tid) & ~pool.current_team_id.isin(excl_ids)].copy()
    M = player_matrix(c, pg); norms = np.linalg.norm(M, axis=1); norms[norms == 0] = 1
    c["style_fit"] = (M @ ideal / norms + 1) * 50
    top = shortlist(tid, pg, n=TOP_N)
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.scatter(c.dominance, c.style_fit, s=10, alpha=0.25, color="grey", label=f"All {pg}s aged ≤{MAX_AGE} ({len(c)})")
    ax.scatter(top.dominance, top.style_fit, s=160, color="crimson", label="Shortlist", zorder=3)
    key = []
    for k, (_, r) in enumerate(top.iterrows(), 1):   # number the dots, list names in a box (no overlapping labels)
        ax.annotate(str(k), (r.dominance, r.style_fit), ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        key.append(f"{k}. {r.player} ({r.current_team}, {int(r.age)})")
    ax.text(0.02, 0.97, "\n".join(key), transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="crimson", alpha=0.9))
    ax.set_xlabel("Dominance (league-adjusted, 0–100)"); ax.set_ylabel(f"Style fit with {PL_CLUBS[tid]} (0–100)")
    ax.set_title(f"{PL_CLUBS[tid]}: {pg} targets, dominance vs style fit"); ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(fname, dpi=150); plt.close(fig)

def radar_chart(tid, pg, fname):
    top = shortlist(tid, pg, n=3); feats = STYLE_FEATURES[pg]
    ang = np.linspace(0, 2 * np.pi, len(feats), endpoint=False).tolist(); ang += ang[:1]
    fig, ax = plt.subplots(figsize=(7.5, 7.5), subplot_kw=dict(polar=True))
    ideal = club_ideal(tid, pg); iv = list(np.clip(50 + 50 * ideal / np.abs(ideal).max(), 0, 100)); iv += iv[:1]
    ax.plot(ang, iv, "k--", lw=1.5, label=f"{PL_CLUBS[tid]} ideal (shape)")
    for (_, r), col in zip(top.iterrows(), ["crimson", "royalblue", "darkorange"]):
        v = [r[f"pct_{f}"] for f in feats]; v += v[:1]
        ax.plot(ang, v, color=col, lw=2, label=f"{r.player} ({r.current_team})"); ax.fill(ang, v, color=col, alpha=0.08)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels([LABELS[f] for f in feats], fontsize=8.5); ax.set_ylim(0, 100)
    ax.set_title(f"{PL_CLUBS[tid]}: top {pg} targets\n(percentile in own league)", pad=22)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.12), fontsize=8.5)
    fig.tight_layout(); fig.savefig(fname, dpi=150, bbox_inches="tight"); plt.close(fig)

SAMPLE_CLUBS = ["Arsenal", "Manchester United", "Brighton"]
md = ["# Sample club shortlists\n", f"Settings: W_DOMINANCE={W_DOMINANCE}, W_FIT={W_FIT}, MAX_AGE={MAX_AGE}, MIN_MINUTES={MIN_MINUTES}. "
      f"Data: FotMob, {seasons.season.iloc[0]} + previous season.\n"]
for name in SAMPLE_CLUBS:
    tid = club_id(name); club = PL_CLUBS[tid]; slug = re.sub(r"\W+", "_", club.lower()).strip("_")
    top_needs = needs[(needs.club_id == tid) & (needs.need_rank <= NEEDS_PER_CLUB)]
    md.append(f"\n## {club}\n")
    st = club_style.loc[tid]
    md.append("Style (z-score vs PL): " + ", ".join(f"{d} {st[d]:+.1f}" for d in style_z.columns) + "\n")
    for _, nrow in top_needs.iterrows():
        pg = nrow.pos_group
        md.append(f"\n**Need: {pg}** (need score {nrow.need_score}; current starters: {nrow.starters}; starter quality {nrow.starter_quality})\n")
        sl = final[(final.for_club == club) & (final.need_position == pg)]
        md.append("\n| # | Player | Club now | League (stats) | Age | Value €m | Dominance | Fit | Why |\n|---|---|---|---|---|---|---|---|---|")
        for i, (_, r) in enumerate(sl.iterrows(), 1):
            md.append(f"| {i} | {r.player} | {r.current_team} | {r.stats_league} | {int(r.age)} | {r['value_€m']} | {r.dominance} | {r.style_fit} | {r.why} |")
        md.append("")
    pg1 = top_needs.pos_group.iloc[0]
    scatter_chart(tid, pg1, f"{CHART_DIR}/{slug}_scatter_{pg1.replace('/', '')}.png")
    radar_chart(tid, pg1, f"{CHART_DIR}/{slug}_radar_{pg1.replace('/', '')}.png")
    s = signings[signings.club_id == tid]
    if len(s):
        md.append(f"\nRecent {club} signings with pre-move data: " + "; ".join(f"{r.player} (from {r.from_club}: {ordinal(r.dom_pct_in_league)} percentile in {r.stats_league})" for _, r in s.iterrows()) + "\n")
open(f"{OUT_DIR}/sample_clubs_summary.md", "w").write("\n".join(md))
print("\n".join(md))
print("Charts:", sorted(os.listdir(CHART_DIR)))

# %% [markdown]
# ## 13. Save everything
# `outputs/` now has: `shortlists_all_clubs.csv`, `club_needs.csv`, `club_style_profiles.csv`, `league_strength.csv`, `player_scores.csv`,
# `player_clusters.csv`, `signings_validation.csv`, `sample_clubs_summary.md` and charts. In Colab, the cell below zips them for download.

# %%
keep = ["player_id", "player", "current_team", "league", "pos_group", "age", "minutes", "market_value_eur", "dominance_raw",
        "league_multiplier", "dominance", "dom_pct_in_league"] + [f for f in ALL_FEATS]
pool[keep].sort_values("dominance", ascending=False).round(3).to_csv(f"{OUT_DIR}/player_scores.csv", index=False)
try:
    from google.colab import files  # only works inside Colab
    import shutil; shutil.make_archive("pl_recruitment_outputs", "zip", OUT_DIR); files.download("pl_recruitment_outputs.zip")
except ImportError:
    print("Not in Colab: files are in", os.path.abspath(OUT_DIR))
