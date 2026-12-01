"""Turn a fresh FotMob download into the JSON object embedded in index.html.

The model itself lives in model/notebook_source.py (the same code the original
notebook runs). This file only reshapes that result into the site's data format.
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "scripts" / "model"
BUILD = ROOT / "build"
SCRIPTS = ROOT / "scripts"
TOP5 = [47, 87, 55, 54, 53]
POS = ["GK", "CB", "FB", "CM", "AM/W", "ST"]
# FotMob's transfer list only goes back about a year. Anything older than this
# is dropped so the "recent signings" fingerprint matches the original site.
SIGNINGS_SINCE = "2025-06-01"


def fail(msg):
    raise SystemExit(f"refusing to publish: {msg}")


def snapshot_date():
    """Calendar date in the UK, which is the date a 05:00 UTC run belongs to."""
    now = datetime.now(ZoneInfo("Europe/London"))
    return now.strftime("%-d %b %Y"), pd.Timestamp(now.date())


def load_model():
    os.environ["SCOUT_REFRESH"] = "1"
    os.environ.setdefault("MPLBACKEND", "Agg")
    src = (MODEL / "notebook_source.py").read_text()
    cut = src.find("# %% [markdown]\n# ### Look at one club / position")
    if cut < 0:
        fail("model source is missing the cut marker; refusing to run a partial model")
    # The cells after the cut draw sample-club charts. The site does not use them,
    # and a renamed sample club must not block the daily publish.
    src = src[:cut]
    src = src.replace(
        "source_status = {k: status(v) for k, v in SOURCES.items()}",
        "source_status = {}",
    )
    ns = {"__name__": "scout_model"}
    prev = os.getcwd()
    os.chdir(MODEL)
    print("Running the model (download, then scores)...", flush=True)
    try:
        exec(compile(src, str(MODEL / "notebook_source.py"), "exec"), ns)
    finally:
        os.chdir(prev)
    return ns


def require(ns, name):
    if name not in ns:
        fail(f"model did not define {name}")
    return ns[name]


def r(x, n=1):
    return None if x is None or pd.isna(x) else round(float(x), n)


def build():
    """Download fresh data and return (site_json, club_meta_or_None)."""
    os.environ["SCOUT_REFRESH"] = "1"
    generated, as_of = snapshot_date()
    print(f"Snapshot date {generated}", flush=True)
    ns = load_model()
    stats = require(ns, "FETCH_STATS")
    print("FotMob requests so far:", dict(stats), flush=True)
    if stats.get("403", 0) >= 12:
        fail(f"FotMob returned {stats['403']} blocked responses")

    pool = require(ns, "pool")
    players = require(ns, "players")
    squads = require(ns, "squads")
    transfers = require(ns, "transfers")
    prev = require(ns, "prev")
    seasons = require(ns, "seasons")
    if seasons.league_id.nunique() < 20:
        fail(f"only {seasons.league_id.nunique()} leagues downloaded (expected at least 20)")
    if len(pool) < 7000:
        fail(f"only {len(pool)} players with enough minutes (expected at least 7000)")
    long = require(ns, "player_long")
    if len(long) < 250000 or long.stat.nunique() < 20:
        fail(f"player stat table looks thin ({len(long)} rows, {long.stat.nunique()} stats)")

    SF = require(ns, "STYLE_FEATURES")
    DW = require(ns, "DOMINANCE_WEIGHTS")
    LABELS = require(ns, "LABELS")
    LEAGUES = require(ns, "LEAGUES")
    STT = require(ns, "STYLE_TO_TRAITS")
    BASE_PULL = require(ns, "BASE_PULL")
    unit = require(ns, "unit")
    player_matrix = require(ns, "player_matrix")
    get_json = require(ns, "get_json")
    fetch_contract = require(ns, "fetch_contract")
    pos_group = require(ns, "pos_group")
    STARTERS = require(ns, "STARTERS")
    FPW = require(ns, "FINGERPRINT_WEIGHT")
    team_league = require(ns, "team_league")
    league_strength = require(ns, "league_strength")
    TEAM_STATS = require(ns, "TEAM_STATS")
    style_dims = require(ns, "style_dims")
    contracts = dict(require(ns, "contracts"))
    PL_ideal = require(ns, "club_ideal")
    PL_CLUBS = require(ns, "PL_CLUBS")
    if len(PL_CLUBS) < 18:
        fail(f"only {len(PL_CLUBS)} Premier League clubs in the model")

    LNAME = {i: LEAGUES[i][0] for i in TOP5}
    tl = _team_stats(get_json, seasons, TEAM_STATS)

    clubs_meta, style_z_all, style_raw_all, league_avg = _club_styles(tl, LNAME, style_dims, r)
    print(len(clubs_meta), "clubs", flush=True)
    if len(clubs_meta) < 90:
        fail(f"only {len(clubs_meta)} top-5 clubs (expected at least 90)")
    for name in LNAME.values():
        n = sum(1 for c in clubs_meta if LNAME[c["lid"]] == name)
        if n < 16:
            fail(f"{name} has {n} clubs (expected at least 16)")
    CLUB_IDS = {c["id"] for c in clubs_meta}

    sig = _signings(transfers, prev, CLUB_IDS, player_matrix)
    if len(sig) < 200:
        fail(f"only {len(sig)} recent signings matched to stats (expected at least 200)")

    def ideal(tid, pg):
        feats = SF[pg]
        z = style_z_all[tid]
        dw = DW[pg]
        v = np.array([BASE_PULL * (1.0 if f in dw else 0.3) for f in feats])
        for dim, traits in STT.items():
            v += np.array([z[dim] * traits.get(f, 0) * 0.5 for f in feats])
        v = unit(v)
        s = sig[(sig.club_id == tid) & (sig.pos == pg)] if len(sig) else []
        if FPW > 0 and len(s):
            fp = unit(np.mean(np.stack(s.vec.values), axis=0))
            w = FPW * min(len(s), 3) / 3
            v = unit((1 - w) * v + w * fp)
        return v

    mx = max(np.abs(ideal(t, p) - PL_ideal(t, p)).max() for t in PL_CLUBS for p in POS)
    print("PL ideal max diff vs model:", float(mx), flush=True)
    if mx > 0.01:
        fail(f"Premier League style profiles disagree with the model (max diff {mx})")

    sq = squads[squads.team_id.isin(CLUB_IDS)].copy()
    _fill_contracts(sq, contracts, fetch_contract)
    have = sum(1 for p in sq.player_id if isinstance(contracts.get(p), str) and contracts.get(p))
    if len(sq) < 1800 or have / len(sq) < 0.60:
        fail(f"contract data looks thin ({have} dates for {len(sq)} squad players)")

    needs_all = _needs(clubs_meta, sq, players, pool, league_strength, LNAME, pos_group, STARTERS, contracts, as_of, r)

    meta_path = BUILD / "club_meta.json"
    meta = json.loads(meta_path.read_text())
    meta_out = _club_colours(clubs_meta, meta, get_json)

    sys.path.insert(0, str(SCRIPTS))
    import rankings as RK

    teams, tidx = [], {}

    def team_i(tid, name):
        tid = int(tid)
        if tid not in tidx:
            tidx[tid] = len(teams)
            lg = team_league.get(tid)
            teams.append([tid, name, LEAGUES[int(lg)][0] if pd.notna(lg) and int(lg) in LEAGUES else ""])
        return tidx[tid]

    for c in clubs_meta:
        team_i(c["id"], c["name"])
    mult = league_strength.set_index("league").multiplier
    missing = [LEAGUES[i][0] for i in LEAGUES if LEAGUES[i][0] not in mult.index or pd.isna(mult[LEAGUES[i][0]])]
    if missing:
        fail(f"no strength multiplier for {missing}")
    leagues = sorted({LEAGUES[i][0] for i in LEAGUES}, key=lambda n: -float(mult[n]))
    league_mult = {n: r(float(mult[n]), 3) for n in leagues}
    if league_mult.get("Premier League") != 1 or any(v is None or not 0.55 <= v <= 1 for v in league_mult.values()):
        fail(f"league multipliers are not on the 0.55–1 scale with the Premier League at 1: {league_mult}")
    lidx = {n: i for i, n in enumerate(leagues)}
    ALLF = require(ns, "ALL_FEATS")
    R, R0, CUR = RK.build(ns, pool, ALLF)
    R = R.set_index("player_id")
    R0 = R0.set_index("player_id")
    if len(R) < 6000:
        fail(f"only {len(R)} ranked players (expected at least 6000)")
    if len(R0) < 200:
        fail(f"only {len(R0)} players ranked on this season (expected at least 200)")

    plist = []
    for _, p in pool.iterrows():
        pg = p.pos_group
        feats = SF[pg]
        ct = contracts.get(p.player_id)
        rk = _rank_row(R, p.player_id, r, RK) if p.player_id in R.index else None
        rk0 = _rank_row(R0, p.player_id, r, RK) if p.player_id in R0.index else None
        s0 = None
        if p.player_id in CUR.index:
            q = CUR.loc[p.player_id]
            s0 = [int(q.minutes), lidx[LEAGUES[int(q.league_id)][0]],
                  [r(q[f"p_{f}"], 0) for f in ALLF], [r(q[f], 2) for f in ALLF]]
        plist.append([
            int(p.player_id), p.player, team_i(p.current_team_id, p.current_team), lidx[p.league],
            None if pd.isna(p.age) else int(p.age),
            r(p.market_value_eur / 1e6 if pd.notna(p.market_value_eur) else None),
            int(p.minutes), POS.index(pg), r(p.dominance), r(p.dom_pct_in_league),
            [r(p[f"pct_{f}"], 3) for f in feats], [r(p[f"pct_{f}"], 0) for f in ALLF], [r(p[f], 2) for f in ALLF],
            ct if isinstance(ct, str) else None, rk, rk0, s0,
        ])

    Rs = R.groupby("fpos").S.agg(["mean", "std"])
    Rs0 = R0.groupby("fpos").S.agg(["mean", "std"])
    rank_meta = dict(
        fine=RK.FINE, weights=RK.RANK_W, recency=RK.RECENCY, seasonMin=RK.SEASON_MIN,
        K=RK.K_SHRINK, minTotal=RK.MIN_TOTAL,
        sMean={k: r(v, 3) for k, v in Rs["mean"].items()},
        sSd={k: r(v, 3) for k, v in Rs["std"].items()}, n=int(len(R)),
        sMean0={k: r(v, 3) for k, v in Rs0["mean"].items()},
        sSd0={k: r(v, 3) for k, v in Rs0["std"].items()}, n0=int(len(R0)),
        minThis=RK.MIN_THIS_SEASON,
    )
    GLOBAL = require(ns, "EXCLUDE_CLUBS")
    GIANTS = {
        "Premier League": [],
        "LaLiga": ["Atlético Madrid"],
        "Serie A": ["Internazionale", "Inter", "Juventus", "Milan", "Napoli"],
        "Bundesliga": ["Borussia Dortmund", "Bayer Leverkusen"],
        "Ligue 1": [],
    }
    name2ids = squads.groupby("team_name").team_id.apply(lambda s: set(int(x) for x in s)).to_dict()
    for c in clubs_meta:
        name2ids.setdefault(c["name"], set()).add(c["id"])

    def ids_for(names):
        return sorted({tidx[i] for n in names for i in name2ids.get(n, set()) if i in tidx})

    excl = {ln: ids_for(GLOBAL + GIANTS[ln]) for ln in GIANTS}
    clubs = []
    for c in sorted(clubs_meta, key=lambda c: c["name"]):
        tid = c["id"]
        m = meta.get(str(tid), {})
        ln = LNAME[c["lid"]]
        z, raw = style_z_all[tid], style_raw_all[tid]
        s = sig[sig.club_id == tid] if len(sig) else []
        clubs.append(dict(
            id=tid, name=c["name"], league=ln, short=m.get("short") or c["name"],
            color=(m.get("colors") or {}).get("darkMode", "#888"),
            squadValue=r(c["sv"] / 1e6, 0), budget=r(0.15 * c["sv"] / 1e6, 1),
            style={d: [r(z[d], 2), r(raw[d], 3)] for d in z.index},
            ideals={pg: [r(x, 6) for x in ideal(tid, pg)] for pg in POS},
            needs=needs_all[tid],
            signings=[dict(name=x["name"], frm=x.frm, league=x.league, pos=x.pos, pct=r(x.pct), date=x.date)
                      for _, x in s.iterrows()] if len(s) else [],
        ))
    pl_sig = sig[sig.club_id.isin(PL_CLUBS.keys())]
    if len(pl_sig) < 40:
        fail(f"only {len(pl_sig)} Premier League signings matched to stats (expected at least 40)")
    top10 = (pl_sig.pct >= 90).mean() * 100
    prev_name = seasons[seasons.season_idx == 1].season.iloc[0]
    cur_name = seasons[seasons.season_idx == 0].season.iloc[0]
    data = dict(
        generated=generated,
        season=f"{prev_name} + {cur_name}",
        pos=POS,
        feats={pg: SF[pg] for pg in POS},
        extra={pg: [f for f in DW[pg] if f not in SF[pg]] for pg in POS},
        allFeats=ALLF,
        rank=rank_meta,
        labels=LABELS,
        leagues=leagues,
        leagueMult=league_mult,
        top5=[LNAME[i] for i in TOP5],
        styleAvg=league_avg,
        teams=teams,
        excl=excl,
        globalElite=GLOBAL,
        giants=GIANTS,
        clubs=clubs,
        players=plist,
        plSignTop10=r(top10, 0),
        nSignings=int(len(pl_sig)),
    )
    # Invalid numbers must stop the publish, not become NaN in the page.
    json.dumps(data, ensure_ascii=False, allow_nan=False)
    print(f"players {len(plist)} clubs {len(clubs)} teams {len(teams)} "
          f"ranked {len(R)} this-season {len(R0)}", flush=True)
    return data, meta_out


def _team_stats(get_json, seasons, TEAM_STATS):
    """Team stat tables for the top 5 leagues. Premier League numbers come from the model."""
    path = MODEL / "data" / "top5_team_stats.csv"

    def job(a):
        row, stat = a
        d = get_json(f"https://data.fotmob.com/{row['base']}{stat}.json")
        if not d:
            return []
        t = d["TopLists"][0]
        pm = "per match" in (t.get("Title") or "").lower() or stat == "possession_percentage_team"
        out = []
        for x in t["StatList"]:
            v = x["StatValue"]
            if not pm and stat != "squad_value_team" and x.get("MatchesPlayed"):
                v = v / x["MatchesPlayed"]
            out.append(dict(league_id=row["league_id"], season_idx=row["season_idx"],
                            team_id=x["TeamId"], team=x["ParticipantName"], stat=stat, value=v))
        return out

    jobs = [(rw, s) for _, rw in seasons[seasons.league_id.isin(TOP5)].iterrows() for s in TEAM_STATS]
    print(f"Downloading {len(jobs)} team stat tables...", flush=True)
    with ThreadPoolExecutor(4) as ex:
        tl = pd.DataFrame([x for res in ex.map(job, jobs) for x in res])
    if tl.empty or tl.league_id.nunique() < 5:
        fail("team stat download did not cover all five leagues")
    path.parent.mkdir(parents=True, exist_ok=True)
    tl.to_csv(path, index=False)
    pl_path = MODEL / "data" / "pl_team_stats.csv"
    if not pl_path.exists():
        fail("Premier League team stats were not downloaded")
    plts = pd.read_csv(pl_path).assign(league_id=47)
    # Same Premier League snapshot the model just used, so club ideals stay consistent.
    tl = pd.concat([tl[tl.league_id != 47], plts[tl.columns]], ignore_index=True)
    return tl


def _club_styles(tl, LNAME, style_dims, r):
    clubs_meta = []
    style_z_all, style_raw_all, league_avg = {}, {}, {}
    for lid in TOP5:
        t = tl[tl.league_id == lid]
        w = t.pivot_table(index=["team_id", "season_idx"], columns="stat", values="value").reset_index()
        cur = w[w.season_idx == 0].set_index("team_id")
        pv = w[w.season_idx == 1].set_index("team_id")
        if "squad_value_team" not in cur.columns or len(cur) < 16:
            fail(f"{LNAME[lid]} team stats are missing columns or clubs")
        dc, dp = style_dims(cur), style_dims(pv)
        bl = dc.copy()
        cm = dc.index.intersection(dp.index)
        bl.loc[cm] = 0.7 * dc.loc[cm] + 0.3 * dp.loc[cm]
        z = (bl - bl.mean()) / bl.std()
        league_avg[LNAME[lid]] = {d: r(bl[d].mean(), 3) for d in bl.columns}
        nm = t[t.season_idx == 0].drop_duplicates("team_id").set_index("team_id").team
        for tid in bl.index:
            style_z_all[tid] = z.loc[tid]
            style_raw_all[tid] = bl.loc[tid]
            clubs_meta.append(dict(id=int(tid), name=nm[tid], lid=lid, sv=cur.loc[tid, "squad_value_team"]))
    return clubs_meta, style_z_all, style_raw_all, league_avg


def _signings(transfers, prev, club_ids, player_matrix):
    ins = transfers[(transfers.kind == "Players in") & transfers.team_id.isin(club_ids) & (transfers.date >= SIGNINGS_SINCE)]
    ins = ins.drop_duplicates(["team_id", "player_id"])
    sig = []
    for _, t in ins.iterrows():
        c = prev[(prev.player_id == t.player_id) & (prev.stats_team_id != t.team_id)]
        if c.empty:
            continue
        rr = c.sort_values("minutes", ascending=False).iloc[0]
        sig.append(dict(
            club_id=int(t.team_id), name=t["name"], frm=t.from_club, league=rr.league,
            pos=rr.pos_group, pct=rr.dom_pct_in_league, date=t.date,
            vec=player_matrix(pd.DataFrame([rr]), rr.pos_group)[0],
        ))
    return pd.DataFrame(sig)


def _fill_contracts(sq, contracts, fetch_contract):
    todo = [p for p in sq.player_id if p not in contracts]
    print(f"contract lookups: {len(todo)}", flush=True)
    if not todo:
        return
    done = {"n": 0}

    def one(pid):
        item = fetch_contract(pid)
        done["n"] += 1
        if done["n"] % 250 == 0 or done["n"] == len(todo):
            print(f"  contracts {done['n']}/{len(todo)}", flush=True)
        return item

    with ThreadPoolExecutor(4) as ex:
        contracts.update(dict(ex.map(one, todo)))
    out = MODEL / "data" / "contracts.csv"
    pd.DataFrame(list(contracts.items()), columns=["player_id", "contract_end"]).to_csv(out, index=False)


def _needs(clubs_meta, sq, players, pool, league_strength, LNAME, pos_group, STARTERS, contracts, as_of, r):
    sq = sq.copy()
    sq["pos_group"] = sq.squad_positions.map(pos_group)
    mins = players.set_index(["player_id", "league_id"]).minutes_this_season
    pdom = pool.set_index("player_id").dominance
    mult = league_strength.set_index("league").multiplier
    soon = (as_of + pd.DateOffset(months=19)).strftime("%Y-%m-%d")
    needs_all = {}
    for c in clubs_meta:
        tid, lid = c["id"], c["lid"]
        m = float(mult[LNAME[lid]])
        s = sq[sq.team_id == tid].copy()
        s["mins"] = [mins.get((p, lid), 0) for p in s.player_id]
        s["dom"] = s.player_id.map(pdom) / m
        s["dom"] = s["dom"].clip(upper=100)
        s["contract"] = s.player_id.map(contracts)
        rows = []
        for pg, n in STARTERS.items():
            if pg == "GK":
                continue
            gg = s[s.pos_group == pg].sort_values("mins", ascending=False)
            st = gg.head(n)
            q = st.dom.fillna(40).mean() if len(st) else 0
            ar = (st.age >= 30).mean() if len(st) else 1
            ds = max(0, 2 * n - (gg.age < 34).sum()) / (2 * n)
            cr = st.contract.apply(lambda x: x if isinstance(x, str) else "9999").lt(soon).mean() if len(st) else 0
            inj = st.injured.mean() if len(st) else 0
            sc = 0.55 * (100 - q) + 20 * ar + 15 * ds + 10 * cr + 5 * inj
            rows.append(dict(
                pos=pg, score=r(sc), quality=r(q), count=int(len(gg)), age_risk=r(ar, 2),
                starters=[dict(
                    name=x["name"], age=None if pd.isna(x.age) else int(x.age), dom=r(x.dom),
                    contract=x.contract if isinstance(x.contract, str) else None, injured=bool(x.injured),
                ) for _, x in st.iterrows()],
            ))
        rows.sort(key=lambda d: -d["score"])
        for i, d in enumerate(rows):
            d["rank"] = i + 1
        needs_all[tid] = rows
    return needs_all


def _club_colours(clubs_meta, meta, get_json):
    """Return an updated colour table when a new club has appeared, else None."""
    miss = [c["id"] for c in clubs_meta if str(c["id"]) not in meta]
    if not miss:
        return None

    def fm(tid):
        d = get_json(f"https://www.fotmob.com/api/data/teams?id={tid}")
        try:
            return str(tid), {"short": d["details"].get("shortName"), "colors": d["details"].get("teamColors")}
        except Exception:
            return str(tid), {}

    print(f"looking up colours for {len(miss)} new clubs", flush=True)
    with ThreadPoolExecutor(4) as ex:
        meta.update(dict(ex.map(fm, miss)))
    return meta


def _rank_row(frame, pid, r, RK):
    q = frame.loc[pid]
    return [
        RK.FINE.index(q.fpos), r(q.rating), int(q["rank"]), int(q.pos_rank),
        r(q.C), r(q.L, 3), r(q.rel, 3), r(q.S, 2), r(q.mu, 2),
        int(q.M), int(q.m0), int(q.m1), q.pcts, int(q.Mrel),
    ]
