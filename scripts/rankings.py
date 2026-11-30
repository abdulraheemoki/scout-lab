"""Stats-based player rankings (imported by export_v2 with the notebook namespace)."""
import numpy as np, pandas as pd
FINE = ["GK", "CB", "FB", "DM", "CM", "AM", "W", "ST"]
RANK_W = {
    "GK": {"goals_prevented": 3, "save_pct": 2, "clean_sheets": 1, "rating": 2},
    "CB": {"defensive_contributions": 1, "interception": 0.5, "effective_clearance": 0.5, "outfielder_block": 0.5, "ball_recovery": 0.5,
           "accurate_pass": 1, "lbp_total": 1, "rating": 2},
    "FB": {"defensive_contributions": 1, "total_tackle": 0.5, "interception": 0.5, "expected_assists": 1, "total_att_assist": 1,
           "accurate_pass": 0.5, "lbp_total": 0.5, "won_contest": 0.5, "rating": 2},
    "DM": {"defensive_contributions": 1.5, "interception": 1, "total_tackle": 1, "ball_recovery": 1, "accurate_pass": 1, "lbp_total": 1, "rating": 2},
    "CM": {"accurate_pass": 1, "lbp_total": 1, "expected_assists": 1, "total_att_assist": 1, "defensive_contributions": 0.75,
           "ball_recovery": 0.5, "won_contest": 0.5, "expected_goals": 0.5, "rating": 2},
    "AM": {"expected_assists": 2, "total_att_assist": 1.5, "big_chance_created": 1, "expected_goals": 1, "goals": 1, "won_contest": 0.75,
           "lbp_total": 0.5, "rating": 2},
    "W": {"goals": 1, "expected_goals": 1.5, "expected_assists": 1.5, "total_att_assist": 1, "big_chance_created": 1, "won_contest": 1.25,
          "poss_won_att_3rd": 0.5, "rating": 2},
    "ST": {"goals": 2, "expected_goals": 2, "expected_goalsontarget": 1, "expected_assists": 1, "total_att_assist": 0.5, "won_contest": 0.5, "rating": 2},
}
RECENCY = {0: 1.5, 1: 1.0}      # weight per minute: current season counts 1.5x
SEASON_MIN = {0: 270, 1: 450}   # minutes needed for a season to count
K_SHRINK = 900                  # Bayesian prior strength, in minutes
MIN_TOTAL = 900
MIN_THIS_SEASON = 450        # this-season-only mode: minimum minutes

def fine_pos(p):
    try: p = int(str(p).split(",")[0])
    except Exception: return None
    row, col = p // 10, p % 10; edge = col in (1, 2, 8, 9)
    if row == 1: return "GK"
    if row in (3, 4): return "FB" if edge else "CB"
    if row in (5, 6): return "FB" if edge else "DM"
    if row == 7: return "W" if edge else "CM"
    if row in (8, 9): return "W" if col in (1, 2, 3, 7, 8, 9) else "AM"   # 83 = right wing, 85 = No.10, 87 = left wing
    if row >= 10: return "ST"
    return None

def build(ns, pool, extra_feats=()):
    agg, pl, pos_group, squads = ns["aggregate_players"], ns["player_long"], ns["pos_group"], ns["squads"]
    # UEFA coefficient lift from the model (Premier League = 1). Missing leagues use the floor.
    mult = ns["league_strength"].set_index("league_id").multiplier; floor = ns["LEAGUE_FLOOR"]
    feats = sorted({f for w in RANK_W.values() for f in w} | set(extra_feats))
    sqpos = squads.set_index("player_id").squad_positions
    rows = []
    for s in (0, 1):
        a = agg(pl[pl.season_idx == s])
        a = a[a.minutes >= SEASON_MIN[s]].copy()
        posid = a.player_id.map(sqpos).fillna(a.positions)
        a["cg"] = posid.map(pos_group)
        a = a[a.cg.notna()]
        for f in feats: a[f"p_{f}"] = (a.groupby(["league_id", "cg"])[f].rank(pct=True) * 100).fillna(50)
        a["season"] = s; a["mult"] = a.league_id.map(mult).fillna(floor)
        rows.append(a[["player_id", "league_id", "season", "minutes", "mult"] + [f"p_{f}" for f in feats] + ([f for f in feats] if s == 0 else [])])
    S = pd.concat(rows)
    S = S[S.player_id.isin(pool.player_id)]
    S["a"] = S.season.map(RECENCY) * S.minutes
    fp = pool.set_index("player_id")
    fpos = fp.index.map(lambda i: fine_pos(sqpos.get(i, np.nan)) if pd.notna(sqpos.get(i, np.nan)) else fine_pos(fp.positions.get(i)))
    fpos = pd.Series(fpos, index=fp.index)
    S0 = S[S.season == 0].copy()
    def score(SS, min_total):
        out = []
        for pid, grp in SS.groupby("player_id"):
            fpp = fpos.get(pid)
            if fpp is None: continue
            M = grp.minutes.sum()
            if M < min_total: continue
            w = grp.a / grp.a.sum()
            W = RANK_W[fpp]
            pcts = {f: float((grp[f"p_{f}"] * w).sum()) for f in W}
            C = sum(pcts[f] * W[f] for f in W) / sum(W.values())
            L = float((grp["mult"] * w).sum())
            out.append(dict(player_id=pid, fpos=fpp, M=int(M), C=C, L=L, A=C * L, pcts=[round(pcts[f], 1) for f in W],
                            m0=int(grp[grp.season == 0].minutes.sum()), m1=int(grp[grp.season == 1].minutes.sum())))
        R = pd.DataFrame(out)
        R["mu"] = R.groupby("fpos").A.transform("mean")
        R["rel"] = R.M / (R.M + K_SHRINK)
        R["S"] = R.rel * R.A + (1 - R.rel) * R.mu
        R["z"] = (R.S - R.groupby("fpos").S.transform("mean")) / R.groupby("fpos").S.transform("std")
        R["rating"] = (50 + 10 * R.z).clip(0, 100)   # 50 = average for the position, +10 per standard deviation
        R = R.sort_values("rating", ascending=False)
        R["pos_rank"] = R.groupby("fpos").cumcount() + 1
        R["rank"] = np.arange(1, len(R) + 1)
        return R
    R = score(S, MIN_TOTAL)
    R0 = score(S0, MIN_THIS_SEASON)
    # this-season stat lines (per 90 + percentile) for the Compare tab: league with most minutes this season
    cur = S0.sort_values("minutes", ascending=False).drop_duplicates("player_id").set_index("player_id")
    return R, R0, cur
