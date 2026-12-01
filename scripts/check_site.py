"""Sanity checks for a built index.html.

A failed check must stop the publish. Thresholds sit well below the site as it
was first built (about 8,600 players, 96 clubs, 25 leagues) so a normal week
of football still passes, and a blocked or partial download does not.
"""
import json
import re
import sys
from pathlib import Path

TOP5 = ["Premier League", "LaLiga", "Serie A", "Bundesliga", "Ligue 1"]
# Substrings that should survive spelling differences. Losing most of them means
# the player feed is not the real one.
KNOWN = ("haaland", "saka", "yamal", "bellingham", "kane")
DATE_RE = re.compile(r"^\d{1,2} [A-Z][a-z]{2} \d{4}$")
SEASON_RE = re.compile(r"^\d{4}(/\d{4})? \+ \d{4}(/\d{4})?$")


def extract(html):
    start = html.find('<script id="data" type="application/json">')
    end = html.find("</script>", start)
    if start < 0 or end < 0:
        return None
    raw = html[start + len('<script id="data" type="application/json">'):end]
    return json.loads(raw)


def validate_html(html, expect_generated=None):
    errors = []
    if not (4_000_000 <= len(html.encode()) <= 12_000_000):
        errors.append(f"page size {len(html.encode())} bytes is outside 4–12MB")
    if "Chart.js v" not in html:
        errors.append("Chart.js is missing from the page")
    if "median squad market value" in html or "League strength based on market value" in html:
        errors.append("methodology still describes league strength as squad market value")
    if "UEFA five-year" not in html:
        errors.append("methodology does not mention UEFA five-year coefficients")
    if "Opta Power Rankings" not in html:
        errors.append("methodology does not mention Opta Power Rankings for second divisions")
    if "75% of their country's" in html:
        errors.append("methodology still gives second divisions 75% of the top flight")
    if "about 13 league games" in html:
        errors.append("this-season note still assumes every league has played about 13 games")
    if "scaled to a full season" not in html:
        errors.append("methodology does not explain that this-season minutes are scaled to a full season")
    for label, needle in (
        ("Clubs", 'data-k="home"'),
        ("Finder", 'data-k="finder"'),
        ("Replace", 'data-k="replace"'),
        ("Rankings", 'data-k="rankings"'),
        ("Compare", 'data-k="compare"'),
        ("Method", 'data-k="about"'),
    ):
        if needle not in html:
            errors.append(f"{label} tab is missing")
    if "Last 2 seasons" not in html or "This season" not in html or "rkSeason" not in html:
        errors.append("rankings season toggle is missing")
    try:
        data = extract(html)
    except json.JSONDecodeError as e:
        errors.append(f"embedded data is not valid JSON ({e})")
        return errors
    if data is None:
        errors.append("embedded data block is missing")
        return errors
    errors.extend(validate_data(data, expect_generated))
    generated = data.get("generated")
    if generated and html.count(f"Data snapshot: {generated}") < 2:
        errors.append("header or footer snapshot date does not match the data")
    return errors


def validate_data(data, expect_generated=None):
    errors = []
    generated = data.get("generated")
    if not isinstance(generated, str) or not DATE_RE.match(generated):
        errors.append(f"snapshot date {generated!r} is not a date")
    elif expect_generated and generated != expect_generated:
        errors.append(f"snapshot date is {generated}, expected {expect_generated}")
    season = data.get("season")
    if not isinstance(season, str) or not SEASON_RE.match(season):
        errors.append(f"season label {season!r} looks wrong")
    if data.get("top5") != TOP5:
        errors.append(f"top leagues are {data.get('top5')}")
    leagues = data.get("leagues") or []
    if len(leagues) < 20:
        errors.append(f"only {len(leagues)} leagues in the player pool")
    for name in TOP5:
        if name not in leagues:
            errors.append(f"{name} is missing from the league list")
    mult = data.get("leagueMult")
    if not isinstance(mult, dict):
        errors.append("league multipliers are missing")
    else:
        for name in leagues:
            value = mult.get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                errors.append(f"{name} has no strength multiplier")
                break
            if not 0.55 <= float(value) <= 1:
                errors.append(f"{name} multiplier {value} is outside 0.55–1")
                break
        if mult.get("Premier League") != 1:
            errors.append(f"Premier League multiplier is {mult.get('Premier League')}, expected 1")

    clubs = data.get("clubs") or []
    if not (90 <= len(clubs) <= 110):
        errors.append(f"{len(clubs)} clubs (expected 90–110)")
    seen = set()
    per_league = {n: 0 for n in TOP5}
    for c in clubs:
        if c.get("id") in seen:
            errors.append(f"duplicate club {c.get('id')}")
            break
        seen.add(c.get("id"))
        lg = c.get("league")
        if lg not in per_league:
            errors.append(f"club {c.get('name')} is in unexpected league {lg}")
            break
        per_league[lg] += 1
        if not c.get("name") or "possession" not in (c.get("style") or {}):
            errors.append(f"club {c.get('id')} is missing a name or style")
            break
        ideals = c.get("ideals") or {}
        if set(ideals) != set(data.get("pos") or []):
            errors.append(f"club {c.get('name')} is missing position profiles")
            break
        if len(c.get("needs") or []) < 4:
            errors.append(f"club {c.get('name')} is missing squad needs")
            break
    for name, n in per_league.items():
        if not 16 <= n <= 22:
            errors.append(f"{name} has {n} clubs (expected 16–22)")

    players = data.get("players") or []
    if not (7000 <= len(players) <= 12000):
        errors.append(f"{len(players)} players (expected 7000–12000)")
    ids = set()
    ranked = this = 0
    blob = []
    teams = data.get("teams") or []
    n_leagues = len(leagues)
    for p in players:
        if not isinstance(p, list) or len(p) != 17:
            errors.append("a player row has the wrong shape")
            break
        if p[0] in ids:
            errors.append(f"duplicate player {p[0]}")
            break
        ids.add(p[0])
        if not isinstance(p[6], int) or p[6] < 900:
            errors.append(f"player {p[1]} has {p[6]} minutes")
            break
        if not isinstance(p[2], int) or not 0 <= p[2] < len(teams):
            errors.append(f"player {p[1]} points at a missing team")
            break
        if not isinstance(p[3], int) or not 0 <= p[3] < n_leagues:
            errors.append(f"player {p[1]} points at a missing league")
            break
        if p[14] is not None:
            ranked += 1
            if not _rating_ok(p[14]):
                errors.append(f"bad two-season rating for {p[1]}")
                break
        if p[15] is not None:
            this += 1
            if not _rating_ok(p[15]):
                errors.append(f"bad this-season rating for {p[1]}")
                break
        blob.append(str(p[1]).casefold())
    if len(teams) < 350:
        errors.append(f"only {len(teams)} teams (expected at least 350)")
    if ranked < 6000:
        errors.append(f"only {ranked} players have a two-season rating")
    if this < 200:
        errors.append(f"only {this} players have a this-season rating")
    if this >= ranked and ranked:
        errors.append("this-season ratings are not a smaller set than the two-season ratings")
    rank = data.get("rank") or {}
    if rank.get("n") != ranked or rank.get("n0") != this:
        errors.append("ranking counts do not match the player rows")
    if rank.get("fine") != ["GK", "CB", "FB", "DM", "CM", "AM", "W", "ST"]:
        errors.append("ranking positions are missing")
    weights = rank.get("weights") or {}
    if any(pos not in weights for pos in rank.get("fine") or []):
        errors.append("ranking weights are missing a position")
    found = sum(1 for name in KNOWN if any(name in n for n in blob))
    if found < 4:
        errors.append(f"only {found} of {len(KNOWN)} well-known players were found")
    if (data.get("nSignings") or 0) < 40:
        errors.append(f"only {data.get('nSignings')} Premier League signings in the data")
    return errors


def _rating_ok(row):
    return isinstance(row, list) and len(row) >= 4 and isinstance(row[1], (int, float)) and 0 <= row[1] <= 100


def main(argv):
    path = Path(argv[1] if len(argv) > 1 else Path(__file__).resolve().parent.parent / "index.html")
    expect = argv[2] if len(argv) > 2 else None
    errors = validate_html(path.read_text(), expect)
    if errors:
        print(f"{path} failed {len(errors)} check(s):")
        for e in errors:
            print(" -", e)
        return 1
    data = extract(path.read_text())
    print(f"OK {path.name}: {data['generated']}, {len(data['players'])} players, "
          f"{len(data['clubs'])} clubs, {data['rank']['n']} ranked, {data['rank']['n0']} this season")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
