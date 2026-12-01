"""Fetch fresh FotMob data and rebuild index.html.

One command, from the repo root:

    python scripts/refresh.py

The live index.html is replaced only after the download and the sanity checks
have both succeeded. A blocked feed or a thin dataset leaves the published
page untouched.
"""
import os
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import build_site  # noqa: E402
import check_site  # noqa: E402
import export_site  # noqa: E402
from fotmob import signed_headers  # noqa: E402

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/json,text/plain,*/*",
    "Accept-Language": "en-GB,en;q=0.9",
    "Referer": "https://www.fotmob.com/",
}
# A handful of reads before the long download, so a block fails in seconds.
PROBE_LEAGUES = (47, 87, 55, 54, 53)


def probe():
    """Fail immediately when FotMob is not actually serving data to this machine."""
    session = requests.Session()
    session.headers.update(HEADERS)
    try:
        league_url = "https://www.fotmob.com/api/data/leagues?id=47"
        r = session.get(league_url, timeout=30, headers=signed_headers(league_url))
        r.raise_for_status()
        league = r.json()
        base = league["stats"]["seasonStatLinks"][0]["RelativePath"].replace("topstats.json", "")
        stat = session.get(f"https://data.fotmob.com/{base}mins_played.json", timeout=30)
        stat.raise_for_status()
        n = len(stat.json()["TopLists"][0]["StatList"])
        if n < 100:
            raise RuntimeError(f"mins table only has {n} players")
        team_url = "https://www.fotmob.com/api/data/teams?id=9825"
        team = session.get(team_url, timeout=30, headers=signed_headers(team_url))
        team.raise_for_status()
        if not team.json().get("squad"):
            raise RuntimeError("Arsenal squad payload was empty")
        for lid in PROBE_LEAGUES:
            league_url = f"https://www.fotmob.com/api/data/leagues?id={lid}"
            row = session.get(league_url, timeout=30, headers=signed_headers(league_url))
            row.raise_for_status()
            if not row.json().get("stats", {}).get("seasonStatLinks"):
                raise RuntimeError(f"league {lid} returned no seasons")
    except Exception as e:
        print(f"refusing to publish: FotMob probe failed ({type(e).__name__}: {e})", flush=True)
        print("index.html was not changed.", flush=True)
        return False
    print("FotMob probe ok (league, stat table, squad).", flush=True)
    return True


def atomic_write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def main():
    os.environ["SCOUT_REFRESH"] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    if not probe():
        return 1
    try:
        data, meta = export_site.build()
    except SystemExit as e:
        print(e, flush=True)
        print("index.html was not changed.", flush=True)
        return 1
    except Exception as e:
        print(f"refusing to publish: build failed ({type(e).__name__}: {e})", flush=True)
        print("index.html was not changed.", flush=True)
        return 1
    html = build_site.render(data)
    errors = check_site.validate_html(html, expect_generated=data["generated"])
    if errors:
        print(f"refusing to publish: {len(errors)} sanity check(s) failed", flush=True)
        for err in errors:
            print(" -", err, flush=True)
        print("index.html was not changed.", flush=True)
        return 1
    atomic_write(ROOT / "index.html", html)
    if meta is not None:
        import json
        atomic_write(ROOT / "build" / "club_meta.json", json.dumps(meta, ensure_ascii=False))
    print(
        f"Published index.html — {data['generated']}, {len(data['players'])} players, "
        f"{len(data['clubs'])} clubs, {data['rank']['n']} ranked, {data['rank']['n0']} this season.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
