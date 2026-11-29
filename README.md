# Scout Lab

A single-page scouting site for every club in the top five European leagues: Clubs, Finder, Replace, Rankings, Compare and Method. `index.html` is the whole website (data, styles and Chart.js are inside it). GitHub Pages serves that file from the `main` branch: <https://abdulraheemoki.github.io/scout-lab/>.

The header and the footer show the snapshot date. Player and team numbers come from FotMob's public JSON feeds (`fotmob.com/api/data/...` and `data.fotmob.com/stats/...`).

## Daily update

A GitHub Actions workflow, **Daily data refresh**, rebuilds the site from FotMob:

- **Every day at 05:00 UTC** (05:00 GMT, 06:00 BST), so the snapshot date is that UK morning.
- **On demand** from the Actions tab (see below).

The run downloads the current season and the previous one, rebuilds `index.html`, and runs sanity checks (player and club counts, all five leagues, both ranking modes, a few well-known names). It commits `index.html` back to `main` only when the download and the checks both succeed. A blocked feed, a short file, or a missing league fails the job and leaves the live page on the last good snapshot. Downloaded tables stay on the runner; they are not committed. GitHub Pages then republishes `main` on its own.

The workflow needs permission to push that commit. In the repo on GitHub: **Settings → Actions → General → Workflow permissions → Read and write permissions**. The workflow file also sets `contents: write`. If Actions are disabled, or the default token is read-only, the rebuild still runs and then the push step fails, and the published page stays as it is.

The daily run starts only after this workflow is on `main`. Until that merge, nothing is scheduled.

## Run it by hand

1. Open the **Actions** tab of this repo.
2. Choose **Daily data refresh** in the left sidebar.
3. Click **Run workflow**, leave the branch as `main`, and confirm.

The run takes a while: it requests a few thousand small JSON files. When it finishes green, `index.html` on `main` is the new snapshot (or the numbers had not changed). When it finishes red, `index.html` was not updated.

## Rebuild on your own machine

```bash
pip install -r requirements.txt
python scripts/refresh.py
```

That always re-downloads. It replaces `index.html` only after the same checks the workflow uses. Re-check a file that is already built with:

```bash
python scripts/check_site.py index.html
```

Cached downloads, if you keep them, live under `scripts/model/data/` and are gitignored.

## What is in the repo

| Path | Role |
|---|---|
| `index.html` | The site GitHub Pages serves |
| `build/template.html` | Page shell. The snapshot date, season label, data and Chart.js are filled in at build time |
| `build/chart.umd.min.js` | Chart.js, inlined into the page so the site works offline |
| `build/club_meta.json` | Short names and colours. New clubs are added when they show up |
| `scripts/refresh.py` | The one command: fetch, rebuild, check, then replace `index.html` |
| `scripts/model/notebook_source.py` | The recruitment model (dominance, style fit, squad needs, rankings inputs) |
| `scripts/rankings.py` | The 0–100 ratings behind the Rankings tab, including the "This season" mode |
| `.github/workflows/refresh.yml` | The daily and manual workflow |
