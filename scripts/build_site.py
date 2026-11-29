"""Embed the data and Chart.js into build/template.html."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"


def render(data):
    template = (BUILD / "template.html").read_text()
    chart = (BUILD / "chart.umd.min.js").read_text().replace("</script", "<\\/script")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    payload = payload.replace("</", "<\\/")
    for token in ("__GEN__", "__SEASON__", "__CHARTJS__", "__DATA__"):
        if token not in template:
            raise SystemExit(f"template is missing {token}")
    html = (template
            .replace("__GEN__", data["generated"])
            .replace("__SEASON__", data["season"])
            .replace("__CHARTJS__", chart)
            .replace("__DATA__", payload))
    if "__GEN__" in html or "__DATA__" in html or "__CHARTJS__" in html:
        raise SystemExit("template placeholders were not filled")
    return html
