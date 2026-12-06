"""
Build eda/dashboard/standalone.html: the EDA dashboard as a page that opens straight
from disk (double-click), without the claude.ai artifact host.

dashboard/index.html is the body of a hosted Dashboard artifact: the host supplies the
theme variables, d3, the `dash` runtime and the CSV data. This script wraps that same
body with a small stand-in for each, and inlines tables/*.csv as JSON.

Usage:
    python eda/make_standalone.py        (rerun after make_tables.py)
"""

import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DASH = HERE / "dashboard"
TABLES = HERE / "tables"
OUT = DASH / "standalone.html"
SOURCES = ["videos", "samples", "fps_hist", "per_second", "box_sizes", "heatmap", "hue"]

HEAD = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Recordings EDA</title>
<!-- shortcut: d3 comes from the CDN, so charts need internet; vendor d3.min.js if offline use matters -->
<script src="https://cdnjs.cloudflare.com/ajax/libs/d3/7.9.0/d3.min.js"></script>
<style>
:root {
  --font-anthropic-sans: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --font-anthropic-serif: Georgia, "Times New Roman", serif;
  --color-bg: #f7f6f3; --color-panel: #ffffff; --color-fg: #1f1e1c; --color-fg-muted: #6b6862;
  --color-border-line: #e3e0da; --color-bad: #c8423b;
  --cds-border: #d6d2ca; --cds-surface-popover: #ffffff; --cds-text-secondary: #6b6862;
  --cds-shadow-popover: 0 4px 16px rgba(0,0,0,.12);
  --cds-chart-axis: #b9b5ad; --cds-chart-grid: #eeebe5; --cds-chart-muted: #a9a59d; --cds-chart-reference: #8a867e;
  --cds-gap-xs: 4px; --cds-gap-sm: 8px; --cds-gap-md: 16px; --cds-gap-lg: 28px;
  --cds-pad-xs: 4px; --cds-pad-sm: 8px; --cds-pad-md: 14px; --cds-pad-lg: 18px;
  --cds-radius: 8px; --cds-dur-slow: .3s;
  --cds-font-size-caption: 12.5px; --cds-font-size-heading: 15px; --cds-font-size-title: 30px; --cds-font-weight-medium: 600;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --color-bg: #1b1a18; --color-panel: #252421; --color-fg: #ecebe7; --color-fg-muted: #a29f98;
    --color-border-line: #3a3834; --cds-border: #45423d; --cds-surface-popover: #2c2b28; --cds-text-secondary: #a29f98;
    --cds-chart-axis: #5d5a54; --cds-chart-grid: #312f2c; --cds-chart-muted: #6e6b65; --cds-chart-reference: #8d8a83;
  }
}
:root[data-theme="dark"] {
  --color-bg: #1b1a18; --color-panel: #252421; --color-fg: #ecebe7; --color-fg-muted: #a29f98;
  --color-border-line: #3a3834; --cds-border: #45423d; --cds-surface-popover: #2c2b28; --cds-text-secondary: #a29f98;
  --cds-chart-axis: #5d5a54; --cds-chart-grid: #312f2c; --cds-chart-muted: #6e6b65; --cds-chart-reference: #8d8a83;
}
body { margin: 0; background: var(--color-bg); color: var(--color-fg); font-family: var(--font-anthropic-sans); font-size: 14px; }
#dash-root { max-width: 1280px; margin: 0 auto; padding: 24px 16px 48px; }
.dash-skeleton { color: transparent; background: var(--cds-chart-grid); border-radius: var(--cds-radius); }
</style>
<script>
// Stand-in for the artifact host's `dash` runtime: only the calls the page makes.
window.dash = (() => {
  const data = {}, cbs = [];
  let params = {};
  const d = {
    colors: ['#3b6fd8', '#e07b39', '#2a9d8f', '#4c9f50', '#d1495b', '#8e6bbf'],
    data: (id) => (id in data ? { status: 'ok', data: data[id] } : { status: 'missing' }),
    calc: (id, spec) => { data[id] = spec.fn(...spec.inputs.map((i) => data[i])); },
    params: () => params,
    setParams: (p) => { params = { ...params, ...p }; cbs.forEach((f) => f()); },
    onData: (f) => cbs.push(f),
    setLink: (page) => history.replaceState(null, '', '#' + page),
    _load: (all) => { Object.assign(data, all); params.match = all.videos[0].match_id; },
  };
  return d;
})();
</script>
"""


def read_csv(name):
    with open(TABLES / f"{name}.csv", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main():
    body = (DASH / "index.html").read_text(encoding="utf-8")
    # the img_<match>.js files live in eda/tables/, not next to the page
    body, n = re.subn(r'src="(img_M\d+\.js)"', r'src="../tables/\1"', body)
    assert n == 20, f"expected 20 image scripts, found {n}"
    data = {s: read_csv(s) for s in SOURCES}
    # "</" inside a JSON string would end the <script> early
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    page = (HEAD + f"<script>dash._load({blob});</script>\n</head>\n<body>\n<div id=\"dash-root\">\n"
            + body + "\n</div>\n</body>\n</html>\n")
    OUT.write_text(page, encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
