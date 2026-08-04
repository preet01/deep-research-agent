"""
Render — deterministic markdown-to-HTML, not an agent (engineering-plan.md §7).
Runs after Citations Agent's edits are locked into final_report.md, never
before. Reuses the CSS design tokens from ../dry-run.html so a real report
looks like the reviewed mock.
"""

import os

import markdown as md_lib

CSS = """
:root {
  --paper: #eff1ee; --ink: #1c2321; --ink-soft: #4a534e; --line: #d8dbd5;
  --accent: #2f6f5e; --serif: Georgia, 'Iowan Old Style', 'Palatino Linotype', serif;
  --sans: system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
}
@media (prefers-color-scheme: dark) {
  :root { --paper: #151a18; --ink: #edefea; --ink-soft: #a7b0aa; --line: #2b322e; --accent: #5fa592; }
}
body { background: var(--paper); color: var(--ink); font-family: var(--sans); line-height: 1.6;
       max-width: 760px; margin: 0 auto; padding: 48px 24px 96px; }
h1, h2, h3 { font-family: var(--serif); font-weight: 400; }
h1 { font-size: 32px; } h2 { font-size: 22px; margin-top: 40px; border-top: 1px solid var(--line); padding-top: 24px; }
a { color: var(--accent); }
"""


def render_html(final_report_md: str, out_path: str) -> str:
    body = md_lib.markdown(final_report_md, extensions=["extra"])
    html = f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as fh:
        fh.write(html)
    return out_path
