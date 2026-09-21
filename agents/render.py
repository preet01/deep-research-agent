"""Deterministic, genre-neutral editorial report renderer.

The research pipeline can answer a restaurant question, evaluate software, or
compare courses. This renderer therefore provides an opinionated reading
experience without assuming a domain: decision-oriented hierarchy up front,
scannable findings in the body, and detailed evidence on demand.
"""

import html
import os
import re

import markdown as md_lib


CSS = """
:root {
  --paper: #f8f7f3; --surface: #ffffff; --ink: #19211f; --ink-soft: #5b665f;
  --line: #d9ddd6; --line-strong: #bbc4ba; --accent: #1f6b58;
  --accent-soft: #e6f1ed; --warm: #a65424; --warm-soft: #fbede3;
  --serif: Iowan Old Style, Palatino Linotype, Book Antiqua, Georgia, serif;
  --sans: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body { margin: 0; background: var(--paper); color: var(--ink); font-family: var(--sans); }
.shell { max-width: 1200px; margin: 0 auto; padding: 52px 32px 96px; }
.report-header { max-width: 820px; padding-bottom: 38px; border-bottom: 1px solid var(--line-strong); }
.eyebrow { margin: 0 0 14px; color: var(--accent); font-size: 12px; font-weight: 750; letter-spacing: .1em; text-transform: uppercase; }
h1 { max-width: 900px; margin: 0; font-family: var(--serif); font-size: clamp(38px, 6vw, 66px); font-weight: 400; line-height: 1.04; letter-spacing: -.035em; }
.dek { max-width: 650px; margin: 18px 0 0; color: var(--ink-soft); font-size: 17px; line-height: 1.65; }
.layout { display: grid; grid-template-columns: 220px minmax(0, 760px); gap: clamp(32px, 7vw, 92px); margin-top: 38px; }
.toc { position: sticky; top: 28px; align-self: start; border-left: 1px solid var(--line-strong); padding-left: 16px; }
.toc-label { color: var(--ink-soft); font-size: 11px; font-weight: 750; letter-spacing: .09em; text-transform: uppercase; }
.toc ol { list-style: none; margin: 12px 0 0; padding: 0; }
.toc li { margin: 0 0 9px; }
.toc a { color: var(--ink-soft); font-size: 13px; line-height: 1.35; text-decoration: none; }
.toc a:hover { color: var(--accent); }
article { min-width: 0; }
article > p:first-of-type { margin-top: 0; color: var(--ink-soft); font-family: var(--serif); font-size: 20px; line-height: 1.58; }
h2 { scroll-margin-top: 28px; margin: 68px 0 20px; padding-top: 25px; border-top: 1px solid var(--line-strong); font-family: var(--serif); font-size: clamp(28px, 4vw, 37px); font-weight: 400; letter-spacing: -.02em; line-height: 1.15; }
h3 { scroll-margin-top: 28px; margin: 36px 0 12px; font-size: 18px; line-height: 1.3; }
p, li { font-size: 16px; line-height: 1.72; }
p { margin: 0 0 20px; }
strong { font-weight: 720; }
a { color: var(--accent); text-underline-offset: 3px; text-decoration-thickness: 1px; }
article > ul, article > ol { display: grid; gap: 12px; margin: 22px 0 30px; padding: 0; list-style: none; }
article > ul > li, article > ol > li { position: relative; padding: 17px 18px 17px 46px; border: 1px solid var(--line); border-radius: 12px; background: var(--surface); }
article > ul > li::before, article > ol > li::before { position: absolute; left: 18px; top: 18px; color: var(--accent); font-weight: 750; }
article > ul > li::before { content: "•"; font-size: 21px; line-height: .8; }
article > ol { counter-reset: recommendations; }
article > ol > li { counter-increment: recommendations; }
article > ol > li::before { content: counter(recommendations, decimal-leading-zero); font-size: 12px; }
article li p:last-child { margin-bottom: 0; }
article ul ul, article ol ul, article ul ol, article ol ol { margin: 10px 0 0; padding-left: 22px; list-style: disc; }
article ul ul li, article ol ul li, article ul ol li, article ol ol li { padding: 0; border: 0; background: none; }
article ul ul li::before, article ol ul li::before, article ul ol li::before, article ol ol li::before { content: none; }
table { width: 100%; margin: 28px 0 34px; border-collapse: separate; border-spacing: 0; overflow: hidden; border: 1px solid var(--line); border-radius: 12px; background: var(--surface); font-size: 14px; }
th { background: var(--accent-soft); color: var(--ink); font-size: 12px; letter-spacing: .03em; text-align: left; text-transform: uppercase; }
th, td { padding: 13px 14px; border-bottom: 1px solid var(--line); vertical-align: top; line-height: 1.45; }
tr:last-child td { border-bottom: 0; }
blockquote { margin: 28px 0; padding: 17px 20px; border-left: 3px solid var(--accent); background: var(--accent-soft); color: var(--ink); }
blockquote p:last-child { margin-bottom: 0; }
code { padding: .15em .36em; border-radius: 4px; background: #e9ebe7; font-size: .88em; }
pre { overflow: auto; padding: 18px; border-radius: 12px; background: #202725; color: #edf2ee; }
.sources { margin: 26px 0 40px; border: 1px solid var(--line); border-radius: 10px; background: var(--surface); }
.sources summary { cursor: pointer; padding: 12px 15px; color: var(--ink-soft); font-size: 13px; font-weight: 650; }
.sources ol { margin: 0; padding: 0 22px 18px 38px; }
.sources li { padding: 5px 0; font-size: 13px; line-height: 1.45; }
.confidence-heading { color: var(--warm); border-top-color: #e8c8b7; }
.confidence-heading + p { padding: 18px 20px; border: 1px solid #ecd2c4; border-radius: 12px; background: var(--warm-soft); }
.report-footer { max-width: 760px; margin: 62px 0 0 auto; padding-top: 18px; border-top: 1px solid var(--line); color: var(--ink-soft); font-size: 12px; line-height: 1.55; }
@media (max-width: 760px) {
  .shell { padding: 30px 20px 60px; }
  .layout { display: block; margin-top: 26px; }
  .toc { position: static; margin: 0 0 30px; padding: 12px 14px; border: 1px solid var(--line); border-radius: 10px; background: var(--surface); }
  .toc ol { display: flex; flex-wrap: wrap; gap: 8px 15px; }
  .toc li { margin: 0; }
  h2 { margin-top: 48px; }
  table { display: block; overflow-x: auto; }
}
@media (prefers-color-scheme: dark) {
  :root { --paper: #151a18; --surface: #1c2421; --ink: #eef3ee; --ink-soft: #b0bbb3; --line: #37423b; --line-strong: #566257; --accent: #78bda4; --accent-soft: #203a31; --warm: #efae83; --warm-soft: #3a2920; }
  code { background: #2a332e; } th { color: var(--ink); }
}
"""


def _strip_title(markdown_text: str) -> tuple[str, str]:
    match = re.match(r"^\s*#\s+(.+?)(?:\r?\n|$)", markdown_text)
    if not match:
        return "Research report", markdown_text
    return match.group(1).strip(), markdown_text[match.end():].lstrip()


def _toc_from_html(body: str) -> str:
    headings = re.findall(r'<h([23]) id="([^"]+)">(.*?)</h\1>', body, flags=re.S)
    rows = []
    for level, anchor, label in headings:
        text = html.unescape(re.sub(r"<[^>]+>", "", label)).strip()
        if text.casefold() == "sources":
            continue
        rows.append(f'<li class="toc-level-{level}"><a href="#{anchor}">{html.escape(text)}</a></li>')
    if not rows:
        return ""
    return '<nav class="toc" aria-label="Report contents"><div class="toc-label">In this guide</div><ol>' + "".join(rows) + "</ol></nav>"


def _progressive_evidence(body: str) -> str:
    """Keep detailed source lists available without interrupting the reading flow."""
    body = re.sub(
        r'<h3(?: id="[^"]+")?>Sources</h3>\s*(<ol>.*?</ol>)',
        r'<details class="sources"><summary>Sources & evidence</summary>\1</details>',
        body,
        flags=re.S | re.I,
    )
    return re.sub(
        r'<h2 id="([^"]*confidence[^"]*)">',
        r'<h2 id="\1" class="confidence-heading">',
        body,
        flags=re.I,
    )


def render_html(final_report_md: str, out_path: str) -> str:
    title, report_markdown = _strip_title(final_report_md)
    body = md_lib.markdown(report_markdown, extensions=["extra", "toc", "sane_lists"])
    body = _progressive_evidence(body)
    toc = _toc_from_html(body)
    title_html = html.escape(title)
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title_html} — Research guide</title><style>{CSS}</style></head>
<body><main class="shell"><header class="report-header"><p class="eyebrow">Evidence-backed decision guide</p>
<h1>{title_html}</h1><p class="dek">A structured guide to the strongest findings, practical trade-offs, and supporting evidence.</p>
</header><div class="layout">{toc}<article>{body}</article></div>
<footer class="report-footer">Research findings can change. Review linked evidence and current availability before acting on time-sensitive recommendations.</footer>
</main></body></html>"""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as fh:
        fh.write(document)
    return out_path
