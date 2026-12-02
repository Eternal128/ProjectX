"""Build the paper PDF: paper/paper.md -> paper/seen_or_solved.pdf.

    python paper/build.py            (from the repository root)

pandoc turns the Markdown into HTML with MathML equations; Chromium (Playwright) prints it to PDF on
US Letter with NeurIPS-like margins. Figures are files in paper/figures/, each rebuilt from data/ by
one command (see paper/README.md). No LaTeX install is needed.
"""
from __future__ import annotations

import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def main() -> None:
    import datetime
    import json
    import re

    # fill {{SLOTS}} from paper/numbers.json (written by figures.paper_numbers from data/results);
    # a slot with no result yet is shown as a visible pending note, never guessed
    nums = json.loads((HERE / "numbers.json").read_text()) if (HERE / "numbers.json").exists() else {}
    nums.setdefault("DATE", datetime.date.today().strftime("%-d %B %Y"))
    text = re.sub(r"\{\{([A-Z_0-9]+)\}\}", lambda m: nums.get(m.group(1), f'<span class="pending">Pending: {m.group(1).lower().replace("_", " ")}.</span>'),
                  (HERE / "paper.md").read_text())
    (HERE / "paper.filled.md").write_text(text)
    html = HERE / "paper.html"
    subprocess.run(["pandoc", str(HERE / "paper.filled.md"), "-f", "markdown+tex_math_dollars+pipe_tables+raw_html+footnotes",
                    "-t", "html5", "--katex", "--wrap=none", "-s", "--css", "style.css", "--metadata", "pagetitle=Seen or Solved?",
                    "-o", str(html)], check=True)
    # author-year citations, as in the ICML template: each is coloured and links to its entry in the
    # reference list (keys come from the list itself, so only real citations are marked, body only);
    # arXiv identifiers and DOIs in the list link to the papers
    h = html.read_text()
    cut = h.find('id="references"')
    if cut > 0:
        body, rest = h[:cut], h[cut:]
        end = rest.find("</section>")
        refs, tail = rest[:end], rest[end:]
        slug = lambda name, year: "ref-" + re.sub(r"[^a-z0-9]+", "-", f"{name} {year}".lower()).strip("-")

        def anchor(m):
            name, year = m.group(1).strip(), m.group(2)
            return f'<p id="{slug(name, year)}">{m.group(0)[3:]}'
        refs = re.sub(r"<p>([^<,]+?),[^<]*?\((\d{4}[a-z]?)\)", anchor, refs)
        refs = re.sub(r"arXiv:(\d{4}\.\d{4,5})", r'<a href="https://arxiv.org/abs/\1">arXiv:\1</a>', refs)
        refs = re.sub(r"doi:(10\.[^\s<,]+[^\s<,.])", r'<a href="https://doi.org/\1">doi:\1</a>', refs)
        keys = set(re.findall(r'<p id="(ref-[^"]+)"', refs))
        names = sorted({m.strip() for m in re.findall(r'<p id="ref-[^"]+">([^<,]+?),', refs)}, key=len, reverse=True)
        alt = "|".join(re.escape(n).replace("\\ ", r"\s+") for n in names)
        co = r"(?:\s+et\s+al\.|\s+(?:&amp;|and)\s+[A-Z][\w\u2019'\-]+(?:\s+[A-Z][\w\u2019'\-]+)?)?"
        pat = rf"(?<![\w])({alt}){co}(?:,\s+(\d{{4}}[a-z]?)|\s+\((\d{{4}}[a-z]?)\))"
        missing = []

        def link(m):
            key = slug(re.sub(r"\s+", " ", m.group(1)), m.group(2) or m.group(3))
            if key not in keys:
                missing.append(m.group(0))
                return f'<span class="cite">{m.group(0)}</span>'
            return f'<a class="cite" href="#{key}">{m.group(0)}</a>'
        body = re.sub(pat, link, body)
        if missing:
            print("citations with no reference entry:", sorted(set(missing)))
        html.write_text(body + refs + tail)
    # number figures and tables here: Chrome restarts CSS counters at each full-width (column-spanning) figure
    h = html.read_text()
    fig = iter(range(1, 100))
    tab = iter(range(1, 100))
    h = re.sub(r"<figcaption>", lambda m: f'<figcaption><span class="flabel">Figure {next(fig)}.</span> ', h)
    h = re.sub(r"<caption>", lambda m: f'<caption><span class="flabel">Table {next(tab)}.</span> ', h)
    html.write_text(h)
    root = subprocess.run(["npm", "root", "-g"], capture_output=True, text=True, check=True).stdout.strip()
    subprocess.run(["node", str(HERE / "katex_render.js"), str(html)], check=True, env={**__import__("os").environ, "NODE_PATH": root})
    subprocess.run(["node", str(HERE / "pdf.js")], check=True, env={**__import__("os").environ, "NODE_PATH": root})
    print("wrote", HERE / "seen_or_solved.pdf")


if __name__ == "__main__":
    sys.exit(main())
