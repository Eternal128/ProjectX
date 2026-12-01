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
                    "-t", "html5", "--mathml", "-s", "--css", "style.css", "--metadata", "pagetitle=Seen or Solved?",
                    "-o", str(html)], check=True)
    root = subprocess.run(["npm", "root", "-g"], capture_output=True, text=True, check=True).stdout.strip()
    subprocess.run(["node", str(HERE / "pdf.js")], check=True, env={**__import__("os").environ, "NODE_PATH": root})
    print("wrote", HERE / "seen_or_solved.pdf")


if __name__ == "__main__":
    sys.exit(main())
