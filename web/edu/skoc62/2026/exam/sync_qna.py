"""Refresh the exam trainer's offline copy after editing qna.tsv."""

import json
from pathlib import Path


def main():
    directory = Path(__file__).resolve().parent
    page = directory / "index.html"
    html = page.read_text(encoding="utf-8")
    tsv = (directory / "qna.tsv").read_text(encoding="utf-8")

    marker = '<script id="offline-tsv" type="application/json">'
    if html.count(marker) != 1:
        raise SystemExit("Expected one offline-tsv script in index.html")
    start = html.index(marker) + len(marker)
    end = html.find("</script>", start)
    if end == -1 or "<script" in html[start:end]:
        raise SystemExit("Missing closing tag for offline-tsv in index.html")

    # Prevent question text such as </script> from closing the HTML element.
    payload = json.dumps(tsv, ensure_ascii=False).replace("<", r"\u003c")
    updated = html[:start] + "\n" + payload + "\n  " + html[end:]
    if updated != html:
        page.write_text(updated, encoding="utf-8")


if __name__ == "__main__":
    main()
