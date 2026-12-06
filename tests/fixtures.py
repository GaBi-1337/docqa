"""Synthetic test documents in every supported format. All text is invented for the tests."""
from __future__ import annotations

from pathlib import Path

import pymupdf

GARDEN_MD = """---
author: test
---
# Community Garden Handbook

Welcome to the garden. This handbook covers plots, water and tools for every member.

## Plot Assignment

Each member receives one raised bed of four by eight feet. Plots are assigned in the order applications arrive.

## Watering Rules

Hoses may be used only before 9 a.m. or after 6 p.m. during the summer months.

```
# not a heading: inside a code fence
```

### Rain Barrels

Members may install one rain barrel of up to 50 gallons beside their plot.
"""

BAKERY_TXT = """Bakery opening notes

The ovens are preheated at 5:15 every morning by the first baker on shift.

Sourdough starter is fed twice a day, at 6 a.m. and 6 p.m., with equal weights of flour and water.

Unsold bread is donated to the shelter on Elm Street at closing time.
"""

LIBRARY_HTML = """<!doctype html><html><head><title>Tool Library Guide</title>
<style>body { color: red }</style><script>var hidden = "never indexed";</script></head>
<body><nav>Home | About</nav>
<h1>Tool Library Guide</h1>
<p>The tool library lends hand and power tools to residents.</p>
<h2>Borrowing Period</h2>
<p>Hand tools may be borrowed for <b>fourteen days</b>; power tools for seven days.</p>
<h2>Late Returns</h2>
<p>A late tool earns a fine of two dollars per day, capped at twenty dollars.</p>
<table><tr><th>Tool</th><th>Deposit</th></tr><tr><td>Tile saw</td><td>$40</td></tr></table>
</body></html>
"""


def write_docx(path: Path) -> Path:
    import docx

    d = docx.Document()
    d.core_properties.title = "Bicycle Co-op Rules"
    d.add_heading("Bicycle Co-op Rules", level=0)
    d.add_paragraph("The co-op repairs bicycles for members at cost.")
    d.add_heading("Membership Fees", level=1)
    d.add_paragraph("Annual membership costs thirty-five dollars, or fifteen dollars for students.")
    d.add_heading("Workshop Hours", level=1)
    d.add_paragraph("The workshop is open Tuesday and Thursday evenings from 6 to 9 p.m.")
    t = d.add_table(rows=2, cols=2)
    t.cell(0, 0).text, t.cell(0, 1).text = "Part", "Price"
    t.cell(1, 0).text, t.cell(1, 1).text = "Inner tube", "$6"
    d.save(path)
    return path


ORCHARD_PAGES = [
    "1. Purpose\nThis guide explains how the orchard cooperative harvests and sells its apples.\n"
    "2. Harvest Season\nPicking starts in the second week of September and ends when the last tree is bare.",
    "3. Sales\n3.1 Farm Stand Prices\nA half-peck bag of apples sells for nine dollars at the farm stand.\n"
    "3.2 Wholesale\nWholesale buyers pay by the bushel and must order three days ahead.",
    "4. Volunteers\nVolunteers who pick for four hours take home one free bag of apples each day.",
]


def write_pdf(path: Path, pages=ORCHARD_PAGES, header="Orchard Cooperative Guide") -> Path:
    doc = pymupdf.open()
    for i, body in enumerate(pages, 1):
        page = doc.new_page()
        text = (f"{header}\n" if header else "") + body + f"\nPage {i}"
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=11)
    doc.save(path)
    return path


SCAN_TEXT = ["NOTICE 7", "The cider press is cleaned", "every Friday at noon by two volunteers."]


def write_scanned_pdf(path: Path) -> Path:
    """A one-page PDF whose only content is an image of text (no text layer), so it needs OCR."""
    src = pymupdf.open()
    page = src.new_page(width=420, height=200)
    page.insert_text((30, 50), "\n".join(SCAN_TEXT), fontsize=20, lineheight=1.6)
    png = page.get_pixmap(dpi=200).tobytes("png")
    doc = pymupdf.open()
    out = doc.new_page(width=420, height=200)
    out.insert_image(out.rect, stream=png)
    doc.save(path)
    return path


def write_encrypted_pdf(path: Path) -> Path:
    doc = pymupdf.open()
    doc.new_page().insert_text((50, 72), "secret text " * 20)
    doc.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="owner")
    return path


def write_corpus(root: Path, scanned: bool = True) -> Path:
    """A mixed folder: one file per format, plus a scanned PDF."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "garden.md").write_text(GARDEN_MD)
    (root / "bakery.txt").write_text(BAKERY_TXT)
    (root / "library.html").write_text(LIBRARY_HTML)
    write_docx(root / "coop.docx")
    write_pdf(root / "orchard.pdf")
    if scanned:
        write_scanned_pdf(root / "notice.pdf")
    return root
