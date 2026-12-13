"""Write sample documents to try the dashboard and MCP server with.

The story: battery pack BP-7 (a 16-cell pack for delivery drones) ships in January 2024 with cells from
Voltaris. In January 2025 change order ECO-23 switches the cells to Kestrel Energy and adds two
thermistors. A month later, incident report IR-88 describes a pack going into thermal runaway on the
charger. Which cells were inside it? Companies and part numbers are invented.

    python scripts/make_samples.py samples/
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

HEADER = ("Item", "Part Number", "Description", "Manufacturer", "Mfr P/N", "Qty")

# Rev A, effective 2024-01-08, sheet 1 of 2.
BOM = [
    HEADER,
    ("1", "CEL-21700-50V", "Li-ion cell 21700, 5.0 Ah, NMC", "Voltaris Cells", "VC-21700-50S", "16"),
    ("2", "BMS-16S-V3", "Battery management board 16S, rev 3", "In-house", "", "1"),
    ("3", "FUS-60A-BLD", "Fuse 60 A, blade type", "Arcwell", "AW-60A", "2"),
    ("4", "THM-NTC-10K", "NTC thermistor 10 kOhm, 1%", "Kestrel Sensors", "KS-NTC10K", "6"),
    ("5", "BUS-NI-0.2", "Nickel busbar strip 0.2 mm", "Halden Metals GmbH & Co. KG", "HM-NI-02", "24"),
    ("6", "GAP-PAD-2MM", "Thermal gap pad 2 mm, 3 W/mK", "ThermaCore", "TC-GP2", "4"),
]

# Rev A, sheet 2 of 2.
MORE = [
    HEADER,
    ("7", "CON-XT90-AS", "Connector XT90, anti-spark", "Arcwell", "AW-XT90S", "1"),
    ("8", "ENC-BP7-AL", "Enclosure, anodized aluminium", "In-house", "", "1"),
    ("9", "SCR-M3-8-SS", "Screw M3 x 8 mm, A2 stainless", "HALDEN METALS", "HM-M3-8", "16"),
]

# Change order ECO-23, effective 2025-01-12: Kestrel Energy cells replace Voltaris, thermistors 6 -> 8.
ECO = [
    HEADER,
    ("1", "CEL-21700-50K", "Li-ion cell 21700, 5.0 Ah, NMC", "Kestrel Energy", "KE-2170-50", "16"),
    ("2", "BMS-16S-V3", "Battery management board 16S, rev 3", "In-house", "", "1"),
    ("3", "FUS-60A-BLD", "Fuse 60 A, blade type", "Arcwell", "AW-60A", "2"),
    ("4", "THM-NTC-10K", "NTC thermistor 10 kOhm, 1%", "Kestrel Sensors", "KS-NTC10K", "8"),
    ("5", "BUS-NI-0.2", "Nickel busbar strip 0.2 mm", "Halden Metals GmbH & Co. KG", "HM-NI-02", "24"),
    ("6", "GAP-PAD-2MM", "Thermal gap pad 2 mm, 3 W/mK", "ThermaCore", "TC-GP2", "4"),
    ("7", "CON-XT90-AS", "Connector XT90, anti-spark", "Arcwell", "AW-XT90S", "1"),
    ("8", "ENC-BP7-AL", "Enclosure, anodized aluminium", "In-house", "", "1"),
    ("9", "SCR-M3-8-SS", "Screw M3 x 8 mm, A2 stainless", "Halden Metals", "HM-M3-8", "16"),
]

INCIDENT_REPORT = """Incident report IR-88
Date: 2025-02-14
Assembly: BP-7 (serial 4471), drone hub 12, bay 3, during a 2C fast charge.

Summary: the pack went into thermal runaway 38 minutes into charging. Cell CEL-21700-50K in cell group 3
vented first; the neighbouring group followed 40 seconds later. The pack was contained in the fire bay.
The thermistor THM-NTC-10K on group 3 read 61 C one minute before the event; the charger did not cut off
until 74 C because the BMS-16S-V3 limit had not been updated after the cell change.
Recommendation: quarantine every pack built after the cell change; review the BMS thermal limits.
"""


def _table_pdf(path: Path, pages: list[tuple[str, str, list[tuple[str, ...]]]], footer: str) -> None:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(path), pagesize=letter)
    for title, subtitle, rows in pages:
        c.setFont("Helvetica-Bold", 13)
        c.drawString(40, 740, title)
        c.setFont("Helvetica", 10)
        c.drawString(40, 722, subtitle)
        c.setFont("Helvetica", 8.5)
        y = 695
        xs = (40, 68, 160, 330, 460, 562)
        for row in rows:
            for x, cell in zip(xs, row, strict=True):
                c.drawString(x, y, cell)
            y -= 18
        c.drawString(40, y - 20, footer)
        c.showPage()
    c.save()


def pdf(path: Path) -> None:
    title = "Bill of Materials — Battery Pack Assembly BP-7, Rev A"
    effective = "Effective: 2024-01-08"
    pages = [(f"{title} (sheet 1 of 2)", effective, BOM), (f"{title} (sheet 2 of 2)", effective, MORE)]
    _table_pdf(path, pages, "Cells are spot-welded to the busbars; never solder cells.")


def eco_pdf(path: Path) -> None:
    title = "Engineering Change Order ECO-23 — Battery Pack Assembly BP-7, Rev B"
    footer = "Full parts list after this change. Reason: second cell source; thermistor count raised to 8."
    _table_pdf(path, [(title, "Effective: 2025-01-12", ECO)], footer)


def incident_report(path: Path) -> None:
    path.write_text(INCIDENT_REPORT, encoding="utf-8")


def xlsx(path: Path) -> None:
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "Spares"
    for row in [HEADER, BOM[3], BOM[4], BOM[6], *MORE[1:]]:
        ws.append(list(row))
    wb.save(path)


def docx(path: Path) -> None:
    import docx as d

    doc = d.Document()
    doc.add_heading("Service kit SK-4 for battery pack BP-7", 1)
    doc.add_paragraph("Kit list. Replace the following at every 300 charge cycles.")
    t = doc.add_table(rows=1, cols=3)
    for i, h in enumerate(("Part Number", "Description", "Qty")):
        t.rows[0].cells[i].text = h
    for pn, desc, qty in (("THM-NTC-10K", "NTC thermistor 10 kOhm", "8"), ("GAP-PAD-2MM", "Thermal gap pad 2 mm", "4"),
                          ("FUS-60A-BLD", "Fuse 60 A, blade", "2")):
        cells = t.add_row().cells
        cells[0].text, cells[1].text, cells[2].text = pn, desc, qty
    doc.save(path)


def csv_file(path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(BOM)


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "samples")
    out.mkdir(parents=True, exist_ok=True)
    pdf(out / "battery-bp7-bom.pdf")
    eco_pdf(out / "battery-bp7-eco23.pdf")
    incident_report(out / "incident-report-ir88.txt")
    xlsx(out / "spares.xlsx")
    docx(out / "service-kit-sk4.docx")
    csv_file(out / "battery-bp7-bom.csv")
    print(f"wrote samples to {out}")


if __name__ == "__main__":
    main()
