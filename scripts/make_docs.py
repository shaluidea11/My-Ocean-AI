"""Create the fixed demo document sets from committed synthesis source texts."""

from __future__ import annotations

import csv
import random
from datetime import datetime, timezone
from pathlib import Path

from fpdf import FPDF

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261129
SUPPLIERS = ("Northstar Marine Supply", "Bluewater Components")
FAMILIES = {
    "PUMP": ("Pumps", ("bilge pump", "cooling-water pump", "fuel transfer pump", "seal kit"), (85, 1450), (3, 28)),
    "VALVE": ("Valves", ("gate valve", "check valve", "pressure relief valve", "butterfly valve"), (24, 680), (2, 24)),
    "SEAL": ("Seals", ("shaft seal", "gasket set", "O-ring kit", "mechanical seal"), (4, 420), (2, 18)),
    "ELEC": ("Electrical", ("starter relay", "deck light", "junction box", "cable gland"), (9, 890), (4, 30)),
    "FILTER": ("Filtration", ("fuel filter", "oil filter", "water separator", "filter element"), (7, 310), (2, 21)),
}
PDF_SOURCES = {
    "hr_leave_policy.md": "docs/hr/leave_policy.pdf",
    "hr_travel_expense_policy.md": "docs/hr/travel_expense_policy.pdf",
    "hr_code_of_conduct.md": "docs/hr/code_of_conduct.pdf",
    "spares_supplier_terms.md": "docs/spares/northstar_supplier_terms.pdf",
    "spares_supplier_delivery_warranty.md": "docs/spares/bluewater_delivery_warranty.pdf",
}


def make_pdf(source: Path, destination: Path) -> None:
    pdf = FPDF()
    pdf.set_creation_date(datetime(2026, 1, 1, tzinfo=timezone.utc))
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()
    pdf.set_font("Helvetica", size=10)
    for line in source.read_text(encoding="utf-8").splitlines():
        pdf.set_x(pdf.l_margin)
        if line.startswith("# "):
            pdf.set_font("Helvetica", style="B", size=16)
            pdf.multi_cell(0, 8, line[2:])
            pdf.ln(2)
            pdf.set_font("Helvetica", size=10)
        elif line.startswith("## "):
            pdf.ln(2)
            pdf.set_font("Helvetica", style="B", size=11)
            pdf.multi_cell(0, 6, line[3:])
            pdf.set_font("Helvetica", size=10)
        elif line:
            pdf.multi_cell(0, 5, line)
        else:
            pdf.ln(2)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(destination)


def make_catalog(destination: Path) -> None:
    generator = random.Random(SEED)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("part_no", "description", "category", "unit_price", "lead_time_days", "supplier"))
        for prefix, (category, descriptions, price_range, lead_range) in FAMILIES.items():
            for index in range(1, 21):
                description = descriptions[(index - 1) % len(descriptions)]
                writer.writerow((
                    f"{prefix}-{index:03d}", f"Marine {description}, size {generator.choice((10, 15, 20, 25, 30))} mm",
                    category, f"{generator.uniform(*price_range):.2f}", generator.randint(*lead_range),
                    generator.choice(SUPPLIERS),
                ))


def main() -> None:
    prompt_dir = ROOT / "prompts" / "synth"
    for source_name, destination_name in PDF_SOURCES.items():
        make_pdf(prompt_dir / source_name, ROOT / destination_name)
    make_catalog(ROOT / "docs/spares/catalog.csv")


if __name__ == "__main__":
    main()