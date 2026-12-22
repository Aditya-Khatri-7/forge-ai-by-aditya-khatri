from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

HR_DOCS = {
    "shore_leave_policy.txt": (
        "Shore Leave Policy",
        [
            "Effective date: 2025-02-01. This policy applies to all shore-based staff.",
            "Annual leave accrues at 1.5 days per completed month of service, up to 18 days per calendar year.",
            "Employees must submit leave requests through the HR portal at least 14 calendar days before the requested start date.",
            "A direct manager approves requests of 10 days or fewer. The HR director approves requests longer than 10 days.",
            "Up to 5 unused leave days may be carried into the next calendar year, and carried days must be used by 31 March.",
            "Emergency leave of up to 3 days is available for verified family emergencies. The employee must notify their manager within 24 hours.",
            "Unplanned absences must be recorded in the HR portal on the first working day after return.",
        ],
    ),
    "travel_expense_policy.txt": (
        "Travel Expense Policy",
        [
            "Effective date: 2025-04-15. This policy governs business travel by shore staff.",
            "Book economy class flights unless a manager approves a higher class in writing.",
            "Hotel expenses are capped at 180 USD per night in port cities and 140 USD per night elsewhere.",
            "Receipts are required for every expense above 25 USD.",
            "Expense reports must be submitted within 30 calendar days of the trip ending date.",
            "Managers approve expenses up to 500 USD. Finance approval is required for expenses above 2000 USD.",
            "Approved reimbursements are paid within 14 calendar days of final approval.",
        ],
    ),
    "code_of_conduct.txt": (
        "Code of Conduct",
        [
            "Effective date: 2025-03-01. All employees must protect confidential company and customer information.",
            "Employees must disclose gifts worth more than 50 USD to their manager within 10 working days.",
            "Employees must not accept gifts from vendors during an active tender or procurement review.",
            "Actual or potential conflicts of interest must be disclosed within 10 working days of discovery.",
            "Concerns may be reported through the ethics hotline, and reports may be made anonymously.",
            "Retaliation against anyone who reports a concern in good faith is prohibited.",
            "All employees must complete conduct training every 12 months.",
        ],
    ),
}

SUPPLIER_A = (
    "Supplier A Terms",
    [
        "Effective date: 2025-01-10. Supplier A provides standard marine spares.",
        "The minimum order quantity is 5 units per SKU.",
        "Standard payment terms are Net 30 from the invoice date.",
        "Supplier A provides a 12-month warranty from delivery for non-consumable parts.",
        "Standard lead time is 10 to 14 business days after order confirmation.",
        "Returns are accepted within 30 calendar days for unused items in original packaging.",
        "Supplier A does not supply hazardous materials.",
    ],
)

SUPPLIER_B = (
    "Supplier B Terms",
    [
        "Effective date: 2025-02-20. Supplier B provides expedited marine spares and certain hazardous items.",
        "The minimum order quantity is 2 units per SKU.",
        "Standard payment terms are Net 45 from the invoice date.",
        "Supplier B provides an 18-month warranty from delivery for non-consumable parts.",
        "Standard lead time is 7 to 21 business days depending on stock availability.",
        "Returns are accepted within 60 calendar days for unused items.",
        "Hazardous items require a valid material safety data sheet before shipment.",
    ],
)

CSV_ROWS = [
    ("AB-100", "Bearing 6204", "bearings", "Supplier A", "48.50", "12", "34"),
    ("AB-101", "Bearing 6305", "bearings", "Supplier B", "62.00", "9", "18"),
    ("VL-210", "Ball valve 1 inch", "valves", "Supplier A", "85.75", "14", "22"),
    ("VL-211", "Ball valve 2 inch", "valves", "Supplier B", "119.00", "18", "9"),
    ("PMP-330", "Centrifugal pump 24V", "pumps", "Supplier B", "745.00", "21", "4"),
    ("PMP-331", "Bilge pump 12V", "pumps", "Supplier A", "310.25", "12", "11"),
    ("EL-440", "Navigation light LED", "electrical", "Supplier B", "54.90", "7", "40"),
    ("EL-441", "Circuit breaker 16A", "electrical", "Supplier A", "28.40", "10", "56"),
    ("SE-550", "Shaft seal 35mm", "seals", "Supplier A", "96.80", "13", "15"),
    ("SE-551", "Shaft seal 50mm", "seals", "Supplier B", "132.50", "16", "8"),
    ("HS-660", "Hazardous cleaning solvent", "hazardous", "Supplier B", "39.95", "20", "25"),
    ("FL-770", "Fuel filter element", "filters", "Supplier A", "22.10", "11", "64"),
]


def pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def write_pdf(path: Path, title: str, paragraphs: list[str]) -> None:
    lines: list[str] = []
    for paragraph in paragraphs:
        words = paragraph.split()
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if len(candidate) > 88 and current:
                lines.append(current)
                current = word
            else:
                current = candidate
        if current:
            lines.append(current)
        lines.append("")
    stream_lines = ["BT", "/F1 12 Tf", "52 790 Td", "15 TL"]
    for line in lines:
        stream_lines.append(f"({pdf_escape(line)}) Tj")
        stream_lines.append("T*")
    stream_lines.append("ET")
    stream = "\n".join(stream_lines).encode("latin-1", "replace")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
    ]
    payload = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(payload))
        payload += f"{index} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(payload)
    payload += f"xref\n0 {len(objects) + 1}\n".encode()
    payload += b"0000000000 65535 f \n"
    for offset in offsets:
        payload += f"{offset:010d} 00000 n \n".encode()
    payload += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(payload)


def main() -> None:
    hr_dir = ROOT / "demos" / "hr_policy" / "documents"
    spares_dir = ROOT / "demos" / "ship_spares" / "documents"
    hr_dir.mkdir(parents=True, exist_ok=True)
    spares_dir.mkdir(parents=True, exist_ok=True)

    for name, (title, paragraphs) in HR_DOCS.items():
        write_pdf(hr_dir / name.replace(".txt", ".pdf"), title, paragraphs)
    write_pdf(spares_dir / "supplier_a_terms.pdf", *SUPPLIER_A)
    write_pdf(spares_dir / "supplier_b_terms.pdf", *SUPPLIER_B)
    with (spares_dir / "spares_catalogue.csv").open("w", encoding="utf-8", newline="") as handle:
        handle.write("sku,part_name,category,supplier,unit_price_usd,lead_time_days,stock\n")
        for row in CSV_ROWS:
            handle.write(",".join(row) + "\n")
    print("Demo documents written")


if __name__ == "__main__":
    main()
