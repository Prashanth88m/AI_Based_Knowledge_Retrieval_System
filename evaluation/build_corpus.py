"""Build the isolated, multi-format evaluation corpus."""

from __future__ import annotations

import csv
from pathlib import Path
import textwrap

from docx import Document


ROOT = Path(__file__).resolve().parent
CORPUS_DIR = ROOT / "corpus"

TREE_SECTIONS = (
    (
        "Purpose and scope",
        "An urban tree canopy is the layer of leaves, branches, and stems that "
        "covers the ground when viewed from above. This field guide helps local "
        "teams plan, establish, and maintain trees along streets and in public "
        "spaces. It is intended for municipal crews, neighbourhood groups, and "
        "landscape contractors.",
    ),
    (
        "Canopy benefits",
        "Mature trees shade pavement and building walls, reducing heat absorbed "
        "during the day. Their leaves intercept rainfall and slow the movement "
        "of water toward storm drains. Trees also provide habitat and make "
        "walking routes more comfortable. Benefits depend on healthy trees, "
        "appropriate species, and long-term maintenance.",
    ),
    (
        "Planting site classification",
        "Planting sites are grouped by available rooting space. Open soil beds "
        "allow roots to spread into connected ground. Structural soil cells "
        "support pavement while leaving room for roots beneath it. Suspended "
        "pavement systems carry surface loads above a protected soil volume. "
        "The site assessment records utilities, soil volume, drainage, and "
        "clearance before a design is selected.",
    ),
    (
        "Establishment process",
        "Before planting, confirm underground utility locations, test drainage, "
        "and prepare a rooting area appropriate to the selected species. Set "
        "the root flare level with the finished ground, backfill with the "
        "excavated soil, and water slowly until the root zone is moist. Stake "
        "only when the tree cannot remain upright without support.",
    ),
    (
        "Maintenance and drought",
        "During the first two growing seasons, inspect young trees monthly and "
        "water when the upper soil begins to dry. During dry periods, use "
        "stored rainwater where available and apply a 5-centimeter organic "
        "mulch ring. Keep mulch clear of the trunk to reduce decay risk. Remove "
        "broken branches with clean tools and record each inspection.",
    ),
    (
        "Monitoring and examples",
        "A maintenance log should record the date, soil condition, watering "
        "amount, visible damage, and action taken. For example, a street with "
        "compacted paving may use structural soil cells, while a wide park "
        "verge may use an open soil bed. Reassess survival after each growing "
        "season and replace dead trees with a species suited to the observed "
        "site conditions.",
    ),
)

WATER_PARAGRAPHS = (
    (
        "Purpose",
        "Rainwater harvesting collects roof runoff for later non-potable use. "
        "A community building can use stored water for landscape irrigation "
        "and cleaning when local rules permit. The system supplements, rather "
        "than replaces, the building's approved drinking-water supply.",
    ),
    (
        "System components",
        "A basic system routes roof runoff through gutters and a leaf screen, "
        "diverts the initial roof wash with a first-flush device, filters "
        "remaining debris, and stores the water in a covered tank. An overflow "
        "pipe directs excess water to a safe drainage area. The tank label "
        "should state that the water is not for drinking.",
    ),
    (
        "Benefits and limits",
        "Stored rainwater can reduce demand on treated municipal water for "
        "approved outdoor uses. Supply varies with rainfall, roof area, and "
        "tank capacity, so it cannot guarantee irrigation during a long dry "
        "period. For gardens and new trees, stored rainwater can supplement "
        "municipal irrigation; a 5-centimeter mulch layer slows evaporation.",
    ),
    (
        "Maintenance",
        "Inspect roof screens and gutters after storms and remove leaves before "
        "they block flow. Empty and clean the first-flush device after each "
        "significant rainfall. Check the tank cover, mosquito screen, outlet, "
        "and overflow monthly. Record cleaning dates and repair leaks promptly.",
    ),
    (
        "Greywater comparison",
        "Greywater is lightly used water from showers, bathroom sinks, or "
        "laundry, excluding toilet wastewater. Unlike roof-collected rainwater, "
        "greywater requires plumbing separation and additional local approval. "
        "A permitted greywater system should be used promptly and directed "
        "below the soil surface; it should not be sprayed on edible plant parts.",
    ),
)

OBSERVATORY_TEXT = """\
SMALL OBSERVATORY OPERATIONS MANUAL

Purpose
This manual describes a repeatable observing session for a small, staffed
observatory. The operator is responsible for equipment checks, weather
monitoring, visitor safety, and a complete session log.

Opening checks
1. Confirm that the weather forecast and all-sky camera show no approaching
   lightning or unsafe wind.
2. Inspect the dome path and observing floor for water, loose cables, or
   objects that could obstruct movement.
3. Switch on the mount and control computer, then verify the local time and
   location settings before slewing the telescope.
4. Record the instrument, operator, start time, and sky conditions in the log.

Focusing and calibration
Point the telescope at a bright, isolated star above the horizon. Capture a
short exposure, adjust focus until the star image is smallest, and record the
focus position. If the detector has a dust pattern, take a flat-field frame
using an evenly illuminated panel. Calibration frames should be labelled with
the instrument, filter, exposure, and date.

Weather interruption
If clouds arrive, pause long exposures and save the current sequence. If
lightning is detected nearby, close the dome and move visitors indoors. Do
not resume observing until the all-sky camera and local forecast show that
the hazard has passed. Record the interruption and restart time in the log.

Closing procedure
1. Stop exposures and save image files with their observation metadata.
2. Park the telescope in its marked home position before closing the dome.
3. Turn off instrument power using the equipment sequence; do not disconnect
   active storage devices.
4. Confirm the dome is closed, secure the entrance, and record the end time,
   unresolved faults, and next operator handoff.

Worked example
On a partly cloudy evening, an operator completed the opening checks and
focused on a bright star. When clouds covered the field, the operator paused
the sequence, saved the images, and waited for conditions to clear. The log
contained both the interruption and the restart time.
"""

CSV_ROWS = (
    ("period", "district", "service", "boardings", "on_time_percent", "change"),
    ("Q1", "Harbor", "Ferry", "18200", "91", "Added a morning departure"),
    ("Q2", "Harbor", "Ferry", "19600", "93", "Added a morning departure"),
    ("Q3", "Harbor", "Ferry", "21100", "92", "Added a morning departure"),
    ("Q4", "Harbor", "Ferry", "20700", "94", "Added a morning departure"),
    ("Q1", "Hill", "Shuttle", "12400", "88", "Adjusted transfer timing"),
    ("Q2", "Hill", "Shuttle", "13100", "90", "Adjusted transfer timing"),
    ("Q3", "Hill", "Shuttle", "12900", "89", "Adjusted transfer timing"),
    ("Q4", "Hill", "Shuttle", "14500", "92", "Adjusted transfer timing"),
)


def _pdf_escape(value: str) -> bytes:
    encoded = value.encode("latin-1", errors="replace")
    return encoded.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


def _write_simple_pdf(path: Path, sections: tuple[tuple[str, str], ...]) -> None:
    lines = ["URBAN TREE CANOPY FIELD GUIDE", ""]
    for heading, paragraph in sections:
        lines.extend((heading.upper(), *textwrap.wrap(paragraph, width=88), ""))

    pages = [lines[index:index + 48] for index in range(0, len(lines), 48)]
    objects: list[bytes] = []
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    page_ids = [4 + index * 2 for index in range(len(pages))]
    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for index, page_lines in enumerate(pages):
        page_id = page_ids[index]
        content_id = page_id + 1
        commands = [b"BT", b"/F1 10 Tf", b"50 750 Td", b"14 TL"]
        for line in page_lines:
            commands.append(b"(" + _pdf_escape(line) + b") Tj")
            commands.append(b"T*")
        commands.append(b"ET")
        stream = b"\n".join(commands)
        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
            ).encode()
        )
        objects.append(
            f"<< /Length {len(stream)} >>\nstream\n".encode()
            + stream
            + b"\nendstream"
        )

    output = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{number} 0 obj\n".encode())
        output.extend(body)
        output.extend(b"\nendobj\n")

    xref_offset = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n".encode())
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode())
    output.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode()
    )
    path.write_bytes(output)


def build_corpus() -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    _write_simple_pdf(
        CORPUS_DIR / "urban_tree_canopy_guide.pdf",
        TREE_SECTIONS,
    )

    water_document = Document()
    water_document.add_heading("Community Building Water Stewardship Plan", 0)
    for heading, paragraph in WATER_PARAGRAPHS:
        water_document.add_heading(heading, level=1)
        water_document.add_paragraph(paragraph)
    water_document.add_heading("Inspection schedule", level=1)
    table = water_document.add_table(rows=1, cols=3)
    table.style = "Light Shading Accent 1"
    for cell, value in zip(table.rows[0].cells, ("Component", "Check", "Interval")):
        cell.text = value
    for row in (
        ("Roof screen", "Remove leaves and sediment", "After storms"),
        ("First-flush device", "Empty and clean chamber", "After significant rain"),
        ("Storage tank", "Check cover, screen, outlet, and overflow", "Monthly"),
    ):
        cells = table.add_row().cells
        for cell, value in zip(cells, row):
            cell.text = value
    water_document.save(CORPUS_DIR / "community_water_plan.docx")

    (CORPUS_DIR / "observatory_operations.txt").write_text(
        OBSERVATORY_TEXT,
        encoding="utf-8",
    )
    with (CORPUS_DIR / "regional_transit_metrics.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as csv_file:
        csv.writer(csv_file).writerows(CSV_ROWS)


if __name__ == "__main__":
    build_corpus()
