"""Rebuild the annotated competition catalog from local repository files."""

import json
import re
from collections import Counter
from pathlib import Path

from main import write_text, write_workbook

ROOT = Path(__file__).resolve().parent
HEADERS = (
    "Competition",
    "Kaggle category",
    "Domain",
    "Task",
    "Key techniques",
    "Write-ups",
)
CATEGORY_DESCRIPTIONS = {
    "Featured": "Flagship Kaggle competitions.",
    "Research": "Competitions framed around a research problem or benchmark.",
    "Playground": "Practice competitions built for experimentation.",
}
SOLUTION_LINK = re.compile(r"\]\(solutions/(team-\d+\.md)\)")


def markdown(value):
    """Escape text for a GitHub Markdown table."""
    return (
        str(value).replace("|", r"\|").replace("[", r"\[").replace("]", r"\]")
    )


def solution_paths(card_path, card):
    for filename in dict.fromkeys(SOLUTION_LINK.findall(card)):
        path = card_path.parent / "solutions" / filename
        if not path.is_file():
            raise ValueError(f"Missing write-up: {path.relative_to(ROOT)}")
        text = path.read_text(encoding="utf-8")
        if any(
            line.strip()
            and not line.startswith("#")
            and not re.fullmatch(r"\s*\[.*\]\(.+\)\s*", line)
            for line in text.splitlines()
        ):
            yield path.relative_to(ROOT).as_posix()


def load_records():
    annotation_path = ROOT / "competition_annotations.json"
    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    records = []
    skipped = 0
    for card_path in (ROOT / "competitions").glob("*/README.md"):
        card = card_path.read_text(encoding="utf-8")
        solutions = set(solution_paths(card_path, card))
        if not solutions:
            continue
        slug = card_path.parent.name
        entry = annotations.get(slug, {})
        techniques = [
            (technique["name"], technique["path"])
            for technique in entry.get("techniques", [])
            if technique["path"] in solutions
        ][:3]
        skipped += len(entry.get("techniques", [])) - len(techniques)
        category = re.search(r"^- Category: (.+)$", card, re.MULTILINE)
        description = card.partition("\n\n")[2].partition("\n\n")[0]
        if description.startswith("- "):
            description = ""
        records.append(
            {
                "title": card.splitlines()[0].removeprefix("# ").strip(),
                "category": category[1].strip() if category else "",
                "domain": entry.get("domain", ""),
                "task": entry.get("task") or " ".join(description.split()),
                "techniques": techniques,
                "count": len(solutions),
                "link": card_path.relative_to(ROOT).as_posix(),
            }
        )
    records.sort(
        key=lambda row: (
            row["domain"].casefold(),
            row["title"].casefold(),
            row["link"],
        )
    )
    return records, skipped


def build_markdown(records):
    lines = [
        "# Kaggle Competition Catalog",
        "",
        "[Repository guide](README.md) · [Gold solution index](solutions.md)",
        "",
        "One row per competition. Each technique links to a gold write-up "
        "that describes it.",
        "",
        "**Kaggle category** is the platform classification. "
        "**Domain** is an editorial label for the type of ML problem.",
        "",
    ]
    categories = Counter(row["category"] for row in records)
    for name in sorted(categories.keys() & CATEGORY_DESCRIPTIONS.keys()):
        lines.append(f"- **{name}** — {CATEGORY_DESCRIPTIONS[name]}")
    lines.extend(
        [
            "",
            "| " + " | ".join(HEADERS) + " |",
            "| --- | --- | --- | --- | --- | ---: |",
        ]
    )
    for row in records:
        values = [
            f"[{markdown(row['title'])}]({row['link']})",
            markdown(row["category"]),
            markdown(row["domain"]),
            markdown(row["task"]),
            " · ".join(
                f"[{markdown(name)}]({path})"
                for name, path in row["techniques"]
            ),
            str(row["count"]),
        ]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def main():
    records, skipped = load_records()
    if not records:
        raise SystemExit("No competition cards with local write-ups found.")
    rows = [HEADERS]
    links = {}
    for number, row in enumerate(records, 2):
        rows.append(
            [
                row["title"],
                row["category"],
                row["domain"],
                row["task"],
                " · ".join(name for name, _ in row["techniques"]),
                row["count"],
            ]
        )
        links[number, 0] = row["link"]
    write_workbook(
        ROOT / "competitions.xlsx",
        [("Competitions", rows, [43, 19, 17, 56, 49, 13], links)],
    )
    write_text(ROOT / "competitions.md", build_markdown(records))
    unannotated = sum(not row["domain"] for row in records)
    print(
        f"Exported {len(records)} competitions. "
        f"Unannotated: {unannotated}. Unresolved technique links: {skipped}."
    )


if __name__ == "__main__":
    main()
