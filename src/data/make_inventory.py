"""Build an inventory of the downloaded notebooks.

Reads ``data/raw/download_manifest.csv`` and every downloaded notebook in
``data/raw/`` (read-only) and writes ``data/interim/inventory.csv`` with one
row per notebook:

* a stable ``notebook_id`` such as ``185``, ``121a``, ``53b``, ``193-194``
  or ``task-23``, parsed from the messy Drive file names
* the title, kind (``practice`` or ``task``), account and Drive links
* cell counts, number of pasted images and amount of real text
* an ``image_only`` flag for notebooks whose content is almost all images

Usage (from the project root)::

    python -m src.data.make_inventory
"""

import argparse
import csv
import json
import logging
import re
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_DIR / "data" / "raw"
INTERIM_DIR = PROJECT_DIR / "data" / "interim"
MANIFEST_FILE = RAW_DIR / "download_manifest.csv"
INVENTORY_FILE = INTERIM_DIR / "inventory.csv"

DOWNLOADED = {"downloaded", "unchanged"}
IMAGE_ONLY_MAX_CHARS = 1000

# "11.Bhushan practice 185_..." / "Bhushan_Practice 2" / "bhushan-practice-6a"
PRACTICE_RE = re.compile(
    r"^[\s\d._-]*bhushan[\s_-]*practice[\s_-]*"
    r"(?P<no>\d+)(?P<part>[a-z])?(?![a-z])"
    r"(?:\s*&\s*(?P<no2>\d+))?",
    re.IGNORECASE,
)
PART_WORD_RE = re.compile(r"^[\s_-]*part[\s_-]*(?P<part>[a-z])(?![a-z])",
                          re.IGNORECASE)
TASK_NO_RE = re.compile(r"(?P<no>\d+)\s*(?:\((?P<part>[a-z])\))?",
                        re.IGNORECASE)
IPYNB_RE = re.compile(r"(\.ipynb)+$", re.IGNORECASE)
BHUSHAN_PREFIX_RE = re.compile(r"^[\s\d._-]*bhushan[\s_-]*", re.IGNORECASE)
DATA_URI_RE = re.compile(r"data:image/[\w.+-]+;base64,[A-Za-z0-9+/=\s]+")
MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(\s*data:image[^)]*\)|<img\b[^>]*>",
                         re.IGNORECASE)

INVENTORY_COLUMNS = [
    "notebook_id", "practice_no", "part", "kind", "title", "account",
    "drive_file_id", "drive_link", "colab_link", "drive_name", "local_file",
    "n_cells", "n_markdown", "n_code", "n_empty", "n_images", "text_chars",
    "image_only",
]

logger = logging.getLogger(__name__)


def clean_title(text):
    """Turn the leftover part of a file name into a readable title.

    Args:
        text: File name with the "Bhushan practice <no>" prefix removed.

    Returns:
        str: Title with ``.ipynb``, underscores and extra separators removed.
    """
    text = IPYNB_RE.sub("", text)
    text = text.replace("_", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip(" -,.&")


def parse_notebook_name(drive_name):
    """Parse a Drive file name into id parts and a title.

    Args:
        drive_name: File name as shown in Google Drive.

    Returns:
        dict: ``kind`` (``practice`` or ``task``), ``practice_no`` (int or
        None), ``part`` (``""``, ``"a"``, ...), ``base_id`` and ``title``.
    """
    m = PRACTICE_RE.match(drive_name)
    if m:
        no, part, no2 = int(m.group("no")), (m.group("part") or ""), \
            m.group("no2")
        rest = drive_name[m.end():]
        if not part:
            pm = PART_WORD_RE.match(rest)
            if pm:
                part, rest = pm.group("part"), rest[pm.end():]
        part = part.lower()
        base_id = f"{no}-{no2}" if no2 else f"{no}{part}"
        title = clean_title(rest) or f"Practice {base_id}"
        return {"kind": "practice", "practice_no": no, "part": part,
                "base_id": base_id, "title": title}

    title = clean_title(BHUSHAN_PREFIX_RE.sub("", drive_name))
    tm = TASK_NO_RE.search(drive_name)
    if tm:
        part = (tm.group("part") or "").lower()
        base_id = f"task-{tm.group('no')}{part}"
    else:
        base_id = "task-" + re.sub(r"[^a-z0-9]+", "-", title.lower())[:30]
    return {"kind": "task", "practice_no": None, "part": "",
            "base_id": base_id.strip("-"), "title": title or drive_name}


def assign_notebook_ids(entries):
    """Make ``notebook_id`` unique when two files parse to the same id.

    Entries are processed in a fixed order (base id, then Drive name); the
    first keeps the base id and later ones get ``-2``, ``-3``, ...

    Args:
        entries: List of dicts with ``base_id`` and ``drive_name``.

    Returns:
        list: The same dicts, each with a ``notebook_id`` key added.
    """
    seen = {}
    for e in sorted(entries, key=lambda x: (x["base_id"],
                                            x["drive_name"].lower())):
        n = seen.get(e["base_id"], 0) + 1
        seen[e["base_id"]] = n
        e["notebook_id"] = e["base_id"] if n == 1 else f"{e['base_id']}-{n}"
    return entries


def cell_source(cell):
    """Return a cell's source as one string.

    Args:
        cell: Notebook cell dict (``source`` may be a list or a string).

    Returns:
        str: The cell source.
    """
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else (src or "")


def notebook_stats(nb):
    """Count cells, pasted images and real text in a notebook.

    Args:
        nb: Parsed notebook JSON.

    Returns:
        dict: ``n_cells``, ``n_markdown``, ``n_code``, ``n_empty``,
        ``n_images``, ``text_chars`` and ``image_only``.
    """
    stats = {"n_cells": 0, "n_markdown": 0, "n_code": 0, "n_empty": 0,
             "n_images": 0, "text_chars": 0}
    for cell in nb.get("cells", []):
        stats["n_cells"] += 1
        src = cell_source(cell)
        kind = cell.get("cell_type")
        if kind in ("markdown", "code"):
            stats[f"n_{kind}"] += 1
        if not src.strip():
            stats["n_empty"] += 1
            continue
        if kind == "markdown":
            stats["n_images"] += len(MD_IMAGE_RE.findall(src))
            src = DATA_URI_RE.sub("", MD_IMAGE_RE.sub("", src))
        stats["text_chars"] += len(src.strip())
    stats["image_only"] = (stats["n_images"] > 0
                           and stats["text_chars"] < IMAGE_ONLY_MAX_CHARS)
    return stats


def sort_key(entry):
    """Sort practice notebooks before tasks, each by their number.

    Args:
        entry: Dict with ``kind`` and ``notebook_id``.

    Returns:
        tuple: Key so that ``2`` comes before ``10`` and ``task-2`` before
        ``task-10``.
    """
    m = re.search(r"\d+", entry["notebook_id"])
    return (entry["kind"] != "practice", int(m.group()) if m else 10 ** 6,
            entry["notebook_id"])


def read_manifest(path=MANIFEST_FILE):
    """Read the downloaded notebooks from the download manifest.

    Args:
        path: Path to ``download_manifest.csv``.

    Returns:
        list: Manifest rows whose status is ``downloaded`` or ``unchanged``.
    """
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return [r for r in csv.DictReader(fh) if r["status"] in DOWNLOADED]


def build_inventory(manifest_rows, raw_dir=RAW_DIR):
    """Create one inventory row per downloaded notebook.

    Args:
        manifest_rows: Rows from :func:`read_manifest`.
        raw_dir: Folder that ``local_file`` paths are relative to.

    Returns:
        list: Inventory rows keyed by :data:`INVENTORY_COLUMNS`, sorted by
        kind, practice number and id.
    """
    entries = []
    for r in manifest_rows:
        info = parse_notebook_name(r["drive_name"])
        path = Path(raw_dir) / r["local_file"]
        with open(path, encoding="utf-8") as fh:  # read-only
            nb = json.load(fh)
        fid = r["drive_file_id"]
        entries.append({
            **info, **notebook_stats(nb),
            "account": r["account"], "drive_file_id": fid,
            "drive_link": f"https://drive.google.com/file/d/{fid}/view",
            "colab_link": f"https://colab.research.google.com/drive/{fid}",
            "drive_name": r["drive_name"], "local_file": r["local_file"],
        })
    assign_notebook_ids(entries)
    entries.sort(key=sort_key)
    return [{c: e.get(c, "") for c in INVENTORY_COLUMNS} for e in entries]


def write_inventory(rows, path=INVENTORY_FILE):
    """Write inventory rows to CSV (UTF-8 with BOM so Excel opens it).

    Args:
        rows: Inventory rows.
        path: Output CSV path.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=INVENTORY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    """Command-line entry point.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", default=str(MANIFEST_FILE))
    parser.add_argument("--out", default=str(INVENTORY_FILE))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    rows = build_inventory(read_manifest(args.manifest))
    write_inventory(rows, args.out)

    kinds = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    image_only = [r["notebook_id"] for r in rows if r["image_only"]]
    logger.info("Notebooks: %d %s", len(rows), kinds)
    logger.info("Image-only notebooks (%d): %s", len(image_only),
                ", ".join(image_only))
    logger.info("Wrote %s", args.out)


if __name__ == "__main__":
    main()
