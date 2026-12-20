"""Clean the downloaded notebooks into one text record per useful cell.

Reads ``data/interim/inventory.csv`` (from ``make_inventory``) and the raw
notebooks in ``data/raw/`` (read-only, never modified) and writes:

* ``data/interim/cells.jsonl`` - one JSON record per kept cell
* ``data/interim/cleaning_report.csv`` - before/after numbers per notebook

Cleaning rules:

* markdown: pasted base64 images become ``[image]``; HTML becomes plain
  text (tables as ``a | b`` rows, links as ``text (url)``); fenced code
  blocks are left untouched; extra blank lines are removed
* code: source is kept; setup-only cells (``!pip install``,
  ``drive.mount`` ...) are flagged with ``is_setup``
* outputs: plain-text results, printed output and error messages are kept
  and cut to ``MAX_OUTPUT_CHARS``; images, JavaScript, widgets and HTML
  outputs are dropped
* empty cells, image-only cells and exact repeats inside the same notebook
  are dropped

Usage (from the project root)::

    python -m src.data.make_inventory
    python -m src.data.clean_notebooks
"""

import argparse
import csv
import hashlib
import json
import logging
import re
import warnings
from pathlib import Path

from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning

from src.data.make_inventory import (DATA_URI_RE, INVENTORY_FILE, MD_IMAGE_RE,
                                     RAW_DIR, cell_source)

PROJECT_DIR = Path(__file__).resolve().parents[2]
INTERIM_DIR = PROJECT_DIR / "data" / "interim"
CELLS_FILE = INTERIM_DIR / "cells.jsonl"
REPORT_FILE = INTERIM_DIR / "cleaning_report.csv"

IMAGE_MARKER = "[image]"
MAX_OUTPUT_CHARS = 1000
TRUNCATED_NOTE = "\n... [output truncated]"

FENCE_RE = re.compile(r"(```.*?```|~~~.*?~~~)", re.DOTALL)
HTML_TAG_RE = re.compile(
    r"</?(div|table|tr|td|th|thead|tbody|span|font|br|p|b|i|u|strong|em|"
    r"h[1-6]|ul|ol|li|a|center|sup|sub|hr|pre|code|blockquote|details|"
    r"summary|mark|small|big|style)\b[^>]*>",
    re.IGNORECASE,
)
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
NOISE_OUTPUT_RE = re.compile(
    r"^\s*<(Figure|IPython\.|matplotlib\.|Axes|AxesSubplot|seaborn\.|"
    r"Popen|google\.colab)[^>]*>\s*$"
)
SETUP_LINE_RE = re.compile(
    r"^\s*(#.*|[!%]\s*(pip|conda|apt|apt-get|wget|unzip|curl)\b.*|"
    r"%(matplotlib|load_ext|config)\b.*|"
    r"from google\.colab import \w+.*|drive\.mount\(.*\).*|"
    r"import warnings|warnings\.filterwarnings\(.*\))\s*$"
)

REPORT_COLUMNS = [
    "notebook_id", "kind", "title", "cells_total", "empty_dropped",
    "image_only_dropped", "duplicates_dropped", "cells_kept",
    "images_removed", "outputs_truncated", "chars_kept",
]

warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)
logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Markdown                                                                    #
# --------------------------------------------------------------------------- #
def strip_images(text):
    """Replace pasted (base64) images with :data:`IMAGE_MARKER`.

    Args:
        text: Markdown cell source.

    Returns:
        tuple: ``(text, n_images)`` - cleaned text and how many images were
        replaced.
    """
    text, n_md = MD_IMAGE_RE.subn(IMAGE_MARKER, text)
    text, n_uri = DATA_URI_RE.subn(IMAGE_MARKER, text)
    return text, n_md + n_uri


def _table_to_text(table):
    """Convert one ``<table>`` element into ``a | b`` text rows.

    Args:
        table: BeautifulSoup ``table`` tag.

    Returns:
        str: One line per table row.
    """
    lines = []
    for tr in table.find_all("tr"):
        cells = [c.get_text(" ", strip=True)
                 for c in tr.find_all(["td", "th"])]
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def html_to_text(text):
    """Convert HTML inside a markdown snippet to plain text.

    Tables become ``a | b`` rows, links become ``text (url)`` and block
    tags become line breaks. Text without HTML tags is returned unchanged.

    Args:
        text: Markdown text without fenced code blocks.

    Returns:
        str: Plain text.
    """
    if not HTML_TAG_RE.search(text):
        return text
    soup = BeautifulSoup(text, "html.parser")
    for tag in soup(["style", "script"]):
        tag.decompose()
    for table in soup.find_all("table"):
        table.replace_with("\n" + _table_to_text(table) + "\n")
    for a in soup.find_all("a"):
        label, href = a.get_text(" ", strip=True), a.get("href", "")
        a.replace_with(f"{label} ({href})" if href and href != label
                       else label)
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for block in soup.find_all(["p", "div", "li", "tr", "h1", "h2", "h3",
                                "h4", "h5", "h6", "hr", "blockquote"]):
        block.insert_before("\n")
        block.insert_after("\n")
    return soup.get_text()


def tidy_whitespace(text):
    """Remove trailing spaces and collapse 3+ blank lines into one.

    Args:
        text: Any text.

    Returns:
        str: Tidied text without leading/trailing blank lines.
    """
    text = text.replace("\r\n", "\n").replace("\xa0", " ")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def clean_markdown(src):
    """Clean one markdown cell.

    Fenced code blocks are kept exactly; HTML conversion only runs on the
    text between them.

    Args:
        src: Markdown cell source.

    Returns:
        tuple: ``(text, n_images)``.
    """
    src, n_images = strip_images(src)
    parts = FENCE_RE.split(src)
    for i in range(0, len(parts), 2):  # even parts are outside fences
        parts[i] = html_to_text(parts[i])
    return tidy_whitespace("".join(parts)), n_images


def has_real_text(text):
    """Return True if text has something besides image markers.

    Args:
        text: Cleaned cell text.

    Returns:
        bool: False for cells that were only images.
    """
    return bool(text.replace(IMAGE_MARKER, "").strip())


# --------------------------------------------------------------------------- #
# Code                                                                        #
# --------------------------------------------------------------------------- #
def is_setup_cell(src):
    """Return True if every non-empty line is setup (installs, mounts ...).

    Args:
        src: Code cell source.

    Returns:
        bool: True for cells like ``!pip install x`` or ``drive.mount(...)``
        that carry no learning content.
    """
    lines = [ln for ln in src.splitlines() if ln.strip()]
    return bool(lines) and all(SETUP_LINE_RE.match(ln) for ln in lines)


def _text(value):
    """Join a notebook text field that may be a list of strings.

    Args:
        value: String or list of strings.

    Returns:
        str: Joined text.
    """
    return "".join(value) if isinstance(value, list) else (value or "")


def output_text(output):
    """Extract the useful text from one code-cell output.

    Args:
        output: Output dict from the notebook.

    Returns:
        str: Printed text, plain-text result or ``Error: message``; empty
        for images, HTML, JavaScript, widgets and figure reprs.
    """
    kind = output.get("output_type")
    if kind == "stream":
        text = _text(output.get("text"))
    elif kind == "error":
        text = f"{output.get('ename', 'Error')}: {output.get('evalue', '')}"
    elif kind in ("execute_result", "display_data"):
        text = _text((output.get("data") or {}).get("text/plain"))
        if NOISE_OUTPUT_RE.match(text):
            text = ""
    else:
        text = ""
    return ANSI_RE.sub("", text).strip()


def clean_outputs(outputs, max_chars=MAX_OUTPUT_CHARS):
    """Join the useful text of all outputs and cut it to ``max_chars``.

    Args:
        outputs: List of output dicts of a code cell.
        max_chars: Maximum length of the joined text.

    Returns:
        tuple: ``(text, truncated)``.
    """
    text = tidy_whitespace("\n".join(
        t for t in (output_text(o) for o in outputs or []) if t))
    if len(text) > max_chars:
        return text[:max_chars].rstrip() + TRUNCATED_NOTE, True
    return text, False


# --------------------------------------------------------------------------- #
# Notebook                                                                    #
# --------------------------------------------------------------------------- #
def new_stats(meta, cells_total):
    """Start a report row for one notebook.

    Args:
        meta: Inventory row for the notebook.
        cells_total: Number of cells in the raw notebook.

    Returns:
        dict: Report row with all counters at zero.
    """
    stats = dict.fromkeys(REPORT_COLUMNS, 0)
    stats.update(notebook_id=meta["notebook_id"], kind=meta["kind"],
                 title=meta["title"], cells_total=cells_total)
    return stats


def clean_cell(cell):
    """Clean one cell.

    Args:
        cell: Raw notebook cell.

    Returns:
        dict: ``cell_type``, ``text``, ``output``, ``is_setup``,
        ``n_images`` and ``truncated``; ``text`` is empty when nothing
        useful is left.
    """
    kind = cell.get("cell_type")
    src = cell_source(cell)
    out = {"cell_type": kind, "text": "", "output": "", "is_setup": False,
           "n_images": 0, "truncated": False}
    if kind == "markdown":
        out["text"], out["n_images"] = clean_markdown(src)
    elif kind == "code":
        out["text"] = tidy_whitespace(src)
        out["output"], out["truncated"] = clean_outputs(cell.get("outputs"))
        out["is_setup"] = is_setup_cell(src)
    return out


def _drop_reason(cell, cleaned, seen):
    """Decide whether a cleaned cell is dropped, and why.

    Args:
        cell: Raw notebook cell.
        cleaned: Result of :func:`clean_cell`.
        seen: Set of hashes of cells already kept in this notebook
            (updated when the cell is kept).

    Returns:
        str: Report column to increment, or ``""`` to keep the cell.
    """
    if not cell_source(cell).strip() or cleaned["cell_type"] not in (
            "markdown", "code"):
        return "empty_dropped"
    if not has_real_text(cleaned["text"]):
        return "image_only_dropped" if cleaned["n_images"] else "empty_dropped"
    key = hashlib.md5(
        f"{cleaned['cell_type']}\x00{cleaned['text']}".encode()).hexdigest()
    if key in seen:
        return "duplicates_dropped"
    seen.add(key)
    return ""


def clean_notebook(nb, meta):
    """Clean every cell of one notebook.

    Args:
        nb: Parsed notebook JSON (not modified).
        meta: Inventory row (``notebook_id``, ``title``, ``kind``,
            ``account``, ``drive_file_id``, ``colab_link``).

    Returns:
        tuple: ``(records, stats)`` - kept cell records and a report row.
    """
    cells = nb.get("cells", [])
    stats, seen, records = new_stats(meta, len(cells)), set(), []
    for index, cell in enumerate(cells):
        cleaned = clean_cell(cell)
        stats["images_removed"] += cleaned["n_images"]
        reason = _drop_reason(cell, cleaned, seen)
        if reason:
            stats[reason] += 1
            continue
        stats["outputs_truncated"] += cleaned["truncated"]
        stats["chars_kept"] += len(cleaned["text"]) + len(cleaned["output"])
        records.append({
            "record_id": f"{meta['notebook_id']}:{index}",
            "notebook_id": meta["notebook_id"], "kind": meta["kind"],
            "title": meta["title"], "account": meta["account"],
            "drive_file_id": meta["drive_file_id"],
            "colab_link": meta["colab_link"], "cell_index": index,
            "cell_type": cleaned["cell_type"], "text": cleaned["text"],
            "output": cleaned["output"], "is_setup": cleaned["is_setup"],
        })
    stats["cells_kept"] = len(records)
    return records, stats


def read_inventory(path=INVENTORY_FILE):
    """Read the inventory written by ``make_inventory``.

    Args:
        path: Path to ``inventory.csv``.

    Returns:
        list: Inventory rows.
    """
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def run(inventory, raw_dir=RAW_DIR, cells_file=CELLS_FILE,
        report_file=REPORT_FILE):
    """Clean all notebooks in the inventory and write the outputs.

    Args:
        inventory: Rows from :func:`read_inventory`.
        raw_dir: Folder with the raw notebooks (only read).
        cells_file: Output JSONL path.
        report_file: Output report CSV path.

    Returns:
        list: Report rows, one per notebook.
    """
    Path(cells_file).parent.mkdir(parents=True, exist_ok=True)
    report = []
    with open(cells_file, "w", encoding="utf-8") as out:
        for meta in inventory:
            with open(Path(raw_dir) / meta["local_file"],
                      encoding="utf-8") as fh:  # read-only
                nb = json.load(fh)
            records, stats = clean_notebook(nb, meta)
            for rec in records:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            report.append(stats)
    with open(report_file, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=REPORT_COLUMNS)
        writer.writeheader()
        writer.writerows(report)
    return report


def main(argv=None):
    """Command-line entry point.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inventory", default=str(INVENTORY_FILE))
    parser.add_argument("--cells-out", default=str(CELLS_FILE))
    parser.add_argument("--report-out", default=str(REPORT_FILE))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    report = run(read_inventory(args.inventory), cells_file=args.cells_out,
                 report_file=args.report_out)
    totals = {c: sum(r[c] for r in report) for c in REPORT_COLUMNS[3:]}
    logger.info("Notebooks: %d", len(report))
    for name, value in totals.items():
        logger.info("  %-20s %s", name, f"{value:,}")
    logger.info("Wrote %s and %s", args.cells_out, args.report_out)


if __name__ == "__main__":
    main()
