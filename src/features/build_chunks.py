"""Group cleaned notebook cells into search-sized chunks.

Reads ``data/interim/cells.jsonl`` (from ``clean_notebooks``) and writes
``data/processed/chunks.jsonl`` with one record per chunk.

Sizes are measured in **real tokens of the embedding model's tokenizer**
(bge-small reads at most 512 tokens, and code produces far more tokens per
character than prose, so a character estimate is not safe).

Rules:

* cells are merged in order, per notebook, up to ``MAX_TOKENS`` tokens per
  chunk, header included
* a markdown heading starts a new chunk (unless the chunk so far is tiny),
  so a chunk stays on one topic
* code goes inside ```python fences, followed by ``Output:`` when the cell
  printed something
* setup-only cells (``!pip install``, ``drive.mount`` ...) are skipped
* a cell that is too long on its own is split at paragraph / line breaks
  with a small overlap
* every chunk starts with a header naming the notebook and section, so the
  embedding knows where the text comes from, and keeps the cell range and
  Colab link for citations

Usage (from the project root)::

    python -m src.features.build_chunks
"""

import argparse
import hashlib
import json
import logging
import re
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
CELLS_FILE = PROJECT_DIR / "data" / "interim" / "cells.jsonl"
CHUNKS_FILE = PROJECT_DIR / "data" / "processed" / "chunks.jsonl"

MODEL_LIMIT = 512       # bge-small reads at most this many tokens
MAX_TOKENS = 400        # target size of a whole chunk (header included)
MIN_TOKENS = 80         # below this a heading does not start a new chunk
OVERLAP_CHARS = 200     # carried over when one long cell is split
SEPARATOR = "\n\n"
SEP_TOKENS = 1          # allowance for each separator between blocks

HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(?P<title>.+?)\s*#*\s*$",
                        re.MULTILINE)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Token counting                                                              #
# --------------------------------------------------------------------------- #
def load_token_counter():
    """Return a function that counts tokens with the bge tokenizer.

    Uses the ``tokenizer.json`` that fastembed keeps in its cache folder;
    if the model was never downloaded, it is downloaded first.

    Returns:
        callable: ``count(text) -> int`` (special tokens included).
    """
    from tokenizers import Tokenizer

    from src.features.build_embeddings import MODEL_CACHE_DIR, load_model

    files = sorted(Path(MODEL_CACHE_DIR).rglob("tokenizer.json"))
    if not files:
        load_model()
        files = sorted(Path(MODEL_CACHE_DIR).rglob("tokenizer.json"))
    tokenizer = Tokenizer.from_file(str(files[0]))
    tokenizer.no_truncation()
    return lambda text: len(tokenizer.encode(text).ids)


# --------------------------------------------------------------------------- #
# Small helpers                                                               #
# --------------------------------------------------------------------------- #
def first_heading(text):
    """Return the first markdown heading in a text, without the ``#``.

    Args:
        text: Markdown text.

    Returns:
        str: Heading text, or ``""`` when there is none.
    """
    m = HEADING_RE.search(text)
    return m.group("title").strip() if m else ""


def starts_with_heading(text):
    """Return True if the first non-empty line is a markdown heading.

    Args:
        text: Markdown text.

    Returns:
        bool: True for cells like ``# Pandas groupby``.
    """
    return bool(HEADING_RE.match(text.lstrip("\n")))


def _cut_line(line, max_tokens, count):
    """Cut one over-long line into parts that fit ``max_tokens``.

    Args:
        line: The line.
        max_tokens: Token limit per part.
        count: Token counting function.

    Returns:
        list: Line parts.
    """
    parts = []
    while line and count(line) > max_tokens:
        size = max(1, int(len(line) * max_tokens / count(line)) - 1)
        while size > 1 and count(line[:size]) > max_tokens:
            size = int(size * 0.9)
        parts.append(line[:size])
        line = line[size:]
    if line:
        parts.append(line)
    return parts


def split_text(text, max_tokens, count, overlap=OVERLAP_CHARS):
    """Split a long text into pieces of at most ``max_tokens`` tokens.

    Splits at blank lines first, then at line breaks, and only cuts inside a
    line when one line alone is too long. Each piece after the first starts
    with the last ``overlap`` characters of the previous piece (the overlap
    is shortened if the piece would get too long).

    Args:
        text: Text to split.
        max_tokens: Maximum tokens per piece, overlap included.
        count: Token counting function.
        overlap: Characters repeated from the previous piece.

    Returns:
        list: Text pieces; ``[text]`` when it already fits.
    """
    if count(text) <= max_tokens:
        return [text]
    tail_tokens = count(text[-overlap:]) if overlap else 0
    budget = max(1, max_tokens - min(tail_tokens, max_tokens // 4))
    units = []
    for para in text.split("\n\n"):
        if count(para) <= budget:
            units.append(para)
        else:
            units.extend(_pack_lines(para, budget, count))

    pieces, current = [], ""
    for unit in units:
        joined = f"{current}\n\n{unit}" if current else unit
        if current and count(joined) > budget:
            pieces.append(current)
            current = unit
        else:
            current = joined
    if current:
        pieces.append(current)
    return _add_overlap(pieces, max_tokens, count, overlap)


def _pack_lines(para, budget, count):
    """Split one long paragraph into parts of whole lines.

    Lines stay joined with a single newline (so code keeps its layout);
    a line that is too long alone is cut with :func:`_cut_line`.

    Args:
        para: Paragraph text (no blank lines inside).
        budget: Token limit per part.
        count: Token counting function.

    Returns:
        list: Parts of the paragraph.
    """
    parts, current = [], ""
    for line in para.split("\n"):
        for piece in _cut_line(line, budget, count) or [""]:
            joined = f"{current}\n{piece}" if current else piece
            if current and count(joined) > budget:
                parts.append(current)
                current = piece
            else:
                current = joined
    if current:
        parts.append(current)
    return parts


def _add_overlap(pieces, max_tokens, count, overlap):
    """Prefix every piece after the first with the end of the previous one.

    Args:
        pieces: Text pieces without overlap.
        max_tokens: Token limit per piece.
        count: Token counting function.
        overlap: Characters to repeat.

    Returns:
        list: Pieces with overlap where it fits.
    """
    if not overlap:
        return pieces
    out = [pieces[0]]
    for prev, piece in zip(pieces, pieces[1:]):
        tail = prev[-overlap:].lstrip()
        while tail and count(f"{tail}\n{piece}") > max_tokens:
            tail = tail[len(tail) // 2:]
        out.append(f"{tail}\n{piece}" if tail else piece)
    return out


def format_code(code, output=""):
    """Wrap code in a ```python fence and add its output.

    Args:
        code: Code cell source.
        output: Cleaned output text (may be empty).

    Returns:
        str: Formatted block.
    """
    block = f"```python\n{code}\n```"
    return f"{block}\nOutput:\n{output}" if output else block


def cell_blocks(record, max_tokens, count):
    """Turn one cleaned cell into one or more text blocks.

    Long markdown is split at paragraph breaks; long code is split at line
    breaks and every piece gets its own fence. The output is attached to the
    last piece (or becomes its own block if it does not fit).

    Args:
        record: One record from ``cells.jsonl``.
        max_tokens: Maximum tokens per block.
        count: Token counting function.

    Returns:
        list: Text blocks, each at most ``max_tokens`` tokens.
    """
    if record["cell_type"] == "markdown":
        return split_text(record["text"], max_tokens, count)
    fence = count(format_code("")) + 1
    pieces = split_text(record["text"], max_tokens - fence, count)
    blocks = [format_code(p) for p in pieces[:-1]]
    output = record.get("output", "")
    last = format_code(pieces[-1], output)
    if output and count(last) > max_tokens:
        blocks.append(format_code(pieces[-1]))
        blocks.extend(split_text(f"Output:\n{output}", max_tokens, count))
    else:
        blocks.append(last)
    return blocks


def chunk_header(meta, section):
    """Build the header line(s) put in front of every chunk.

    Args:
        meta: Notebook metadata (``notebook_id``, ``title``).
        section: Current section heading (may be empty).

    Returns:
        str: e.g. ``Notebook 185 – Version Control\\nSection: Git basics``.
    """
    header = f"Notebook {meta['notebook_id']} – {meta['title']}"
    return f"{header}\nSection: {section}" if section else header


# --------------------------------------------------------------------------- #
# Chunking                                                                    #
# --------------------------------------------------------------------------- #
class _ChunkBuilder:
    """Collects blocks for one notebook and emits finished chunks."""

    def __init__(self, meta, count, max_tokens):
        """Start an empty builder.

        Args:
            meta: First cell record of the notebook (carries the metadata).
            count: Token counting function.
            max_tokens: Token limit per chunk, header included.
        """
        self.meta, self.count, self.max_tokens = meta, count, max_tokens
        self.chunks = []
        self.section = ""
        self._reset()

    def _reset(self):
        """Clear the chunk that is being built."""
        self.blocks, self.cells, self.chunk_section = [], [], ""
        self.tokens = 0

    def header_tokens(self, section):
        """Count the tokens of the header for a section.

        Args:
            section: Section heading (may be empty).

        Returns:
            int: Header tokens plus one separator.
        """
        return self.count(chunk_header(self.meta, section)) + SEP_TOKENS

    def body_budget(self, section):
        """Return how many body tokens fit next to the header.

        Args:
            section: Section heading (may be empty).

        Returns:
            int: Token budget for the body.
        """
        return max(MIN_TOKENS, self.max_tokens - self.header_tokens(section))

    def add(self, block, cell_index):
        """Add a block, flushing first when the chunk would get too big.

        Args:
            block: Text block that fits :meth:`body_budget`.
            cell_index: Original notebook cell index of the block.
        """
        block_tokens = self.count(block)
        section = self.chunk_section if self.blocks else self.section
        if self.blocks and (self.tokens + SEP_TOKENS + block_tokens
                            > self.body_budget(section)):
            self.flush()
        if not self.blocks:
            self.chunk_section = self.section
        self.tokens += block_tokens + (SEP_TOKENS if self.blocks else 0)
        self.blocks.append(block)
        self.cells.append(cell_index)

    def flush(self):
        """Turn the collected blocks into a chunk record."""
        if not self.blocks:
            return
        m = self.meta
        text = (chunk_header(m, self.chunk_section) + SEPARATOR
                + SEPARATOR.join(self.blocks))
        self.chunks.append({
            "chunk_id": f"{m['notebook_id']}#{len(self.chunks)}",
            "notebook_id": m["notebook_id"], "title": m["title"],
            "kind": m["kind"], "section": self.chunk_section,
            "cell_start": min(self.cells), "cell_end": max(self.cells),
            "colab_link": m["colab_link"], "account": m["account"],
            "drive_file_id": m["drive_file_id"], "text": text,
            "n_tokens": self.count(text),
            "content_hash": hashlib.md5(text.encode("utf-8")).hexdigest(),
        })
        self._reset()


def chunk_notebook(records, count, max_tokens=MAX_TOKENS):
    """Build chunks for one notebook.

    Args:
        records: Cleaned cell records of one notebook, in cell order.
        count: Token counting function.
        max_tokens: Token limit per chunk, header included.

    Returns:
        list: Chunk records for that notebook.
    """
    builder = _ChunkBuilder(records[0], count, max_tokens)
    for rec in records:
        if rec.get("is_setup"):
            continue
        if rec["cell_type"] == "markdown" and starts_with_heading(rec["text"]):
            if builder.tokens >= MIN_TOKENS:
                builder.flush()
            builder.section = first_heading(rec["text"])
            if not builder.blocks:
                builder.chunk_section = builder.section
        budget = builder.body_budget(builder.section)
        for block in cell_blocks(rec, budget, count):
            builder.add(block, rec["cell_index"])
    builder.flush()
    return builder.chunks


def read_cells(path=CELLS_FILE):
    """Read cleaned cells grouped by notebook, keeping file order.

    Args:
        path: Path to ``cells.jsonl``.

    Returns:
        dict: ``notebook_id`` -> list of cell records.
    """
    notebooks = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            notebooks.setdefault(rec["notebook_id"], []).append(rec)
    return notebooks


def build_chunks(notebooks, count, max_tokens=MAX_TOKENS):
    """Chunk every notebook.

    Args:
        notebooks: Output of :func:`read_cells`.
        count: Token counting function.
        max_tokens: Token limit per chunk, header included.

    Returns:
        list: All chunk records.
    """
    chunks = []
    for records in notebooks.values():
        chunks.extend(chunk_notebook(records, count, max_tokens))
    return chunks


def write_chunks(chunks, path=CHUNKS_FILE):
    """Write chunk records to JSONL.

    Args:
        chunks: Chunk records.
        path: Output path.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")


def main(argv=None):
    """Command-line entry point.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cells", default=str(CELLS_FILE))
    parser.add_argument("--out", default=str(CHUNKS_FILE))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    notebooks = read_cells(args.cells)
    chunks = build_chunks(notebooks, load_token_counter())
    write_chunks(chunks, args.out)

    sizes = sorted(c["n_tokens"] for c in chunks)
    over = sum(s > MODEL_LIMIT for s in sizes)
    logger.info("Notebooks: %d  chunks: %d", len(notebooks), len(chunks))
    logger.info("Tokens per chunk: median %d, max %d, over %d: %d",
                sizes[len(sizes) // 2], sizes[-1], MODEL_LIMIT, over)
    if over:
        logger.warning("%d chunks are longer than the model limit", over)
    logger.info("Wrote %s", args.out)


if __name__ == "__main__":
    main()
