"""Tests for chunking (build_chunks), change detection (build_embeddings)
and retrieval scoring (evaluate_retrieval / search)."""

from src.features.build_chunks import (cell_blocks, chunk_notebook,
                                       first_heading, split_text,
                                       starts_with_heading)
from src.features.build_embeddings import chunk_metadata, plan_changes
from src.models.evaluate_retrieval import first_hit_rank, score
from src.models.search import build_filter


def count(text):
    """Fake token counter for tests: 1 character = 1 token."""
    return len(text)


def cell(index, text, cell_type="markdown", output="", is_setup=False):
    """Build a cleaned-cell record like the ones in ``cells.jsonl``."""
    return {"notebook_id": "185", "title": "Version Control",
            "kind": "practice", "account": "drive_44",
            "drive_file_id": "abc", "colab_link": "https://colab/abc",
            "cell_index": index, "cell_type": cell_type, "text": text,
            "output": output, "is_setup": is_setup}


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #
def test_heading_helpers():
    """Headings are found with or without leading blank lines."""
    assert first_heading("intro\n## Git basics\nmore") == "Git basics"
    assert starts_with_heading("\n# Title") is True
    assert starts_with_heading("text first\n# Title") is False
    assert first_heading("no heading here") == ""


def test_split_text_keeps_short_text_whole():
    """Text under the limit is returned as one piece."""
    assert split_text("short", 100, count) == ["short"]


def test_split_text_splits_at_paragraphs_with_overlap():
    """Long text is split at blank lines, every piece (overlap included)
    stays within the token limit and later pieces repeat the end of the
    previous one."""
    paras = [f"paragraph {i} " + "x" * 40 for i in range(6)]
    pieces = split_text("\n\n".join(paras), 120, count, overlap=10)
    assert len(pieces) > 1
    assert all(count(p) <= 120 for p in pieces)
    assert pieces[1].startswith(pieces[0][-10:].lstrip())


def test_split_text_cuts_one_very_long_line():
    """A single line longer than the limit is cut into parts that fit."""
    pieces = split_text("y" * 250, 100, count, overlap=0)
    assert "".join(pieces) == "y" * 250
    assert all(count(p) <= 100 for p in pieces)


def test_split_text_uses_the_given_counter():
    """The limit is in tokens of the counter, not characters: with a
    counter that sees 2 tokens per character, pieces get half as long."""
    double = lambda t: 2 * len(t)  # noqa: E731
    pieces = split_text("z" * 300, 100, double, overlap=0)
    assert all(double(p) <= 100 for p in pieces)
    assert "".join(pieces) == "z" * 300


def test_cell_blocks_wraps_code_and_output():
    """Code is fenced as python and its output follows."""
    blocks = cell_blocks(cell(1, "print(1)", "code", output="1"), 400, count)
    assert blocks == ["```python\nprint(1)\n```\nOutput:\n1"]


def test_cell_blocks_splits_long_code_into_fenced_pieces():
    """Every piece of a long code cell has its own fence and fits."""
    code = "\n".join(f"x{i} = {i}  # " + "c" * 60 for i in range(60))
    blocks = cell_blocks(cell(1, code, "code"), 400, count)
    assert len(blocks) > 1
    assert all(b.startswith("```python\n") and b.endswith("```")
               for b in blocks)
    assert all(count(b) <= 400 for b in blocks)


def test_cell_blocks_moves_long_output_to_own_block():
    """Output that does not fit next to the code gets its own block(s)."""
    rec = cell(1, "print('x' * 500)", "code", output="x" * 500)
    blocks = cell_blocks(rec, 200, count)
    assert blocks[0] == "```python\nprint('x' * 500)\n```"
    assert blocks[1].startswith("Output:")
    assert all(count(b) <= 200 for b in blocks)


def test_split_text_keeps_code_lines_together():
    """Splitting long code keeps single newlines between lines (no blank
    lines are added inside the code)."""
    code = "\n".join(f"line_{i} = {i}" for i in range(40))
    pieces = split_text(code, 120, count, overlap=0)
    assert len(pieces) > 1
    assert all("\n\n" not in p for p in pieces)
    assert "\n".join(pieces) == code


# --------------------------------------------------------------------------- #
# Chunking a notebook                                                         #
# --------------------------------------------------------------------------- #
def test_chunk_notebook_merges_small_cells_and_adds_header():
    """Small cells are merged into one chunk with a notebook/section
    header and the right cell range and metadata."""
    records = [cell(0, "# Git basics"), cell(1, "git init creates a repo"),
               cell(2, "git status", "code", output="On branch master")]
    chunks = chunk_notebook(records, count, 1000)
    assert len(chunks) == 1
    c = chunks[0]
    assert c["chunk_id"] == "185#0"
    assert c["text"].startswith(
        "Notebook 185 – Version Control\nSection: Git basics\n\n")
    assert (c["cell_start"], c["cell_end"]) == (0, 2)
    assert c["colab_link"] == "https://colab/abc"
    assert "Output:\nOn branch master" in c["text"]
    assert c["n_tokens"] == count(c["text"])


def test_chunk_notebook_starts_new_chunk_at_heading():
    """A heading after enough text starts a new chunk with its section."""
    records = [cell(0, "# Part A"), cell(1, "a" * 400),
               cell(2, "# Part B"), cell(3, "b" * 50)]
    chunks = chunk_notebook(records, count, 1000)
    assert [c["section"] for c in chunks] == ["Part A", "Part B"]
    assert chunks[1]["cell_start"] == 2


def test_chunk_notebook_keeps_tiny_section_with_next():
    """A heading right after very little text does not create a tiny
    chunk."""
    records = [cell(0, "# Title"), cell(1, "# Sub"), cell(2, "text")]
    assert len(chunk_notebook(records, count, 1000)) == 1


def test_chunk_notebook_never_exceeds_token_limit_and_skips_setup():
    """Whole chunks (header included) stay within the token limit, long
    cells are split, and setup cells are left out."""
    records = [cell(0, "!pip install x", "code", is_setup=True)] + [
        cell(i, f"note {i} " + "z" * 300) for i in range(1, 20)] + [
        cell(20, "\n".join("w" * 80 for _ in range(30)))]
    chunks = chunk_notebook(records, count, 500)
    assert len(chunks) > 1
    assert all(count(c["text"]) <= 500 for c in chunks)
    assert all("pip install" not in c["text"] for c in chunks)
    assert chunks[0]["cell_start"] == 1


# --------------------------------------------------------------------------- #
# Embedding bookkeeping and retrieval scoring                                 #
# --------------------------------------------------------------------------- #
def test_plan_changes_embeds_only_new_or_changed():
    """Unchanged chunks are skipped; removed ones are deleted."""
    chunks = [{"chunk_id": "1#0", "content_hash": "same"},
              {"chunk_id": "1#1", "content_hash": "new"},
              {"chunk_id": "2#0", "content_hash": "x"}]
    existing = {"1#0": "same", "1#1": "old", "9#0": "gone"}
    to_embed, to_delete = plan_changes(chunks, existing)
    assert [c["chunk_id"] for c in to_embed] == ["1#1", "2#0"]
    assert to_delete == ["9#0"]


def test_chunk_metadata_has_no_none_values():
    """Chroma only accepts simple values, so None becomes ''."""
    meta = chunk_metadata({"notebook_id": "5", "section": None})
    assert meta["section"] == "" and meta["notebook_id"] == "5"
    assert None not in meta.values()


def test_build_filter():
    """Filters combine with $and only when both are given."""
    assert build_filter() is None
    assert build_filter(kind="task") == {"kind": "task"}
    assert build_filter("practice", 18) == {
        "$and": [{"kind": "practice"}, {"notebook_id": "18"}]}


def test_first_hit_rank_and_score():
    """Ranks and hit@k / MRR are computed from the first correct result."""
    assert first_hit_rank(["3", "18", "18"], {"18"}) == 2
    assert first_hit_rank(["3"], {"18"}) == 0
    result = score([1, 2, 0, 6])
    assert result["hit@1"] == 0.25
    assert result["hit@5"] == 0.5
    assert abs(result["mrr@10"] - (1 + 0.5 + 1 / 6) / 4) < 1e-9
