"""Tests for notebook name parsing (make_inventory) and cleaning
(clean_notebooks)."""

import pytest

from src.data.clean_notebooks import (IMAGE_MARKER, TRUNCATED_NOTE,
                                      clean_markdown, clean_notebook,
                                      clean_outputs, html_to_text,
                                      is_setup_cell, strip_images)
from src.data.make_inventory import (assign_notebook_ids, notebook_stats,
                                     parse_notebook_name)

PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAf"


# --------------------------------------------------------------------------- #
# Name parsing                                                                #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name, expected_id, expected_title", [
    ("Bhushan practice 1.ipynb", "1", "Practice 1"),
    ("Bhushan_Practice_2.ipynb", "2", "Practice 2"),
    ("bhushan-practice-1.ipynb", "1", "Practice 1"),
    ("Bhushan practice 6a_Session 1 to session 5.ipynb", "6a",
     "Session 1 to session 5"),
    ("Bhushan Practice 133A_Session on Handling Missing values.ipynb",
     "133a", "Session on Handling Missing values"),
    ("Bhushan practice 53_part_b.ipynb", "53b", "Practice 53b"),
    ("11.Bhushan practice 185_Session 11 on MLOps.ipynb", "185",
     "Session 11 on MLOps"),
    ("Bhushan practice 193 & 194_Session 17 on MLflow.ipynb", "193-194",
     "Session 17 on MLflow"),
    ("Bhushan practice 151 session 1 on capstone.ipynb", "151",
     "session 1 on capstone"),
    ("Bhushan practice 74_Session on transactions", "74",
     "Session on transactions"),
])
def test_parse_practice_names(name, expected_id, expected_title):
    """Practice file names in all their spellings give the right id and
    title."""
    info = parse_notebook_name(name)
    assert info["kind"] == "practice"
    assert info["base_id"] == expected_id
    assert info["title"] == expected_title


@pytest.mark.parametrize("name, expected_id", [
    ("Bhushan task1 _solution practice by me.ipynb", "task-1"),
    ("Bhushan task11(b)_solution practice by me.ipynb", "task-11b"),
    ("Bhushan practice task-23-solutions.ipynb", "task-23"),
    ("Bhushan practice Session-29-Task.ipynb", "task-29"),
    ("Bhushan practice session task 19 solution by me tasks.ipynb",
     "task-19"),
])
def test_parse_task_names(name, expected_id):
    """Task-solution files are recognised as tasks with their number."""
    info = parse_notebook_name(name)
    assert info["kind"] == "task"
    assert info["base_id"] == expected_id


def test_assign_notebook_ids_makes_duplicates_unique():
    """Two files that parse to the same id get ``-2`` on the second one."""
    entries = [
        {"base_id": "task-6", "drive_name": "Bhushan task6_solution.ipynb"},
        {"base_id": "task-6", "drive_name": "Bhushan _task-6-session.ipynb"},
        {"base_id": "7", "drive_name": "Bhushan practice 7.ipynb"},
    ]
    ids = {e["drive_name"]: e["notebook_id"]
           for e in assign_notebook_ids(entries)}
    assert ids["Bhushan _task-6-session.ipynb"] == "task-6"
    assert ids["Bhushan task6_solution.ipynb"] == "task-6-2"
    assert ids["Bhushan practice 7.ipynb"] == "7"


def test_notebook_stats_flags_image_only():
    """A notebook with pasted images and almost no text is image-only."""
    nb = {"cells": [
        {"cell_type": "markdown", "source": [f"![a]({PNG})"]},
        {"cell_type": "markdown", "source": "short note"},
        {"cell_type": "code", "source": ""},
    ]}
    stats = notebook_stats(nb)
    assert stats["n_images"] == 1
    assert stats["n_empty"] == 1
    assert stats["text_chars"] == len("short note")
    assert stats["image_only"] is True


# --------------------------------------------------------------------------- #
# Markdown cleaning                                                           #
# --------------------------------------------------------------------------- #
def test_strip_images_replaces_markdown_and_html_images():
    """Markdown images, <img> tags and bare data URIs become markers."""
    text = f"See ![x]({PNG}) and <img src='{PNG}'> and {PNG}"
    cleaned, n = strip_images(text)
    assert n == 3
    assert "base64" not in cleaned
    assert cleaned.count(IMAGE_MARKER) == 3


def test_html_to_text_handles_br_links_and_tables():
    """<br>, links and tables are turned into readable plain text."""
    html = ("line one<br>line two "
            "<a href='https://x.org'>docs</a>"
            "<table><tr><th>a</th><th>b</th></tr>"
            "<tr><td>1</td><td>2</td></tr></table>")
    text = html_to_text(html)
    assert "line one\nline two" in text
    assert "docs (https://x.org)" in text
    assert "a | b" in text and "1 | 2" in text
    assert "<" not in text


def test_html_to_text_leaves_plain_markdown_alone():
    """Text without HTML tags (e.g. maths with <) is returned unchanged."""
    text = "if $a < b$ then **bold** and `x<y`"
    assert html_to_text(text) == text


def test_clean_markdown_keeps_code_fences_untouched():
    """HTML-looking text inside ``` fences is not converted."""
    src = "Intro<br>text\n```html\n<div>keep me</div>\n```\n\n\n\nend"
    cleaned, n = clean_markdown(src)
    assert n == 0
    assert "<div>keep me</div>" in cleaned
    assert "Intro\ntext" in cleaned
    assert "\n\n\n" not in cleaned


# --------------------------------------------------------------------------- #
# Code and outputs                                                            #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("src, expected", [
    ("!pip install pandas\n!pip install numpy", True),
    ("from google.colab import drive\ndrive.mount('/content/drive')", True),
    ("# setup\nimport warnings\nwarnings.filterwarnings('ignore')", True),
    ("!pip install pandas\nimport pandas as pd", False),
    ("print('hello')", False),
    ("", False),
])
def test_is_setup_cell(src, expected):
    """Only cells made entirely of setup lines are flagged."""
    assert is_setup_cell(src) is expected


def test_clean_outputs_keeps_text_and_drops_noise():
    """Stream text, plain results and errors are kept; images, HTML and
    figure reprs are dropped."""
    outputs = [
        {"output_type": "stream", "text": ["hello\n"]},
        {"output_type": "execute_result",
         "data": {"text/plain": ["42"], "text/html": ["<b>42</b>"]}},
        {"output_type": "display_data",
         "data": {"image/png": "AAAA",
                  "text/plain": ["<Figure size 640x480>"]}},
        {"output_type": "error", "ename": "ValueError", "evalue": "bad",
         "traceback": ["\x1b[31mlong traceback\x1b[0m"]},
    ]
    text, truncated = clean_outputs(outputs)
    assert text == "hello\n42\nValueError: bad"
    assert truncated is False


def test_clean_outputs_truncates_long_output():
    """Output longer than the limit is cut and marked."""
    outputs = [{"output_type": "stream", "text": "x" * 50}]
    text, truncated = clean_outputs(outputs, max_chars=10)
    assert truncated is True
    assert text == "x" * 10 + TRUNCATED_NOTE


# --------------------------------------------------------------------------- #
# Whole notebook                                                              #
# --------------------------------------------------------------------------- #
META = {"notebook_id": "185", "kind": "practice", "title": "MLOps",
        "account": "drive_44", "drive_file_id": "abc123",
        "colab_link": "https://colab.research.google.com/drive/abc123"}


def test_clean_notebook_drops_empty_image_only_and_duplicates():
    """Empty, image-only and repeated cells are dropped and counted; kept
    cells carry their original index and notebook metadata."""
    nb = {"cells": [
        {"cell_type": "markdown", "source": "# Title"},          # 0 keep
        {"cell_type": "code", "source": "   "},                   # 1 empty
        {"cell_type": "markdown", "source": f"![i]({PNG})"},      # 2 image
        {"cell_type": "code", "source": "print(1)",               # 3 keep
         "outputs": [{"output_type": "stream", "text": "1"}]},
        {"cell_type": "markdown", "source": "# Title"},           # 4 dup
        {"cell_type": "raw", "source": "raw text"},               # 5 skip
    ]}
    records, stats = clean_notebook(nb, META)

    assert [r["cell_index"] for r in records] == [0, 3]
    assert records[1]["record_id"] == "185:3"
    assert records[1]["output"] == "1"
    assert records[0]["colab_link"] == META["colab_link"]
    assert stats["cells_total"] == 6
    assert stats["cells_kept"] == 2
    assert stats["empty_dropped"] == 2
    assert stats["image_only_dropped"] == 1
    assert stats["duplicates_dropped"] == 1
    assert stats["images_removed"] == 1


def test_clean_notebook_does_not_modify_input():
    """The raw notebook dict is left exactly as it was."""
    nb = {"cells": [{"cell_type": "markdown",
                     "source": [f"text ![i]({PNG})"]}]}
    before = repr(nb)
    clean_notebook(nb, META)
    assert repr(nb) == before
