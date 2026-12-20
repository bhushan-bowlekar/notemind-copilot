"""Answer questions from the practice notebooks (retrieve + generate).

Usage (from the project root)::

    python -m src.models.rag "how does groupby work in pandas"
    python -m src.models.rag "what is bagging" --k 4 --kind practice
"""

import argparse
import re
import sys

from src.models.llm import stream_chat
from src.models.search import search

DEFAULT_K = 6
HISTORY_TURNS = 3

SYSTEM_PROMPT = """\
You are NoteMind Copilot. You help Bhushan revise his own practice \
notebooks on Python, SQL, machine learning, deep learning and AI.

Rules:
- Answer only from the numbered sources in the user's message. Do not use \
outside knowledge to add facts.
- Put the source number in single square brackets after each fact, like \
[1] or [2][4]. Do not use [[1]] or other citation styles.
- If the sources do not cover the question, say "My notes don't cover \
this." and, if helpful, name the closest topic that the sources do cover.
- Use simple English. Prefer short paragraphs and lists.
- When the sources contain code, show a short code example from them in \
a fenced code block.
"""

CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
DOUBLE_CITATION = re.compile(r"\[\[(\d+(?:\s*,\s*\d+)*)\]\]")
LENTICULAR_CITATION = re.compile(r"\u3010(\d+)[^\u3011]*\u3011")
MAX_HELD = 200


def _overlaps(a, b):
    """Check if two hits come from overlapping cells of one notebook.

    Args:
        a: Search hit dict.
        b: Search hit dict.

    Returns:
        bool: True if same notebook and the cell ranges overlap.
    """
    return (a["notebook_id"] == b["notebook_id"]
            and a["cell_start"] <= b["cell_end"]
            and b["cell_start"] <= a["cell_end"])


def dedupe(hits, k):
    """Drop hits that repeat cells of a better hit, keep the top ``k``.

    Args:
        hits: Search hits, best first.
        k: Number of hits to keep.

    Returns:
        list: Up to ``k`` hits with no overlapping cell ranges.
    """
    kept = []
    for hit in hits:
        if not any(_overlaps(hit, other) for other in kept):
            kept.append(hit)
        if len(kept) == k:
            break
    return kept


def retrieve(question, k=DEFAULT_K, kind=None, notebook=None,
             search_fn=search, previous=None):
    """Find the chunks that best match the question.

    Asks the vector store for ``2 * k`` hits and removes overlapping ones.
    For a follow-up (``previous`` given) it also searches with the
    previous question added, so "explain that more simply" still finds
    the right notes, and merges both lists by score.

    Args:
        question: The user's question.
        k: Number of sources to return.
        kind: Optional ``"practice"`` / ``"task"`` filter.
        notebook: Optional ``notebook_id`` filter.
        search_fn: Search function (replaced in tests).
        previous: The previous user question, or None.

    Returns:
        list: Up to ``k`` search hits, best first.
    """
    queries = [question]
    if previous:
        queries.append(f"{previous}\n{question}")
    best = {}
    for query in queries:
        for hit in search_fn(query, k=2 * k, kind=kind, notebook=notebook):
            old = best.get(hit["chunk_id"])
            if old is None or hit["score"] > old["score"]:
                best[hit["chunk_id"]] = hit
    ranked = sorted(best.values(), key=lambda h: h["score"], reverse=True)
    return dedupe(ranked, k)


def last_question(history):
    """Return the most recent user message in the history.

    Args:
        history: Earlier ``role`` / ``content`` messages.

    Returns:
        str or None: The last user question, if any.
    """
    for msg in reversed(history or []):
        if msg["role"] == "user":
            return msg["content"]
    return None


def format_sources(hits):
    """Turn hits into numbered source blocks for the prompt.

    Args:
        hits: Search hits.

    Returns:
        str: Blocks like ``[1] (cells 3-7)`` followed by the chunk text.
    """
    blocks = [f"[{n}] (cells {hit['cell_start']}-{hit['cell_end']})\n"
              f"{hit['text']}"
              for n, hit in enumerate(hits, 1)]
    return "\n\n---\n\n".join(blocks)


def build_messages(question, hits, history=None, turns=HISTORY_TURNS):
    """Build the chat messages sent to the model.

    Earlier turns are sent as plain text (without their old sources) so
    follow-up questions make sense. The new question carries the sources.

    Args:
        question: The user's question.
        hits: Retrieved hits for this question.
        history: Earlier ``role`` / ``content`` messages, oldest first.
        turns: How many earlier question/answer pairs to keep.

    Returns:
        list: Chat messages, the last one from the user.
    """
    past = [{"role": m["role"], "content": m["content"]}
            for m in (history or [])[-2 * turns:]]
    while past and past[0]["role"] != "user":
        past.pop(0)
    prompt = (f"Sources from my notebooks:\n\n{format_sources(hits)}\n\n"
              f"Question: {question}")
    return [*past, {"role": "user", "content": prompt}]


def clean_citations(text):
    """Rewrite other citation styles as ``[n]``.

    Some models write ``[[1]]`` or ``\u30101\u2020source\u3011``.

    Args:
        text: Answer text.

    Returns:
        str: Text with citations like ``[1]``.
    """
    text = LENTICULAR_CITATION.sub(r"[\1]", text)
    return DOUBLE_CITATION.sub(r"[\1]", text)


def _is_open(text):
    """Check if text ends inside an unfinished citation.

    Args:
        text: Text held back so far.

    Returns:
        bool: True if a ``[`` or ``\u3010`` is not closed yet.
    """
    return (text.count("[") > text.count("]")
            or text.count("\u3010") > text.count("\u3011"))


def tidy_stream(stream):
    """Clean citations while the answer streams.

    Text is held back only while a bracket is open (at most
    :data:`MAX_HELD` characters), so a citation split over two pieces is
    still cleaned.

    Args:
        stream: Iterator of answer pieces.

    Yields:
        str: Cleaned pieces.
    """
    held = ""
    for piece in stream:
        held += piece
        if not _is_open(held) or len(held) > MAX_HELD:
            yield clean_citations(held)
            held = ""
    if held:
        yield clean_citations(held)


def cited_numbers(answer, n_sources):
    """Find which source numbers the answer cites.

    Args:
        answer: The model's answer text.
        n_sources: How many sources were given.

    Returns:
        list: Sorted source numbers between 1 and ``n_sources``.
    """
    found = set()
    for group in CITATION.findall(answer):
        found.update(int(part) for part in group.split(","))
    return sorted(n for n in found if 1 <= n <= n_sources)


def answer(question, k=DEFAULT_K, kind=None, notebook=None, history=None,
           search_fn=search, stream_fn=stream_chat):
    """Retrieve sources and start streaming an answer.

    Args:
        question: The user's question.
        k: Number of sources.
        kind: Optional ``"practice"`` / ``"task"`` filter.
        notebook: Optional ``notebook_id`` filter.
        history: Earlier ``role`` / ``content`` messages.
        search_fn: Search function (replaced in tests).
        stream_fn: Streaming chat function (replaced in tests).

    Returns:
        tuple: ``(hits, stream)`` where ``stream`` yields answer text.
        With no hits the stream says so without calling the model.
    """
    hits = retrieve(question, k, kind, notebook, search_fn,
                    previous=last_question(history))
    if not hits:
        return hits, iter(["I found nothing in the notebooks for this "
                           "filter. Try removing the filters."])
    messages = build_messages(question, hits, history)
    return hits, tidy_stream(stream_fn(SYSTEM_PROMPT, messages))


def main(argv=None):
    """Command-line entry point.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--kind", choices=["practice", "task"])
    parser.add_argument("--notebook")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    hits, stream = answer(args.question, args.k, args.kind, args.notebook)
    text = ""
    for piece in stream:
        text += piece
        print(piece, end="", flush=True)
    print("\n\nSources:")
    cited = cited_numbers(text, len(hits))
    for n, hit in enumerate(hits, 1):
        mark = "*" if n in cited else " "
        print(f" {mark}[{n}] notebook {hit['notebook_id']} - {hit['title']}"
              f" (cells {hit['cell_start']}-{hit['cell_end']})"
              f"  {hit['colab_link']}")


if __name__ == "__main__":
    main()
