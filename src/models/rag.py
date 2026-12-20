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

REWRITE_PROMPT = """\
You rewrite follow-up questions for a search engine over study notebooks.
Given a short chat and a follow-up message, write ONE standalone question \
that keeps the exact topic from the chat (for example replace "that algo" \
with the algorithm's name). If the follow-up is already standalone, \
return it unchanged. Output only the question, nothing else.
"""
REWRITE_ANSWER_CHARS = 600
MAX_QUESTION_CHARS = 300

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
             search_fn=search):
    """Find the chunks that best match the question.

    Asks the vector store for ``2 * k`` hits and removes overlapping ones.

    Args:
        question: The (standalone) question to search for.
        k: Number of sources to return.
        kind: Optional ``"practice"`` / ``"task"`` filter.
        notebook: Optional ``notebook_id`` filter.
        search_fn: Search function (replaced in tests).

    Returns:
        list: Up to ``k`` search hits, best first.
    """
    return dedupe(search_fn(question, k=2 * k, kind=kind,
                            notebook=notebook), k)


def _rewrite_request(question, history, turns):
    """Write the chat and the follow-up as one message for rewriting.

    Args:
        question: The follow-up message.
        history: Earlier ``role`` / ``content`` messages.
        turns: How many earlier question/answer pairs to show.

    Returns:
        str: Text like ``User: ...`` / ``Assistant: ...`` / ``Follow-up:``.
    """
    lines = []
    for msg in history[-2 * turns:]:
        text = msg["content"]
        if msg["role"] == "assistant":
            text = text[:REWRITE_ANSWER_CHARS]
        lines.append(f"{msg['role'].title()}: {text}")
    return "Chat:\n" + "\n\n".join(lines) + f"\n\nFollow-up: {question}"


def rewrite_question(question, history, stream_fn=stream_chat, turns=2):
    """Turn a follow-up into a standalone question.

    "what that algo means" after a CART question becomes something like
    "What does the CART algorithm mean?". Without history, or if the
    rewrite fails, the question is returned unchanged.

    Args:
        question: The user's message.
        history: Earlier ``role`` / ``content`` messages.
        stream_fn: Streaming chat function (replaced in tests).
        turns: How many earlier question/answer pairs to use.

    Returns:
        str: A standalone question.
    """
    if not history:
        return question
    try:
        reply = "".join(stream_fn(REWRITE_PROMPT, [{
            "role": "user",
            "content": _rewrite_request(question, history, turns)}]))
    except Exception:  # a failed rewrite must not stop the answer
        return question
    lines = [line.strip() for line in reply.strip().splitlines()
             if line.strip()]
    if not lines:
        return question
    text = re.sub(r"^(standalone )?question:\s*", "",
                  lines[0].strip("\"'* "),
                  flags=re.IGNORECASE).strip("\"'* ")
    return text if 0 < len(text) <= MAX_QUESTION_CHARS else question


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


def same_question(a, b):
    """Check if two questions match, ignoring case and punctuation.

    Args:
        a: First question.
        b: Second question.

    Returns:
        bool: True if only case, spaces or punctuation differ.
    """
    def norm(text):
        return re.sub(r"\W+", "", text.lower())
    return norm(a) == norm(b)


def build_messages(question, hits, history=None, turns=HISTORY_TURNS,
                   standalone=None):
    """Build the chat messages sent to the model.

    Earlier turns are sent as plain text (without their old sources) so
    follow-up questions make sense. The new question carries the sources.

    Args:
        question: The user's question.
        hits: Retrieved hits for this question.
        history: Earlier ``role`` / ``content`` messages, oldest first.
        turns: How many earlier question/answer pairs to keep.
        standalone: The rewritten question, added as "Meaning" when it
            differs from ``question``.

    Returns:
        list: Chat messages, the last one from the user.
    """
    past = [{"role": m["role"], "content": m["content"]}
            for m in (history or [])[-2 * turns:]]
    while past and past[0]["role"] != "user":
        past.pop(0)
    asked = f"Question: {question}"
    if standalone and not same_question(standalone, question):
        asked += f"\n(Meaning: {standalone})"
    prompt = (f"Sources from my notebooks:\n\n{format_sources(hits)}\n\n"
              f"{asked}")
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

    A follow-up is first rewritten as a standalone question, which is
    used for the search and shown to the model as the meaning.

    Args:
        question: The user's question.
        k: Number of sources.
        kind: Optional ``"practice"`` / ``"task"`` filter.
        notebook: Optional ``notebook_id`` filter.
        history: Earlier ``role`` / ``content`` messages.
        search_fn: Search function (replaced in tests).
        stream_fn: Streaming chat function (replaced in tests).

    Returns:
        tuple: ``(hits, stream, query)`` where ``stream`` yields answer
        text and ``query`` is the question that was searched. With no
        hits the stream says so without calling the model.
    """
    query = rewrite_question(question, history, stream_fn)
    hits = retrieve(query, k, kind, notebook, search_fn)
    if not hits:
        return hits, iter(["I found nothing in the notebooks for this "
                           "filter. Try removing the filters."]), query
    messages = build_messages(question, hits, history, standalone=query)
    return hits, tidy_stream(stream_fn(SYSTEM_PROMPT, messages)), query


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

    hits, stream, _ = answer(args.question, args.k, args.kind, args.notebook)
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
