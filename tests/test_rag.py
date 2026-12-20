"""Tests for the RAG answer code and the LLM provider layer.

No network: search and chat clients are replaced with small fakes.
"""

from types import SimpleNamespace

import groq
import httpx
import pytest

from src.models import llm, rag


def hit(nid, start, end, text="body"):
    """Make a fake search hit.

    Args:
        nid: Notebook id.
        start: First cell index.
        end: Last cell index.
        text: Chunk text.

    Returns:
        dict: Hit with the fields rag.py uses.
    """
    return {"chunk_id": f"{nid}#{start}", "notebook_id": nid,
            "cell_start": start, "cell_end": end, "text": text,
            "title": f"Bhushan practice {nid}", "section": "",
            "colab_link": f"https://colab/{nid}", "score": 0.9}


def settings(**over):
    """Make LLM settings without reading ``.env``.

    Args:
        **over: Values to override.

    Returns:
        dict: Settings dict like :func:`llm.get_settings` returns.
    """
    return {**llm.DEFAULTS, **over}


# ---- dedupe / retrieve ------------------------------------------------

def test_dedupe_drops_overlapping_cells_of_same_notebook():
    """A hit sharing cells with a better hit is removed."""
    hits = [hit("1", 0, 5), hit("1", 4, 8), hit("2", 0, 5)]
    assert [h["chunk_id"] for h in rag.dedupe(hits, 5)] == ["1#0", "2#0"]


def test_dedupe_keeps_neighbours_that_do_not_overlap():
    """Next-door chunks of one notebook are both kept."""
    hits = [hit("1", 0, 3), hit("1", 4, 8)]
    assert len(rag.dedupe(hits, 5)) == 2


def test_dedupe_stops_at_k():
    """No more than ``k`` hits are returned."""
    hits = [hit(str(i), 0, 1) for i in range(10)]
    assert len(rag.dedupe(hits, 3)) == 3


def test_retrieve_asks_for_double_and_passes_filters():
    """retrieve() fetches 2*k hits with the given filters."""
    calls = {}

    def fake_search(q, k, kind, notebook):
        calls.update(q=q, k=k, kind=kind, notebook=notebook)
        return [hit(str(i), 0, 1) for i in range(k)]

    out = rag.retrieve("q", k=4, kind="task", notebook="7",
                       search_fn=fake_search)
    assert calls == {"q": "q", "k": 8, "kind": "task", "notebook": "7"}
    assert len(out) == 4


HISTORY = [{"role": "user", "content": "cart algorithm in which notebook"},
           {"role": "assistant", "content": "Notebook 129 [1]. " + "x" * 900}]


def fake_rewriter(reply):
    """Make a fake stream function that answers with ``reply``.

    Args:
        reply: Text the fake model returns.

    Returns:
        function: ``(system, messages)`` -> iterator, recording its calls
        in ``.calls``.
    """
    def stream(system, messages):
        stream.calls.append((system, messages))
        return iter([reply])
    stream.calls = []
    return stream


def test_rewrite_question_without_history_skips_the_model():
    """A first question is used as it is, with no model call."""
    fake = fake_rewriter("should not be used")
    assert rag.rewrite_question("what is cart", [], fake) == "what is cart"
    assert fake.calls == []


def test_rewrite_question_uses_chat_and_trims_long_answers():
    """The rewrite sees the chat, with long answers cut short."""
    fake = fake_rewriter("What does the CART algorithm mean?")
    out = rag.rewrite_question("what that algo means", HISTORY, fake)
    assert out == "What does the CART algorithm mean?"
    system, messages = fake.calls[0]
    assert system == rag.REWRITE_PROMPT
    content = messages[0]["content"]
    assert "User: cart algorithm in which notebook" in content
    assert content.endswith("Follow-up: what that algo means")
    assert "x" * (rag.REWRITE_ANSWER_CHARS + 1) not in content


@pytest.mark.parametrize("reply, expected", [
    ('Question: "What is CART?"\n\nextra line', "What is CART?"),
    ("**Standalone question: What is CART?**", "What is CART?"),
    ("   ", "what that algo means"),
    ("y" * 400, "what that algo means"),
])
def test_rewrite_question_cleans_or_rejects_reply(reply, expected):
    """Labels and quotes are removed; empty or huge replies are ignored."""
    out = rag.rewrite_question("what that algo means", HISTORY,
                               fake_rewriter(reply))
    assert out == expected


def test_rewrite_question_falls_back_on_error():
    """If the rewrite call fails, the original question is used."""
    def broken(system, messages):
        raise RuntimeError("network down")

    assert rag.rewrite_question("q", HISTORY, broken) == "q"


def test_same_question_ignores_case_and_punctuation():
    """Only real wording changes count as a different question."""
    assert rag.same_question("how does groupby work",
                             "How does groupby work?")
    assert not rag.same_question("what that algo means",
                                 "What does the CART algorithm mean?")


# ---- prompt building --------------------------------------------------

def test_format_sources_numbers_blocks():
    """Sources are numbered from 1 with their cell range."""
    text = rag.format_sources([hit("1", 0, 2, "A"), hit("2", 3, 4, "B")])
    assert text.startswith("[1] (cells 0-2)\nA")
    assert "[2] (cells 3-4)\nB" in text


def test_build_messages_puts_sources_in_last_user_message():
    """The question and sources go in the final user message."""
    msgs = rag.build_messages("what?", [hit("1", 0, 1, "chunk")])
    assert len(msgs) == 1
    assert msgs[0]["role"] == "user"
    assert "chunk" in msgs[0]["content"]
    assert msgs[0]["content"].endswith("Question: what?")


def test_build_messages_keeps_last_turns_and_starts_with_user():
    """Only recent history is kept, starting on a user turn."""
    history = []
    for i in range(5):
        history += [{"role": "user", "content": f"q{i}", "id": "x"},
                    {"role": "assistant", "content": f"a{i}",
                     "sources": []}]
    msgs = rag.build_messages("new", [hit("1", 0, 1)], history, turns=2)
    assert [m["content"] for m in msgs[:-1]] == ["q3", "a3", "q4", "a4"]
    assert all(set(m) == {"role", "content"} for m in msgs)


def test_build_messages_drops_leading_assistant_turn():
    """History cut in the middle never starts with the assistant."""
    history = [{"role": "user", "content": "q0"},
               {"role": "assistant", "content": "a0"},
               {"role": "user", "content": "q1"}]
    msgs = rag.build_messages("new", [hit("1", 0, 1)], history, turns=1)
    assert msgs[0]["role"] == "user"


def test_cited_numbers_reads_single_and_grouped_citations():
    """[1], [2][4] and [3, 5] are all found; out-of-range is ignored."""
    text = "a [1] b [2][4] c [3, 5] d [9]"
    assert rag.cited_numbers(text, 5) == [1, 2, 3, 4, 5]


def test_clean_citations_fixes_double_and_lenticular_styles():
    """[[1]] and the gpt-oss bracket style become [1]."""
    text = "a [[1]] b \u30102\u2020source\u3011 c [[3, 4]] d [5]"
    assert rag.clean_citations(text) == "a [1] b [2] c [3, 4] d [5]"


def test_tidy_stream_cleans_citation_split_over_pieces():
    """A citation cut across stream pieces is still cleaned."""
    pieces = ["Fact ", "[", "[1", "]] more ", "text [", "2]."]
    assert "".join(rag.tidy_stream(pieces)) == "Fact [1] more text [2]."


def test_tidy_stream_does_not_hold_text_forever():
    """An unclosed bracket releases text after MAX_HELD characters."""
    pieces = ["[ open"] + ["x" * 50] * 6
    out = list(rag.tidy_stream(pieces))
    assert len(out) > 1
    assert "".join(out) == "".join(pieces)


# ---- answer -----------------------------------------------------------

def test_answer_streams_from_model_with_system_prompt():
    """answer() sends the system prompt and returns the hits."""
    seen = {}

    def fake_stream(system, messages):
        seen.update(system=system, messages=messages)
        yield "Hello [1]"

    hits, stream, query = rag.answer(
        "q", k=2, search_fn=lambda *a, **kw: [hit("1", 0, 1)],
        stream_fn=fake_stream)
    assert "".join(stream) == "Hello [1]"
    assert seen["system"] == rag.SYSTEM_PROMPT
    assert len(hits) == 1
    assert query == "q"
    assert "Meaning" not in seen["messages"][-1]["content"]


def test_answer_without_hits_skips_the_model():
    """No hits means a fixed message and no model call."""
    def boom(*args):
        raise AssertionError("model should not be called")

    hits, stream, _ = rag.answer("q", search_fn=lambda *a, **kw: [],
                                 stream_fn=boom)
    assert hits == []
    assert "nothing" in "".join(stream)


def test_answer_follow_up_searches_rewritten_question():
    """A follow-up searches the rewrite and shows it as the meaning."""
    searched = []
    sent = []

    def fake_search(q, k, kind, notebook):
        searched.append(q)
        return [hit("129", 0, 1)]

    def fake_stream(system, messages):
        sent.append((system, messages))
        if system == rag.REWRITE_PROMPT:
            return iter(["What does the CART algorithm mean?"])
        return iter(["CART is ... [1]"])

    hits, stream, query = rag.answer("what that algo means",
                                     history=HISTORY,
                                     search_fn=fake_search,
                                     stream_fn=fake_stream)
    assert "".join(stream) == "CART is ... [1]"
    assert query == searched[0] == "What does the CART algorithm mean?"
    last = sent[-1][1][-1]["content"]
    assert last.endswith("Question: what that algo means\n"
                         "(Meaning: What does the CART algorithm mean?)")


# ---- llm providers ----------------------------------------------------

def test_get_settings_rejects_unknown_provider(monkeypatch):
    """A typo in LLM_PROVIDER gives a clear error."""
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    with pytest.raises(ValueError):
        llm.get_settings()


def test_get_settings_defaults_to_groq(monkeypatch):
    """Without LLM_PROVIDER the provider is Groq."""
    monkeypatch.setattr(llm, "load_dotenv", lambda *a, **kw: None)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert llm.get_settings()["LLM_PROVIDER"] == "groq"


def test_make_client_needs_groq_key(monkeypatch):
    """A missing GROQ_API_KEY is reported before any request."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        llm.make_client(settings())


def groq_chunk(text):
    """Make a fake Groq streaming chunk.

    Args:
        text: Delta text (may be None).

    Returns:
        SimpleNamespace: Object shaped like a Groq chunk.
    """
    delta = SimpleNamespace(content=text)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)])


class FakeGroq:
    """Fake Groq client that can fail with 429 for some models."""

    def __init__(self, limited=()):
        """Set which models answer with a rate-limit error.

        Args:
            limited: Model names that raise ``groq.RateLimitError``.
        """
        self.limited = set(limited)
        self.calls = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        """Record the call and return a fake stream.

        Args:
            **kwargs: Request options.

        Returns:
            list: Fake chunks.
        """
        self.calls.append(kwargs)
        if kwargs["model"] in self.limited:
            request = httpx.Request("POST", "https://api.groq.com")
            raise groq.RateLimitError(
                "rate limited", response=httpx.Response(429,
                                                        request=request),
                body=None)
        return [groq_chunk("Hi "), groq_chunk(None),
                groq_chunk(kwargs["model"])]


def test_groq_stream_sends_system_prompt_and_joins_text():
    """The system prompt goes first and None deltas are skipped."""
    client = FakeGroq()
    out = "".join(llm.stream_chat("SYS", [{"role": "user",
                                           "content": "q"}],
                                  settings(), client))
    assert out == "Hi openai/gpt-oss-120b"
    call = client.calls[0]
    assert call["messages"][0] == {"role": "system", "content": "SYS"}
    assert call["stream"] is True
    assert call["reasoning_effort"] == "low"


def test_groq_falls_back_on_rate_limit():
    """A 429 on the main model retries on the fallback model."""
    client = FakeGroq(limited={"openai/gpt-oss-120b"})
    out = "".join(llm.stream_chat("S", [], settings(), client))
    assert out == "Hi openai/gpt-oss-20b"
    assert [c["model"] for c in client.calls] == [
        "openai/gpt-oss-120b", "openai/gpt-oss-20b"]


def test_groq_raises_when_all_models_are_limited():
    """If the fallback is limited too, the error is raised."""
    client = FakeGroq(limited={"openai/gpt-oss-120b",
                               "openai/gpt-oss-20b"})
    with pytest.raises(groq.RateLimitError):
        "".join(llm.stream_chat("S", [], settings(), client))


def test_groq_skips_reasoning_effort_for_other_models():
    """Non gpt-oss models get no reasoning_effort option."""
    client = FakeGroq()
    "".join(llm.stream_chat("S", [], settings(GROQ_MODEL="llama-x"),
                            client))
    assert "reasoning_effort" not in client.calls[0]


def test_ollama_stream():
    """Ollama chunks are joined and the model name is passed."""
    seen = {}

    def chat(**kwargs):
        seen.update(kwargs)
        return [{"message": {"content": "a"}},
                {"message": {"content": ""}},
                {"message": {"content": "b"}}]

    client = SimpleNamespace(chat=chat)
    out = "".join(llm.stream_chat("S", [], settings(LLM_PROVIDER="ollama"),
                                  client))
    assert out == "ab"
    assert seen["model"] == "llama3.2"
    assert seen["messages"][0]["role"] == "system"


class FakeClaudeStream:
    """Fake ``client.beta.messages.stream`` context manager."""

    def __init__(self, stop_reason, **kwargs):
        """Store the stop reason and request options.

        Args:
            stop_reason: Stop reason of the final message.
            **kwargs: Request options.
        """
        self.kwargs = kwargs
        self.text_stream = iter(["x", "y"])
        self.final = SimpleNamespace(stop_reason=stop_reason)

    def __enter__(self):
        """Enter the context.

        Returns:
            FakeClaudeStream: Itself.
        """
        return self

    def __exit__(self, *exc):
        """Leave the context.

        Args:
            *exc: Exception info.

        Returns:
            bool: False, so errors are not swallowed.
        """
        return False

    def get_final_message(self):
        """Return the final message.

        Returns:
            SimpleNamespace: Object with ``stop_reason``.
        """
        return self.final


@pytest.mark.parametrize("stop_reason, expected", [
    ("end_turn", "xy"),
    ("refusal", "xy\n\n_The model declined to answer this question._"),
])
def test_anthropic_stream(stop_reason, expected):
    """Claude text is streamed and a refusal adds a short note."""
    made = []

    def stream(**kwargs):
        made.append(FakeClaudeStream(stop_reason, **kwargs))
        return made[-1]

    client = SimpleNamespace(
        beta=SimpleNamespace(messages=SimpleNamespace(stream=stream)))
    out = "".join(llm.stream_chat(
        "S", [{"role": "user", "content": "q"}],
        settings(LLM_PROVIDER="anthropic"), client))
    assert out == expected
    kwargs = made[0].kwargs
    assert kwargs["model"] == "claude-opus-5-5"
    assert kwargs["system"] == "S"
    assert kwargs["fallbacks"] == "default"
