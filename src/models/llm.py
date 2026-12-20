"""Talk to the chat model that writes the answers.

One setting in ``.env`` picks the provider::

    LLM_PROVIDER=groq        # default, free cloud API (needs GROQ_API_KEY)
    LLM_PROVIDER=ollama      # free, runs on this computer (needs Ollama)
    LLM_PROVIDER=anthropic   # Claude, paid (needs ANTHROPIC_API_KEY or
                             # ``ant auth login``)

Every provider is used the same way: :func:`stream_chat` takes a system
prompt plus chat messages and yields the answer text piece by piece.
"""

import os

from dotenv import find_dotenv, load_dotenv

PROVIDERS = ("groq", "ollama", "anthropic")

DEFAULTS = {
    "LLM_PROVIDER": "groq",
    "GROQ_MODEL": "openai/gpt-oss-120b",
    "GROQ_FALLBACK_MODEL": "openai/gpt-oss-20b",
    "GROQ_REASONING_EFFORT": "low",
    "OLLAMA_MODEL": "llama3.2",
    "ANTHROPIC_MODEL": "claude-opus-5-5",
    "ANTHROPIC_EFFORT": "low",
}

MAX_TOKENS = 2048
FALLBACK_BETA = "server-side-fallback-2026-07-01"


def get_settings():
    """Read the LLM settings from the environment and ``.env``.

    Returns:
        dict: One value for every key in :data:`DEFAULTS`.

    Raises:
        ValueError: If ``LLM_PROVIDER`` is not a known provider.
    """
    load_dotenv(find_dotenv(usecwd=True))
    settings = {key: os.getenv(key) or value
                for key, value in DEFAULTS.items()}
    settings["LLM_PROVIDER"] = settings["LLM_PROVIDER"].strip().lower()
    if settings["LLM_PROVIDER"] not in PROVIDERS:
        raise ValueError(f"LLM_PROVIDER must be one of {PROVIDERS}, "
                         f"got {settings['LLM_PROVIDER']!r}")
    return settings


def model_name(settings):
    """Return the main model name for the chosen provider.

    Args:
        settings: Dict from :func:`get_settings`.

    Returns:
        str: Model name shown in the app.
    """
    key = {"groq": "GROQ_MODEL", "ollama": "OLLAMA_MODEL",
           "anthropic": "ANTHROPIC_MODEL"}[settings["LLM_PROVIDER"]]
    return settings[key]


def make_client(settings):
    """Create the SDK client for the chosen provider.

    Args:
        settings: Dict from :func:`get_settings`.

    Returns:
        object: A ``groq.Groq``, ``ollama.Client`` or
        ``anthropic.Anthropic`` client.

    Raises:
        RuntimeError: If ``GROQ_API_KEY`` is missing for Groq.
    """
    provider = settings["LLM_PROVIDER"]
    if provider == "groq":
        import groq
        if not os.getenv("GROQ_API_KEY"):
            raise RuntimeError("GROQ_API_KEY is not set. Add it to the "
                               ".env file in the project root.")
        return groq.Groq()
    if provider == "ollama":
        import ollama
        return ollama.Client()
    import anthropic
    return anthropic.Anthropic()


def _groq_extra(model, settings):
    """Extra request options for Groq reasoning models.

    Args:
        model: Groq model name.
        settings: Dict from :func:`get_settings`.

    Returns:
        dict: ``reasoning_effort`` for gpt-oss models, else empty.
    """
    if model.startswith("openai/gpt-oss"):
        return {"reasoning_effort": settings["GROQ_REASONING_EFFORT"]}
    return {}


def _stream_groq(client, system, messages, settings):
    """Stream an answer from Groq, switching to the fallback model on 429.

    Args:
        client: ``groq.Groq`` client.
        system: System prompt.
        messages: Chat messages (``role`` / ``content`` dicts).
        settings: Dict from :func:`get_settings`.

    Yields:
        str: Pieces of the answer.
    """
    import groq
    models = [settings["GROQ_MODEL"]]
    if settings["GROQ_FALLBACK_MODEL"] not in models:
        models.append(settings["GROQ_FALLBACK_MODEL"])
    full = [{"role": "system", "content": system}, *messages]
    for i, model in enumerate(models):
        try:
            stream = client.chat.completions.create(
                model=model, messages=full, stream=True,
                max_completion_tokens=MAX_TOKENS,
                **_groq_extra(model, settings))
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
            return
        except groq.RateLimitError:
            if i == len(models) - 1:
                raise


def _stream_ollama(client, system, messages, settings):
    """Stream an answer from a local Ollama model.

    Args:
        client: ``ollama.Client``.
        system: System prompt.
        messages: Chat messages (``role`` / ``content`` dicts).
        settings: Dict from :func:`get_settings`.

    Yields:
        str: Pieces of the answer.
    """
    full = [{"role": "system", "content": system}, *messages]
    for chunk in client.chat(model=settings["OLLAMA_MODEL"],
                             messages=full, stream=True):
        text = chunk["message"]["content"]
        if text:
            yield text


def _stream_anthropic(client, system, messages, settings):
    """Stream an answer from Claude.

    Uses the server-side refusal fallback, so a declined request is retried
    on another model automatically.

    Args:
        client: ``anthropic.Anthropic`` client.
        system: System prompt.
        messages: Chat messages (``role`` / ``content`` dicts).
        settings: Dict from :func:`get_settings`.

    Yields:
        str: Pieces of the answer.
    """
    with client.beta.messages.stream(
            model=settings["ANTHROPIC_MODEL"], max_tokens=MAX_TOKENS,
            system=system, messages=messages,
            output_config={"effort": settings["ANTHROPIC_EFFORT"]},
            betas=[FALLBACK_BETA], fallbacks="default") as stream:
        yield from stream.text_stream
        final = stream.get_final_message()
    if final.stop_reason == "refusal":
        yield "\n\n_The model declined to answer this question._"


STREAMERS = {"groq": _stream_groq, "ollama": _stream_ollama,
             "anthropic": _stream_anthropic}


def stream_chat(system, messages, settings=None, client=None):
    """Stream an answer from the configured provider.

    Args:
        system: System prompt.
        messages: Chat messages (``role`` / ``content`` dicts), the last one
            from the user.
        settings: Optional dict from :func:`get_settings`.
        client: Optional client from :func:`make_client` (reuse it to save
            time).

    Yields:
        str: Pieces of the answer.
    """
    settings = settings or get_settings()
    client = client or make_client(settings)
    yield from STREAMERS[settings["LLM_PROVIDER"]](client, system,
                                                   messages, settings)
