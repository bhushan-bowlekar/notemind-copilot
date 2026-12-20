"""NoteMind Copilot: chat with your practice notebooks.

Run from the project root::

    streamlit run app.py
"""

import uuid

import streamlit as st

from src.models import llm, rag, search

st.set_page_config(page_title="NoteMind Copilot",
                   page_icon=":material/menu_book:")

SUGGESTIONS = {
    ":blue[:material/table_chart:] Pandas groupby":
        "How does groupby work in pandas?",
    ":green[:material/forest:] Bagging vs boosting":
        "What is the difference between bagging and boosting?",
    ":orange[:material/database:] SQL joins":
        "Explain the types of SQL joins with an example.",
    ":violet[:material/hub:] LangGraph basics":
        "What is LangGraph and how do I build a simple graph?",
}
KINDS = {"All": None, "Practice": "practice", "Task": "task"}


@st.cache_resource(show_spinner="Loading the notebook index...")
def load_index():
    """Load the embedding model and Chroma collection once.

    Returns:
        int: Number of chunks in the collection.
    """
    search._model()
    return search._collection().count()


@st.cache_resource(show_spinner=False)
def load_llm():
    """Read the LLM settings and create the client once.

    Returns:
        tuple: ``(settings, client)``.
    """
    settings = llm.get_settings()
    return settings, llm.make_client(settings)


def source_rows(hits, text):
    """Make the source list stored with an answer.

    Args:
        hits: Retrieved hits.
        text: The answer text (to see which sources it cites).

    Returns:
        list: Dicts with the source number, cited flag and hit fields.
    """
    cited = set(rag.cited_numbers(text, len(hits)))
    return [{"n": n, "cited": n in cited, **hit}
            for n, hit in enumerate(hits, 1)]


def show_sources(sources, show_text):
    """Draw the sources of one answer.

    Args:
        sources: List from :func:`source_rows`.
        show_text: Also show the retrieved chunk text.
    """
    if not sources:
        return
    used = [s for s in sources if s["cited"]] or sources
    with st.expander(f"Sources ({len(used)})",
                     icon=":material/menu_book:"):
        for s in used:
            name = s["section"]
            name = name if len(name) <= 60 else name[:57] + "..."
            section = f" · {name}" if name else ""
            st.markdown(
                f"**[{s['n']}]** Notebook {s['notebook_id']} – "
                f"{s['title']}{section} · cells "
                f"{s['cell_start']}–{s['cell_end']} · "
                f"[Open in Colab]({s['colab_link']})")
        if show_text:
            st.divider()
            st.caption("All retrieved chunks")
            for s in sources:
                st.markdown(f"**[{s['n']}]** score {s['score']:.3f} · "
                            f"`{s['chunk_id']}`")
                st.code(s["text"], language=None, wrap_lines=True)


def new_chat():
    """Clear the conversation."""
    st.session_state.messages = []


messages = st.session_state.setdefault("messages", [])

with st.sidebar:
    st.button("New chat", icon=":material/edit_square:", width="stretch",
              on_click=new_chat)
    st.subheader("Search filters")
    kind_label = st.segmented_control("Notebook type", list(KINDS),
                                      default="All")
    notebook = st.text_input("Notebook id",
                             placeholder="e.g. 185 or task-11b",
                             help="Search inside one notebook only.")
    k = st.slider("Sources per answer", 3, 10, rag.DEFAULT_K)
    show_text = st.toggle("Show retrieved chunks")

st.title("NoteMind Copilot", anchor=False)

try:
    n_chunks = load_index()
    settings, client = load_llm()
except Exception as err:  # show setup problems in the UI
    st.error(f"Setup problem: {err}", icon=":material/error:")
    st.stop()

with st.sidebar:
    st.caption(f"{n_chunks:,} chunks · {settings['LLM_PROVIDER']} · "
               f"{llm.model_name(settings)}")

for msg in messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        show_sources(msg.get("sources"), show_text)

prompt = st.chat_input("Ask about your notebooks", submit_mode="disable")

if not messages:
    st.caption("Answers come only from your practice notebooks, "
               "with links back to the cells.")
    chips = st.empty()
    picked = chips.pills("Try asking", list(SUGGESTIONS),
                         label_visibility="collapsed")
    if picked and not prompt:
        prompt = SUGGESTIONS[picked]
    if prompt:
        chips.empty()

if prompt:
    history = list(messages)
    messages.append({"id": uuid.uuid4().hex, "role": "user",
                     "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            with st.status("Searching your notebooks", type="step") as box:
                hits, stream, query = rag.answer(
                    prompt, k=k, kind=KINDS[kind_label or "All"],
                    notebook=notebook.strip() or None, history=history,
                    stream_fn=lambda system, msgs: llm.stream_chat(
                        system, msgs, settings, client))
                ids = ", ".join(dict.fromkeys(h["notebook_id"]
                                              for h in hits))
                label = f"Found {len(hits)} sources" + (
                    f" in notebooks {ids}" if ids else "")
                if not rag.same_question(query, prompt):
                    label = f"Searched “{query}” · {label}"
                box.update(label=label, state="complete")
            text = st.write_stream(stream, cursor=":primary[▍]")
        except Exception as err:  # keep the chat usable
            messages.pop()
            st.error(f"Could not get an answer: {err}",
                     icon=":material/error:")
            st.stop()
        sources = source_rows(hits, text)
        show_sources(sources, show_text)
    messages.append({"id": uuid.uuid4().hex, "role": "assistant",
                     "content": text, "sources": sources})
