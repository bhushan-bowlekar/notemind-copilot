"""Search the notebook chunks stored in Chroma.

Usage (from the project root)::

    python -m src.models.search "how does groupby work in pandas"
    python -m src.models.search "bagging" --k 3 --kind practice
    python -m src.models.search "decorators" --notebook 18
"""

import argparse
from functools import lru_cache

from src.features.build_embeddings import get_collection, load_model


@lru_cache(maxsize=1)
def _model():
    """Load the embedding model once per process.

    Returns:
        fastembed.TextEmbedding: The embedding model.
    """
    return load_model()


@lru_cache(maxsize=1)
def _collection():
    """Open the Chroma collection once per process.

    Returns:
        chromadb.Collection: The chunk collection.
    """
    return get_collection()


def build_filter(kind=None, notebook=None):
    """Build a Chroma ``where`` filter.

    Args:
        kind: ``"practice"`` or ``"task"`` to limit results, or None.
        notebook: A ``notebook_id`` to search inside, or None.

    Returns:
        dict or None: Filter for ``collection.query``.
    """
    parts = []
    if kind:
        parts.append({"kind": kind})
    if notebook:
        parts.append({"notebook_id": str(notebook)})
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else {"$and": parts}


def search(query, k=5, kind=None, notebook=None):
    """Return the ``k`` chunks most similar to the query.

    Args:
        query: Question or keywords.
        k: Number of results.
        kind: Optional ``"practice"`` / ``"task"`` filter.
        notebook: Optional ``notebook_id`` filter.

    Returns:
        list: Dicts with ``chunk_id``, ``score`` (cosine similarity, higher
        is better), ``text`` and the chunk metadata.
    """
    vector = next(iter(_model().query_embed(query))).tolist()
    res = _collection().query(query_embeddings=[vector], n_results=k,
                              where=build_filter(kind, notebook),
                              include=["documents", "metadatas",
                                       "distances"])
    return [
        {"chunk_id": cid, "score": round(1 - dist, 4), "text": doc, **meta}
        for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0],
                                        res["metadatas"][0],
                                        res["distances"][0])
    ]


def main(argv=None):
    """Command-line entry point.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("query")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--kind", choices=["practice", "task"])
    parser.add_argument("--notebook")
    args = parser.parse_args(argv)

    for i, hit in enumerate(search(args.query, args.k, args.kind,
                                   args.notebook), 1):
        cells = f"cells {hit['cell_start']}-{hit['cell_end']}"
        print(f"\n[{i}] score {hit['score']:.3f}  notebook "
              f"{hit['notebook_id']}  {cells}  ({hit['chunk_id']})")
        print(f"    {hit['title']}"
              + (f"  >  {hit['section']}" if hit["section"] else ""))
        print(f"    {hit['colab_link']}")
        body = hit["text"].split("\n\n", 1)[-1].replace("\n", " ")
        print(f"    {body[:220]}...")


if __name__ == "__main__":
    main()
