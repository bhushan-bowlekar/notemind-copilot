"""Embed the chunks and store them in a local Chroma vector store.

Reads ``data/processed/chunks.jsonl`` and writes a persistent Chroma
database to ``data/processed/chroma/``.

* Embedding model: ``BAAI/bge-small-en-v1.5`` through fastembed (ONNX, runs
  on the CPU, no API key, the notes never leave this PC). The model files are
  cached in ``data/external/fastembed_cache/``.
* Only new or changed chunks are embedded (compared by ``content_hash``);
  chunks that no longer exist are deleted. ``--rebuild`` starts from
  scratch.
* Chroma telemetry is switched off.

Usage (from the project root)::

    python -m src.features.build_embeddings
    python -m src.features.build_embeddings --rebuild
"""

import argparse
import json
import logging
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
CHUNKS_FILE = PROJECT_DIR / "data" / "processed" / "chunks.jsonl"
CHROMA_DIR = PROJECT_DIR / "data" / "processed" / "chroma"
MODEL_CACHE_DIR = PROJECT_DIR / "data" / "external" / "fastembed_cache"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "notemind_chunks"
EMBED_BATCH = 64
WRITE_BATCH = 1000

METADATA_FIELDS = ["notebook_id", "title", "kind", "section", "cell_start",
                   "cell_end", "colab_link", "account", "drive_file_id",
                   "n_tokens", "content_hash"]

logger = logging.getLogger(__name__)


def load_model():
    """Load the fastembed model (downloads it once into the cache folder).

    Returns:
        fastembed.TextEmbedding: The embedding model.
    """
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=MODEL_NAME,
                         cache_dir=str(MODEL_CACHE_DIR))


def get_collection(rebuild=False, path=CHROMA_DIR):
    """Open (or create) the Chroma collection that holds the chunks.

    Args:
        rebuild: If True, delete the collection first.
        path: Folder of the persistent Chroma database.

    Returns:
        chromadb.Collection: Collection using cosine distance.
    """
    import chromadb
    from chromadb.config import Settings

    client = chromadb.PersistentClient(
        path=str(path), settings=Settings(anonymized_telemetry=False))
    if rebuild and COLLECTION_NAME in [c.name for c in
                                       client.list_collections()]:
        client.delete_collection(COLLECTION_NAME)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"embedding_model": MODEL_NAME},
    )


def read_chunks(path=CHUNKS_FILE):
    """Read chunk records.

    Args:
        path: Path to ``chunks.jsonl``.

    Returns:
        list: Chunk records.
    """
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def chunk_metadata(chunk):
    """Pick the metadata stored next to each vector.

    Chroma accepts only str / int / float / bool values, so missing values
    become ``""``.

    Args:
        chunk: Chunk record.

    Returns:
        dict: Metadata for Chroma.
    """
    return {k: ("" if chunk.get(k) is None else chunk[k])
            for k in METADATA_FIELDS}


def plan_changes(chunks, existing):
    """Work out which chunks to embed and which stored ids to delete.

    Args:
        chunks: Current chunk records.
        existing: Dict of stored id -> stored ``content_hash``.

    Returns:
        tuple: ``(to_embed, to_delete)`` - chunk records that are new or
        changed, and stored ids that no longer exist.
    """
    current = {c["chunk_id"] for c in chunks}
    to_embed = [c for c in chunks
                if existing.get(c["chunk_id"]) != c["content_hash"]]
    to_delete = sorted(set(existing) - current)
    return to_embed, to_delete


def stored_hashes(collection):
    """Read the ``content_hash`` of every stored chunk.

    Args:
        collection: Chroma collection.

    Returns:
        dict: Stored id -> content hash.
    """
    got = collection.get(include=["metadatas"])
    return {i: (m or {}).get("content_hash", "")
            for i, m in zip(got["ids"], got["metadatas"])}


def embed_and_store(collection, model, chunks):
    """Embed chunks in batches and upsert them into Chroma.

    Args:
        collection: Chroma collection.
        model: fastembed model.
        chunks: Chunk records to embed.
    """
    for start in range(0, len(chunks), WRITE_BATCH):
        batch = chunks[start:start + WRITE_BATCH]
        texts = [c["text"] for c in batch]
        vectors = [v.tolist() for v in
                   model.passage_embed(texts, batch_size=EMBED_BATCH)]
        collection.upsert(ids=[c["chunk_id"] for c in batch],
                          embeddings=vectors, documents=texts,
                          metadatas=[chunk_metadata(c) for c in batch])
        logger.info("  embedded %d / %d", start + len(batch), len(chunks))


def main(argv=None):
    """Command-line entry point.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chunks", default=str(CHUNKS_FILE))
    parser.add_argument("--rebuild", action="store_true",
                        help="delete the collection and embed everything")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    chunks = read_chunks(args.chunks)
    collection = get_collection(rebuild=args.rebuild)
    to_embed, to_delete = plan_changes(chunks, stored_hashes(collection))
    logger.info("Chunks: %d  to embed: %d  to delete: %d",
                len(chunks), len(to_embed), len(to_delete))

    if to_delete:
        collection.delete(ids=to_delete)
    if to_embed:
        started = time.time()
        embed_and_store(collection, load_model(), to_embed)
        logger.info("Embedding took %.0f s", time.time() - started)
    logger.info("Collection %s now has %d chunks (%s)", COLLECTION_NAME,
                collection.count(), CHROMA_DIR)


if __name__ == "__main__":
    main()
