"""Preview or upload the parsed book passages to the configured Pinecone index."""
import argparse
from collections import Counter

from kavi import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Create/reuse the configured Pinecone index and embed/upsert passages.",
    )
    args = parser.parse_args()

    passages = load()
    counts = Counter(p.book for p in passages)
    print(f"Parsed {len(passages)} passages:")
    for book, count in sorted(counts.items()):
        print(f"  {book}: {count}")
    print("Pinecone vector ID: stable passage chunk ID (for example, dhammapada:17:223)")
    print("Metadata: chunk_id, book, book_key, translator, Gutenberg ID, chapter, section, location type")

    if not args.upload:
        print("Preview only; no cloud requests made. Re-run with --upload to embed and index.")
        return

    from cloud import Cloud

    cloud = Cloud()
    cloud.prepare(passages)
    stats = cloud.index.describe_index_stats()
    namespace = stats.namespaces.get(cloud.namespace)
    vector_count = namespace.vector_count if namespace else 0
    if vector_count != len(passages):
        raise RuntimeError(
            f"Index verification failed: expected {len(passages)} vectors, found {vector_count}"
        )
    print(
        f"Indexed and verified {vector_count} vectors in index "
        f"{cloud.name!r}, namespace {cloud.namespace!r}."
    )


if __name__ == "__main__":
    main()
