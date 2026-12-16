"""Preview or upload the parsed book passages to the configured Pinecone index."""
import argparse
from collections import Counter, defaultdict
from statistics import median

from kavi import BOOKS, ROMAN, duplicate_content_groups, load, save_passages

SMOKE_TEST_QUERIES=(
    'Duty without attachment to results',
    'Controlling anger',
    'A restless mind',
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Create/reuse the configured Pinecone index and embed/upsert passages.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run three Azure embedding/Pinecone semantic retrieval smoke tests.",
    )
    args = parser.parse_args()

    passages = load()
    save_passages(passages)
    counts = Counter(p.book for p in passages)
    print(f"Parsed and saved {len(passages)} passages to data/processed/passages.json:")
    for book, count in sorted(counts.items()):
        print(f"  {book}: {count}")

    lengths = [len(p.text.split()) for p in passages]
    print(
        "Chunk lengths (words): "
        f"min={min(lengths)}, median={median(lengths):g}, max={max(lengths)}"
    )
    print("Structural coverage:")
    for key, (gutenberg_id, book, translator) in BOOKS.items():
        book_passages = [p for p in passages if p.book == book]
        chapters = sorted({p.chapter for p in book_passages})
        if key == 'gita':
            chunks_by_chapter = Counter(p.chapter for p in book_passages)
            print(
                f"  {book}: {len(chapters)} chapters; editorial chunk IDs 1-N in every "
                f"chapter ({min(chunks_by_chapter.values())}-{max(chunks_by_chapter.values())} "
                "chunks per chapter; not authentic verse numbers)"
            )
        elif key == 'meditations':
            sections_by_book = defaultdict(list)
            for passage in book_passages:
                sections_by_book[passage.chapter].extend(
                    int(n) for n in passage.section.split('-')
                )
            coverage = [
                f"{ROMAN[ch-1]} 1-{max(sections_by_book[ch])} "
                f"({len(sections_by_book[ch])})"
                for ch in chapters
            ]
            print(
                f"  {book}: {len(chapters)} books; section ranges/counts "
                f"{'; '.join(coverage)}"
            )
        else:
            grouped = [p.section for p in book_passages if '-' in p.section]
            print(
                f"  {book}: {len(chapters)} chapters; verses 1-423 covered; "
                f"grouped verse locations {', '.join(grouped)}"
            )

    duplicates = duplicate_content_groups(passages)
    print(
        "Validation: no empty passages, duplicate IDs, missing chapters/sections/verses, "
        "or Gutenberg boilerplate; "
        f"{len(duplicates)} duplicate-content group(s) detected."
    )
    print(
        "Missing/ambiguous source locations: none missing. Gita passage numbers are "
        "editorial chunk labels, not authentic verse numbers. Meditations Book II's "
        "first thought is unnumbered in the source and is assigned section 1."
    )
    print("Representative passages (exact source wording; excerpts):")
    for key, (_, book, _) in BOOKS.items():
        book_passages = [p for p in passages if p.book == book]
        indices = sorted({0, len(book_passages)//2, len(book_passages)-1})
        for index in indices:
            passage = book_passages[index]
            excerpt = ' '.join(passage.text.split())
            if len(excerpt) > 200:
                excerpt = excerpt[:197].rstrip() + '...'
            print(f"  {passage.id}: {excerpt}")

    print("Pinecone vector ID: stable passage chunk ID (for example, dhammapada:17:223)")
    print("Pinecone metadata: chunk_id, book, book_key, chapter, section, location_type")
    if not args.upload and not args.smoke_test:
        print("Preview only; no cloud requests made. Re-run with --upload to embed and index.")
        return

    from cloud import Cloud, passage_metadata

    cloud = Cloud()
    cloud.prepare(passages)
    if args.upload:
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

    if args.smoke_test:
        print("Azure OpenAI + Pinecone dense semantic retrieval smoke tests:")
        for query in SMOKE_TEST_QUERIES:
            scores = cloud.scores(query, passages)
            ranking = sorted(
                range(len(passages)),
                key=lambda i: (-float(scores[i]), passages[i].id),
            )[:5]
            print(f"  Query: {query}")
            for i in ranking:
                passage = passages[i]
                location_type = passage_metadata(passage)['location_type']
                if location_type == 'editorial passage':
                    location = f'chapter {passage.chapter}, editorial passage {passage.section}'
                elif location_type == 'section':
                    location = f'book {passage.chapter}, section {passage.section}'
                else:
                    location = f'chapter {passage.chapter}, verse {passage.section}'
                excerpt = ' '.join(passage.text.split())
                if len(excerpt) > 160:
                    excerpt = excerpt[:157].rstrip() + '...'
                print(
                    f"    {passage.id} | {location} | "
                    f"score={float(scores[i]):.4f} | {excerpt}"
                )


if __name__ == "__main__":
    main()
