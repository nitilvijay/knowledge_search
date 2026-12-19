"""Add missing OCR and BGE embeddings to the newspaper search indices."""

import argparse
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pytesseract
from elasticsearch import BadRequestError, ConflictError, Elasticsearch
from elasticsearch.helpers import scan, streaming_bulk
from PIL import Image, ImageOps

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DIMENSIONS = 384
NEWS = Path("News")
ARTICLES = "articles"
CHUNKS = "article_chunks"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".gif"}
MAPPINGS = {
    ARTICLES: {
        "body": {"type": "text"},
        "date": {"type": "date"},
        "headline": {"type": "text"},
        "img_path": {"type": "keyword"},
    },
    CHUNKS: {
        "image_name": {"type": "keyword"},
        "img_path": {"type": "keyword"},
        "chunk_id": {"type": "integer"},
        "chunk_count": {"type": "integer"},
        "text": {"type": "text"},
        "embedding": {
            "type": "dense_vector",
            "dims": DIMENSIONS,
            "index": True,
            "similarity": "cosine",
        },
    },
}


def inventory(es, images, dry_run):
    articles = {}
    chunks = {}
    for index, properties in MAPPINGS.items():
        if not es.indices.exists(index=index):
            if not dry_run:
                try:
                    es.indices.create(index=index, mappings={"properties": properties})
                except BadRequestError as exc:
                    if exc.error != "resource_already_exists_exception":
                        raise
            if dry_run:
                continue

        mappings = es.indices.get_mapping(index=index)[index]["mappings"]["properties"]
        if index == CHUNKS:
            vector = mappings.get("embedding", {})
            if (vector.get("type"), vector.get("dims"), vector.get("index", True),
                    vector.get("similarity", "cosine")) != (
                        "dense_vector", DIMENSIONS, True, "cosine"
                    ):
                raise ValueError(f"{CHUNKS}.embedding must be an indexed {DIMENSIONS}-dimensional cosine vector")

        fields = ["img_path", "body"] if index == ARTICLES else [
            "img_path", "image_name", "chunk_id", "chunk_count"
        ]
        query = {"_source": fields}
        if index == CHUNKS:
            query["query"] = {"exists": {"field": "embedding"}}
        for hit in scan(es, index=index, query=query):
            source = hit["_source"]
            name = Path(source.get("img_path") or source.get("image_name") or "").name
            if name not in images:
                continue
            if index == ARTICLES:
                articles[name] = source
            else:
                chunks.setdefault(name, []).append(source)

    return articles, chunks


def complete_chunks(rows):
    if not rows:
        return False
    if any("chunk_count" not in row for row in rows):
        return True  # The original pipeline did not record the expected chunk count.
    return {row["chunk_id"] for row in rows} == set(range(rows[0]["chunk_count"]))


def ocr(path):
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original)
        return pytesseract.image_to_string(image, lang="eng", timeout=120).strip()


def chunk_text(body, model):
    words = body.split()
    size = 350
    stride = 245
    for start in range(0, len(words), stride):
        end = start + size
        text = " ".join(words[start:end])
        # Keep the original word windows and subdivide any that exceed BGE's token limit.
        windows = model.tokenizer(
            text,
            max_length=model.max_seq_length,
            truncation=True,
            stride=int((model.max_seq_length - model.tokenizer.num_special_tokens_to_add()) * 0.30),
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
        )["offset_mapping"]
        if len(windows) == 1:
            yield text
        else:
            for offsets in windows:
                spans = [(left, right) for left, right in offsets if right > left]
                yield text[spans[0][0]:spans[-1][1]]
        if end >= len(words):
            break


def store_chunks(es, model, path, img_path, body):
    texts = list(chunk_text(body, model))
    vectors = model.encode(texts)
    actions = (
        {
            "_op_type": "create",
            "_index": CHUNKS,
            "_id": f"news:{path.name}:{number}",
            "_source": {
                "img_path": img_path,
                "image_name": path.name,
                "chunk_id": number,
                "chunk_count": len(texts),
                "text": text,
                "embedding": vector.tolist(),
            },
        }
        for number, (text, vector) in enumerate(zip(texts, vectors, strict=True))
    )
    created = 0
    for ok, item in streaming_bulk(es, actions, raise_on_error=False):
        result = item["create"]
        if ok:
            created += 1
        elif result["status"] != 409:
            raise RuntimeError(f"Chunk write failed: {result['error']}")
    return created


def store_article(es, path, img_path, body):
    document = {"headline": "", "body": body, "img_path": img_path}
    match = re.search(r"(?<!\d)\d{8}(?!\d)", path.name)
    if match:
        try:
            document["date"] = datetime.strptime(match[0], "%Y%m%d").date().isoformat()
        except ValueError:
            pass  # An invalid filename date is left unset.
    try:
        es.create(index=ARTICLES, id=f"news:{path.name}", document=document)
    except ConflictError:
        return 0
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="list missing records without OCR or writes")
    args = parser.parse_args()
    images = {path.name: path for path in sorted(NEWS.iterdir()) if path.is_file() and path.suffix.lower() in EXTENSIONS}
    es = Elasticsearch(os.getenv("ELASTICSEARCH_URL", "http://localhost:9200"), request_timeout=60)
    es.info()
    articles, chunks = inventory(es, images, args.dry_run)
    pending = []
    for name, path in images.items():
        article = articles.get(name)
        rows = chunks.get(name, [])
        needs_text = article is None
        needs_chunks = not complete_chunks(rows)
        if needs_text or needs_chunks:
            img_path = (article or (rows[0] if rows else {})).get("img_path") or str(path)
            pending.append((path, img_path, article, needs_chunks))
            if args.dry_run:
                missing = "OCR text and embeddings" if needs_text and needs_chunks else (
                    "OCR text" if needs_text else "embeddings"
                )
                print(f"{path.name}: {missing}")

    print(f"{len(pending)} of {len(images)} images need indexing", flush=True)
    if args.dry_run or not pending:
        return 0

    model = None
    if any(needs_chunks for _, _, _, needs_chunks in pending):
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(MODEL_NAME)

    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    failed = []
    article_count = chunk_count = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {path: pool.submit(ocr, path) for path, _, article, _ in pending if article is None}
        for path, img_path, article, needs_chunks in pending:
            try:
                body = futures[path].result() if article is None else article.get("body", "").strip()
                if not body:
                    raise ValueError("no OCR text")
                added_chunks = store_chunks(es, model, path, img_path, body) if needs_chunks else 0
                chunk_count += added_chunks
                added_articles = store_article(es, path, img_path, body) if article is None else 0
                article_count += added_articles
                print(f"{path.name}: added {added_articles} article, {added_chunks} chunks", flush=True)
            except Exception as exc:
                print(f"{path.name}: {exc}", file=sys.stderr, flush=True)
                failed.append(path.name)

    es.indices.refresh(index=[ARTICLES, CHUNKS])
    print(f"Added {article_count} articles and {chunk_count} chunks. Failed images: {len(failed)}.")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
