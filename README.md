# News Atlas · Newspaper Search

Explore newspaper clippings on an interactive topic map, or search by keyword and meaning. English Tesseract OCR extracts text from images in `News/`. Elasticsearch stores the full text in `articles` and the searchable passages in `article_chunks`.

Passages use 350-word windows with a 30% overlap (105 words) to carry context across boundaries. Windows that exceed the model's input limit are split into overlapping token windows. `BAAI/bge-small-en-v1.5` generates a 384-dimensional embedding for each passage.

## Setup

Use Python 3.12, Tesseract with the `eng` language pack, and a running local Elasticsearch 9.x instance at `http://localhost:9200`. To use a different endpoint, set `ELASTICSEARCH_URL` in your shell. The first embedding run downloads the BGE model if it is absent from the local cache.

```sh
python -m venv .venv-news
source .venv-news/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'elasticsearch>=9,<10' pillow pytesseract sentence-transformers 'networkx>=3.3' numpy scikit-learn threadpoolctl
mkdir -p News
```

## Add images and search

Run from the project root after placing new images in `News/`.

```sh
python incremental_pipeline.py --dry-run
python incremental_pipeline.py
python atlas.py
```

The incremental pipeline checks both indices by image filename, adds missing records, and uses stable IDs so reruns can resume a partial write. It creates the indices if needed. The dry run lists pending images without OCR, model loading, or Elasticsearch writes. Keep each image filename unique.

If your clippings are already indexed, run just `python atlas.py`. Open [News Atlas](http://127.0.0.1:8000/) once the server prints the clipping count. Restart the server after indexing more images. The map reads the existing indices and runs on loopback only.

## Explore the archive

- **Hover** over a dot to preview the scan and see connected stories. **Click or tap** to read the extracted text, open the full image, or follow a related story.
- Choose a topic to focus the graph. Drag to pan, scroll to zoom, or use the fit and pause controls. Animation starts paused if the browser prefers reduced motion.
- Press `/`, type a question or keyword, and press Enter. Matches light up on the map. **List** shows ranked matches or lets you browse the archive by date using the keyboard. Esc closes the reader or clears a filter.
- For the terminal version, run `python query_es.py`. It opens matching scans in the desktop image viewer.

Both interfaces combine keyword matches on the full OCR text with cosine nearest-neighbor matches on passage vectors using reciprocal rank fusion. The first search loads the embedding model and may take a few seconds.

## How the map works

Each dot represents a local image with an article and at least one indexed passage. The server averages each clipping's passage vectors, normalizes the result, and links the five closest positive cosine matches per clipping. Links are undirected, so popular clippings can have more than five connections and appear larger.

Louvain community detection groups the connected stories. A t-SNE projection uses both the vectors and the groups to arrange the map. Distances are approximate. Topic names come from distinctive OCR words and a small vocabulary in `atlas.py`; titles fall back to an OCR excerpt when the headline is missing. Check the scan for transcription errors.

The server computes all pairwise similarities in memory at startup. This works well for hundreds of clippings; memory use grows quadratically with the archive size.

## Change log

### 2026-12-19

- Added the local animated graph, topic filters, searchable list, scan previews, OCR reader, and related stories.
- Included `incremental_pipeline.py` to populate both indices from a fresh checkout.
- Shared search between the browser and CLI, deferred model loading until search, and fixed semantic matches disappearing when no keyword matched.
- Added offline regression tests. Run `python -m unittest test_atlas` without starting Elasticsearch.
