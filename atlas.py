"""Local, read-only browser for the newspaper indices."""

import json
import mimetypes
import re
import textwrap
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit

import networkx as nx
import numpy as np
from elasticsearch.helpers import scan
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits

from query_es import ARTICLE_INDEX, CHUNK_INDEX, es, search

ROOT = Path(__file__).resolve().parent
NEWS = ROOT / "News"
ADDRESS = ("127.0.0.1", 8000)
SEARCH_LOCK = Lock()

# These hints only name communities after clustering. Unfamiliar topics use OCR terms.
LABELS = {
    "AI & Software": "openai openal chatgpt google anthropic microsoft software",
    "Energy & EVs": "battery batteries electric vehicles electricity solar lithium",
    "Markets & Investing": "investors stocks equity markets returns funds investment",
    "Cybersecurity": "cyber hackers hacking cybersecurity malware",
    "Food & Nutrition": "sugar food foods drinks nutrition diets protein",
    "Health & Pharma": "drugs drug pharma pharmaceutical medicines lilly biotech",
    "China & Trade": "china chinese beijing tariffs exports",
    "Oil & Conflict": "iran crude hormuz barrels strait",
    "Semiconductors": "nvidia chips chip chipmaker gpus",
    "Sports & Leisure": "runners olympics nike athletes visitors tourism",
    "Security Startups": "cyberstarts rappaport mandiant",
}


def title(article):
    if article.get("headline", "").strip():
        return article["headline"].strip()
    body = article.get("body", "")
    for block in re.split(r"\n\s*\n", body):
        if len(re.findall(r"[a-zA-Z]{2,}", block)) >= 3:
            return textwrap.shorten(block, width=104, placeholder="…")
    return textwrap.shorten(body, width=104, placeholder="…") or Path(article["img_path"]).stem


def topic_names(groups, articles):
    words = [set(re.findall(r"\b[a-z]{4,}\b", a.get("body", "").lower())) for a in articles]
    totals = Counter(word for doc in words for word in doc)
    labels = []
    for group in groups:
        counts = Counter(word for i in group for word in words[i])
        terms = sorted(counts, key=lambda w: (-counts[w] / totals[w]**0.5, w))[:8]
        label = max(LABELS, key=lambda name: len(set(terms).intersection(LABELS[name].split())))
        if label in labels or not set(terms).intersection(LABELS[label].split()):
            label = " & ".join(t.capitalize() for t in terms[:2]) or "Other"
        labels.append(label)
    return labels


def build_map(articles, vectors):
    # shortcut: exact pairwise similarities fit this archive; use ES kNN at larger scales.
    matrix = np.asarray(vectors, dtype=np.float32)
    matrix = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-8)
    scores = matrix @ matrix.T
    np.fill_diagonal(scores, -np.inf)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(articles)))
    for i, row in enumerate(scores):
        for j in row.argsort()[::-1][:5]:
            if row[j] > 0:
                graph.add_edge(i, int(j), weight=float(row[j]))

    groups = sorted(nx.community.louvain_communities(graph, resolution=0.85, seed=42),
                    key=len, reverse=True)
    membership = np.empty(len(articles), dtype=int)
    for group_id, group in enumerate(groups):
        membership[list(group)] = group_id

    # Keep neighboring articles close while separating communities enough to read.
    positions = np.full((len(articles), 2), 0.5)
    if len(articles) > 1:
        features = np.column_stack((matrix, 0.22 * np.eye(len(groups))[membership]))
        with threadpool_limits(limits=2):
            xy = TSNE(perplexity=min(24, len(articles) - 1), init="random",
                      random_state=42).fit_transform(features)
        positions = (xy - xy.min(axis=0)) / np.maximum(np.ptp(xy, axis=0), 1e-6)

    nodes = [
        {"title": title(a), "date": a.get("date"), "topic": int(membership[i]),
         "x": round(float(x), 5), "y": round(float(y), 5)}
        for i, (a, (x, y)) in enumerate(zip(articles, positions))
    ]
    links = [[i, j, round(edge["weight"], 4)] for i, j, edge in graph.edges(data=True)]
    return {"topics": topic_names(groups, articles), "nodes": nodes, "links": links}


def load_archive():
    docs = {}
    for hit in scan(es, index=ARTICLE_INDEX):
        article = hit["_source"]
        name = Path(article["img_path"]).name
        if (NEWS / name).is_file():
            docs[name] = article
    chunks = defaultdict(list)
    # Elasticsearch 9 can omit dense vectors from _source.
    query = {"_source": ["img_path", "image_name"], "fields": ["embedding"]}
    for hit in scan(es, index=CHUNK_INDEX, query=query):
        source = hit["_source"]
        name = Path(source.get("img_path") or source.get("image_name") or "").name
        if name in docs and "embedding" in hit.get("fields", {}):
            chunks[name].append(hit["fields"]["embedding"])
    names = sorted(chunks)
    if not names:
        raise ValueError("No indexed clippings in News/. Run incremental_pipeline.py first.")
    articles = [docs[name] for name in names]
    vectors = [np.mean(chunks[name], axis=0) for name in names]
    return articles, build_map(articles, vectors)


class AtlasHandler(BaseHTTPRequestHandler):
    def send_bytes(self, data, content_type="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Host") not in {f"localhost:{ADDRESS[1]}", f"{ADDRESS[0]}:{ADDRESS[1]}"}:
            return self.send_error(403)
        url = urlsplit(self.path)
        if url.path in {"/", "/atlas.css", "/atlas.js"}:
            path = ROOT / "web" / (url.path[1:] or "index.html")
            return self.send_bytes(path.read_bytes(), mimetypes.guess_type(path)[0])
        if url.path == "/api/map":
            return self.send_bytes(self.server.map_data)
        if url.path == "/api/search":
            q = parse_qs(url.query).get("q", [""])[0].strip()
            if not 1 <= len(q) <= 300:
                return self.send_error(400)
            try:
                with SEARCH_LOCK:
                    names = [Path(hit["img_path"]).name for hit in search(q)]
            except Exception as exc:
                print(f"Search failed: {exc}", flush=True)
                return self.send_error(503)
            ids = self.server.ids
            return self.send_bytes(json.dumps([ids[n] for n in names if n in ids]).encode())
        match = re.fullmatch(r"/(text|image)/(\d{1,9})", url.path)
        if match and int(match[2]) < len(self.server.articles):
            article = self.server.articles[int(match[2])]
            if match[1] == "text":
                return self.send_bytes(article["body"].encode(), "text/plain; charset=utf-8")
            path = (NEWS / Path(article["img_path"]).name).resolve()
            mime = mimetypes.guess_type(path)[0]
            if path.parent == NEWS and path.is_file() and mime in {
                "image/jpeg", "image/png", "image/gif", "image/bmp", "image/tiff"
            }:
                return self.send_bytes(path.read_bytes(), mime)
        self.send_error(404)


if __name__ == "__main__":
    print("Building topic map from Elasticsearch…", flush=True)
    with ThreadingHTTPServer(ADDRESS, AtlasHandler) as server:
        server.articles, data = load_archive()
        server.ids = {Path(a["img_path"]).name: i for i, a in enumerate(server.articles)}
        server.map_data = json.dumps(data).encode()
        print(f"{len(server.articles)} clippings at http://{ADDRESS[0]}:{ADDRESS[1]}", flush=True)
        server.serve_forever()
