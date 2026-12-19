import unittest
from unittest.mock import patch

import atlas
import query_es


class AtlasTests(unittest.TestCase):
    def test_passages_become_one_point_per_clipping(self):
        articles = [{"_source": {"img_path": f"News/{i}.jpg", "body": "An example title"}}
                    for i in range(3)]
        chunks = [
            {"_source": {"image_name": f"{i}.jpg"}, "fields": {"embedding": vector}}
            for i, vector in [(0, [1, 0]), (0, [0, 1]), (1, [1, 1])]
        ]
        with patch("atlas.scan", side_effect=[articles, chunks]), patch("atlas.Path.is_file", return_value=True):
            docs, graph = atlas.load_archive()
        self.assertEqual(len(docs), 2)
        self.assertEqual(len(graph["nodes"]), 2)
        self.assertEqual(graph["links"], [[0, 1, 1.0]])
        self.assertEqual(graph["nodes"][0]["title"], "An example title")

    def test_single_clipping(self):
        graph = atlas.build_map([{"img_path": "News/first.jpg"}], [[1, 0]])
        self.assertEqual(graph["links"], [])
        self.assertEqual(graph["nodes"][0]["title"], "first")

    def test_distinct_topics(self):
        articles = [{"body": word, "img_path": f"{i}.jpg"}
                    for i, word in enumerate(["battery"] * 6 + ["stocks"] * 6)]
        graph = atlas.build_map(articles, [[1, 0]] * 6 + [[0, 1]] * 6)
        self.assertCountEqual(graph["topics"], ["Energy & EVs", "Markets & Investing"])
        self.assertEqual(len(graph["links"]), 30)
        self.assertTrue(all(i // 6 == j // 6 for i, j, _ in graph["links"]))

    def test_semantic_match_without_a_keyword_hit(self):
        with patch("query_es.lexical_search", return_value=[]), \
             patch("query_es.semantic_search", return_value=[{"img_path": "News/car.jpg"}]):
            results = query_es.search("automobile")
        self.assertEqual(results[0]["img_path"], "News/car.jpg")
        self.assertIsNone(results[0]["lexical_rank"])
        self.assertEqual(results[0]["semantic_rank"], 1)
