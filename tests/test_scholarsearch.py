"""چند تست ساده برای قسمت‌های اصلی پروژه."""
import unittest

from src import load_collection, preprocess, evaluate_set
from src.compression import (vb_encode_number, vb_decode, gamma_encode_number, gamma_decode,
                             encode_postings, decode_postings)
from src.query import query_tokens
from src.tolerant import damerau_levenshtein, levenshtein, post_filter


class ScholarSearchTests(unittest.TestCase):
    def test_preprocess(self):
        self.assertEqual(preprocess("Super-resolution microscopy"), [("super", 0), ("resolution", 1), ("microscopy", 2)])
        self.assertEqual(preprocess("SARS-CoV-2"), [("sars", 0), ("cov", 1), ("2", 2)])

    def test_load_collection(self):
        docs = load_collection("data/data.csv")
        self.assertEqual(len(docs), 6184)
        self.assertEqual(docs[0]["docID"], 0)

    def test_vb(self):
        values = [0, 1, 5, 127, 128, 300]
        data = b"".join(vb_encode_number(v) for v in values)
        self.assertEqual(vb_decode(data), values)

    def test_gamma(self):
        values = [1, 2, 3, 5, 10]
        bits = "".join(gamma_encode_number(v) for v in values)
        self.assertEqual(gamma_decode(bits, len(values)), values)

    def test_postings_round_trip(self):
        postings = {0: [0, 3, 7], 4: [2], 9: [1, 2]}
        for codec in ["raw", "vb", "gamma"]:
            data = encode_postings(postings, codec)
            self.assertEqual(decode_postings(data, len(postings), codec), postings)

    def test_edit_distance(self):
        self.assertEqual(damerau_levenshtein("nueral", "neural"), 1)
        self.assertEqual(levenshtein("nueral", "neural"), 2)

    def test_post_filter(self):
        self.assertEqual(post_filter({"red", "redo", "required"}, "red*"), ["red", "redo"])

    def test_query_tokens(self):
        self.assertEqual(query_tokens('title:(object AND detection)'), ["title:", "(", "object", "AND", "detection", ")"])

    def test_evaluate(self):
        self.assertEqual(evaluate_set([], ["a"])["precision"], 0)


if __name__ == "__main__":
    unittest.main()
