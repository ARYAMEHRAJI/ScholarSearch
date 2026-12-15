# #آزمون‌های_ساده_پروژه
import unittest
import tempfile
import shutil
from src.complete import (
    preprocess, vb_encode_number, vb_decode, gamma_encode_number,
    gamma_decode, evaluate_set, build_memory_index, boolean_search,
    phrase_search, expand_wildcard, expand_wildcard_terms, correct_query, save_index, load_index, generate_synthetic_typos, proximity_search, dictionary_size_report, measure_postings_compression
)

class CompleteTests(unittest.TestCase):
    def setUp(self):
        self.docs = [
            {"docID": 0, "paperId": "A", "title": "deep neural networks",
             "abstract": "microscopy and fluorescent probes"},
            {"docID": 1, "paperId": "B", "title": "object detection",
             "abstract": "deep neural network"}
        ]
        self.index = build_memory_index(self.docs)

    def test_positions(self):
        self.assertEqual(preprocess("Super-resolution microscopy"),
                         [("super", 0), ("resolution", 1), ("microscopy", 2)])

    def test_vb_round_trip(self):
        values = [1, 2, 127, 128, 300, 10000]
        encoded = b"".join(vb_encode_number(x) for x in values)
        self.assertEqual(vb_decode(encoded), values)

    def test_gamma_round_trip(self):
        values = [1, 2, 3, 5, 10, 100]
        encoded = "".join(gamma_encode_number(x) for x in values)
        self.assertEqual(gamma_decode(encoded), values)

    def test_phrase(self):
        self.assertEqual(phrase_search(self.index, "deep neural", "title"), ["A"])

    def test_boolean(self):
        self.assertEqual(boolean_search(self.index, "title:object AND detection"), ["B"])

    def test_wildcard(self):
        self.assertEqual(expand_wildcard_terms(self.index, "micros*", "permuterm"), ["microscopy"])
        self.assertEqual(expand_wildcard(self.index, "micros*", "permuterm"), ["A"])


    def test_binary_lazy_round_trip(self):
        folder = tempfile.mkdtemp()
        try:
            save_index(self.index, folder)
            loaded = load_index(folder)
            self.assertEqual(loaded["title"].get("deep"), self.index["title"]["deep"])
            self.assertEqual(boolean_search(loaded, "title:object AND detection"), ["B"])
        finally:
            shutil.rmtree(folder)


    def test_proximity(self):
        self.assertEqual(proximity_search(self.index, "deep", "networks", 2, "title"), ["A"])

    def test_synthetic_training_size(self):
        pairs = generate_synthetic_typos(self.index["surface"], 300, 42)
        self.assertEqual(len(pairs), 300)


    def test_compression_reports(self):
        sizes = dictionary_size_report(self.index["surface"])
        self.assertIn("front_coding_k_4", sizes)
        report = measure_postings_compression(self.index)
        self.assertGreater(report["title"]["vb_bytes"], 0)

    def test_metrics(self):
        result = evaluate_set(["A", "B"], ["A"])
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 1.0)

if __name__ == "__main__":
    unittest.main()
