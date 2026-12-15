import unittest
from src.tolerant import expand_permuterm, expand_kgram
from src.storage import save_compressed_index
from src.spimi import write_blocks, merge_blocks
import tempfile, os
from src.full_pipeline import (
    tokenize, stem_word, lemma_word, build_index, simple_and,
    phrase_search, proximity_search, QueryParser, spimi_build,
    dictionary_layouts, noisy_channel_experiment
)
from src.compression import vb_encode_number, vb_decode, gamma_encode_number, gamma_decode

class FullPipelineTests(unittest.TestCase):
    def setUp(self):
        self.docs = [
            {"docID": 0, "paperId": "A", "title": "deep neural network", "abstract": "machine learning methods"},
            {"docID": 1, "paperId": "B", "title": "neural methods", "abstract": "deep learning network"},
            {"docID": 2, "paperId": "C", "title": "other topic", "abstract": "machine neural learning"}
        ]
        self.index = build_index(self.docs)

    def test_tokenize(self):
        self.assertEqual(tokenize("Hello, WORLD!"), ["hello", "world"])

    def test_stem_and_lemma(self):
        self.assertEqual(stem_word("studies"), "study")
        self.assertEqual(lemma_word("studies"), "study")

    def test_boolean_and(self):
        self.assertEqual(simple_and(self.index, "deep neural", "title"), {0})

    def test_phrase(self):
        self.assertEqual(phrase_search(self.index, "deep neural", "title"), {0})

    def test_proximity(self):
        self.assertEqual(proximity_search(self.index, "deep", "network", 2, "title"), {0})

    def test_parser(self):
        parser = QueryParser(self.index, self.index["paper_ids"])
        self.assertEqual(parser.search("deep AND neural"), {0, 1})
        self.assertEqual(parser.search("deep OR other"), {0, 1, 2})
        self.assertEqual(parser.search("NOT other"), {0, 1})
        self.assertEqual(parser.search('"deep neural"'), {0})
        self.assertEqual(parser.search("title:deep"), {0})

    def test_spimi(self):
        index, blocks = spimi_build(self.docs, "title", 2)
        self.assertGreaterEqual(blocks, 2)
        self.assertEqual(index["deep"][0], [0])

    def test_wildcard_algorithms(self):
        vocabulary = {"red", "redo", "reading", "green", "microscopy"}
        for pattern in ("red*", "*ing", "mic*scopy"):
            self.assertEqual(expand_permuterm(vocabulary, pattern), expand_kgram(vocabulary, pattern))

    def test_lazy_storage(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "index.jsonl")
            lazy = save_compressed_index(self.index, path)
            self.assertEqual(lazy.get("title", "deep"), dict(self.index["title"]["deep"]))

    def test_disk_spimi_matches_direct_index(self):
        docs = [{"docID": 0, "paperId": "U", "title": "The ﬁrst formula", "abstract": "café data"}]
        direct = build_index(docs)
        with tempfile.TemporaryDirectory() as folder:
            files = write_blocks(docs, folder, max_postings=2)
            merged = merge_blocks(files)
        for field in ("title", "abstract"):
            expected = {word: dict(postings) for word, postings in direct[field].items()}
            self.assertEqual(merged[field], expected)

    def test_dictionary_layouts(self):
        layouts = dictionary_layouts({"alpha", "alpine", "beta"})
        self.assertEqual(set(layouts), {"sorted_array", "hash_table", "blocked_dictionary", "front_coding"})

    def test_compression(self):
        values = [1, 2, 5, 127, 128, 300]
        self.assertEqual(vb_decode(b"".join(vb_encode_number(x) for x in values)), values)
        self.assertEqual(gamma_decode("".join(gamma_encode_number(x) for x in values)), values)

    def test_noisy_channel_reproducible(self):
        a = noisy_channel_experiment({"neural", "network", "learning"}, 20)
        b = noisy_channel_experiment({"neural", "network", "learning"}, 20)
        self.assertEqual(a, b)
        self.assertEqual(a["samples"], 20)

if __name__ == "__main__":
    unittest.main()
