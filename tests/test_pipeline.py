import unittest
from src.scholarsearch import preprocess, make_stopword_sets, build_index, search_and
from src.compression import vb_encode_number, vb_decode, gamma_encode_number, gamma_decode
from src.tolerant import expand_permuterm, expand_kgram, damerau_levenshtein

class ScholarSearchTests(unittest.TestCase):
    def test_positions_keep_removed_word_gap(self):
        tokens = preprocess("microscopy and fluorescent probes")
        self.assertEqual(tokens[0], ("microscopy", 0))
        self.assertEqual(tokens[2], ("fluorescent", 2))

    def test_index_fields_are_separate(self):
        docs = [
            {"docID": 0, "paperId": "A", "title": "deep neural", "abstract": ""},
            {"docID": 1, "paperId": "B", "title": "other", "abstract": "deep neural"}
        ]
        index = build_index(docs)
        self.assertEqual(search_and(index, "deep neural", "title"), ["A"])
        self.assertEqual(search_and(index, "deep neural", "abstract"), ["B"])

    def test_vb_round_trip(self):
        values = [1, 2, 5, 127, 128, 300]
        encoded = b"".join(vb_encode_number(value) for value in values)
        self.assertEqual(vb_decode(encoded), values)

    def test_gamma_round_trip(self):
        values = [1, 2, 3, 5, 10]
        encoded = "".join(gamma_encode_number(value) for value in values)
        self.assertEqual(gamma_decode(encoded), values)

    def test_wildcard_methods_match(self):
        vocabulary = {"red", "redo", "required", "reading", "green"}
        self.assertEqual(expand_permuterm(vocabulary, "red*"), expand_kgram(vocabulary, "red*"))
        self.assertEqual(expand_permuterm(vocabulary, "*ing"), expand_kgram(vocabulary, "*ing"))

    def test_transposition(self):
        self.assertEqual(damerau_levenshtein("nueral", "neural"), 1)

if __name__ == "__main__":
    unittest.main()
