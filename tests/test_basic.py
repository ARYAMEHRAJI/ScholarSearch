import unittest
from src.scholarsearch import tokenize, count_words, build_index, search_and


class BasicTests(unittest.TestCase):
    def test_tokenize(self):
        self.assertEqual(tokenize("Hello, WORLD!"), ["hello", "world"])

    def test_count_words(self):
        docs = [{"title": "data data", "abstract": "search"}]
        counts = count_words(docs)
        self.assertEqual(counts["data"], 2)

    def test_search_and(self):
        docs = [
            {"docID": 0, "paperId": "A", "title": "data search", "abstract": ""},
            {"docID": 1, "paperId": "B", "title": "data mining", "abstract": ""}
        ]
        index = build_index(docs)
        self.assertEqual(search_and(index, "data search"), ["A"])


if __name__ == "__main__":
    unittest.main()
