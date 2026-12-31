import unittest
from rag_lab_14_15_16 import clean, chunk, SAMPLES, QUERIES, CHUNK_SIZES, OVERLAP_RATIO

class TestIngestion(unittest.TestCase):
    def test_clean(self):
        self.assertEqual(clean(" <p>hello</p>   world https://example.com "), "hello world")

    def test_overlap(self):
        self.assertEqual(chunk("a b c d e f g", 4, 1), ["a b c d", "d e f g"])

    def test_short_document(self):
        self.assertEqual(chunk("one two", 20, 5), ["one two"])

    def test_query_labels(self):
        for question, doc_id, phrase in QUERIES:
            self.assertIn(doc_id, SAMPLES)
            self.assertIn(phrase.lower(), clean(SAMPLES[doc_id]).lower())

    def test_chunk_sizes(self):
        for size in CHUNK_SIZES:
            for document in SAMPLES.values():
                pieces = chunk(clean(document), size, int(size * OVERLAP_RATIO))
                self.assertTrue(pieces)
                self.assertTrue(all(0 < len(p.split()) <= size for p in pieces))

if __name__ == "__main__":
    unittest.main()
