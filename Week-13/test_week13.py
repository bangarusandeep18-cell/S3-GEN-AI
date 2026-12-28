import unittest
from week13 import evaluate, tfidf_retriever, bm25_retriever

class TestRetrieval(unittest.TestCase):
    def test_relevant_first(self):
        result = evaluate(['D1','D2'], {'D1'})
        self.assertTrue(all(v == 1 for v in result.values()))

    def test_no_results(self):
        self.assertTrue(all(v == 0 for v in evaluate([], {'D1'}).values()))

    def test_rankers(self):
        for build in [tfidf_retriever, bm25_retriever]:
            score = build(['neural network', 'river stream'])
            self.assertGreater(score('river')[1], score('river')[0])
            self.assertTrue(all(v == 0 for v in score('unknown')))

if __name__ == '__main__':
    unittest.main()
