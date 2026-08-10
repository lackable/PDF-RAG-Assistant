import unittest

from pipeline.fusion import reciprocal_rank_fusion


class FusionTests(unittest.TestCase):
    def test_overlap_is_ranked_and_tagged_as_hybrid(self):
        dense = [{"id": "shared"}, {"id": "dense-only"}]
        bm25 = [{"id": "shared", "bm25_score": 4.0}, {"id": "bm25-only"}]
        results = reciprocal_rank_fusion(dense, bm25)
        self.assertEqual(results[0]["id"], "shared")
        self.assertEqual(results[0]["retrieval_source"], "both")
        self.assertEqual(results[1]["retrieval_source"], "dense")
        self.assertEqual(results[2]["retrieval_source"], "bm25")

    def test_empty_sources_return_empty_list(self):
        self.assertEqual(reciprocal_rank_fusion([], []), [])


if __name__ == "__main__":
    unittest.main()
