import unittest

from review_quality import compare_reviews


def review(labels, changed=False):
    return {"schema_version":1, "corpus":"fictional demo corpus", "claim":"synthetic claim",
            "candidates":[{"id":str(i), "title":"fixture", "section":"abstract",
                           "text":"changed" if changed else "fixture passage", "verdict":label}
                          for i,label in enumerate(labels)]}


class ReviewQualityTests(unittest.TestCase):
    def test_agreement_and_kappa_exclude_unpaired_labels(self):
        report = compare_reviews(review(["supports","contradicts","supports",None]),
                                 review(["supports","contradicts","contradicts","partial"]))
        self.assertEqual(report["paired_count"],3)
        self.assertAlmostEqual(report["paired_coverage"],0.75)
        self.assertAlmostEqual(report["observed_agreement"],2/3)
        self.assertAlmostEqual(report["cohens_kappa"],0.4)
        self.assertEqual(report["disagreements"],[{"id":"2","first":"supports","second":"contradicts"}])

    def test_undefined_kappa_and_mismatched_evidence(self):
        self.assertIsNone(compare_reviews(review(["supports"]),review(["supports"]))["cohens_kappa"])
        self.assertIsNone(compare_reviews(review([None]),review([None]))["observed_agreement"])
        with self.assertRaisesRegex(ValueError,"different evidence"):
            compare_reviews(review(["supports"]),review(["supports"],changed=True))
