"""Smoke test: the saved model, the similar-case index and the app all load and work.

Needs only what is in the repository (models/, src/, app/). The first run downloads the embedding model.

    python -m unittest discover tests -v
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import final_model as fm  # noqa: E402
import retrieval as R     # noqa: E402

WARFARIN = ("warfarin 5mg tablet", "prevention of blood clots", 6, 0, "BLOOD RELATED", "Unknown", "Unknown", "warfarin")
AUGMENTIN = ("augmentin 625 duo tablet", "treatment of bacterial infections", 3, 0, "ANTI INFECTIVES", "Unknown",
             "Unknown", "amoxycillin + clavulanic acid")


class ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = fm.load(ROOT / "models" / "adr_severity_v2.joblib")

    def test_known_examples(self):
        self.assertEqual(self.model.score(*WARFARIN)["standard"], "CRITICAL")
        self.assertEqual(self.model.score(*AUGMENTIN)["standard"], "MILD")

    def test_probabilities_sum_to_one(self):
        self.assertAlmostEqual(sum(self.model.score(*WARFARIN)["probabilities"].values()), 1.0, places=2)

    def test_works_without_ingredients(self):
        result = self.model.score(*WARFARIN[:-1], None)
        self.assertIn(result["standard"], ("MILD", "MODERATE", "CRITICAL"))


class RetrievalTest(unittest.TestCase):
    def test_returns_three_cases(self):
        query = R.document(WARFARIN[1], WARFARIN[4], WARFARIN[7])
        cases = R.ProfileIndex.load().search(query, k=3)
        self.assertEqual(len(cases), 3)


class AppTest_(unittest.TestCase):
    def test_assessment_runs_without_errors(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=300).run()
        app.checkbox[0].uncheck()                       # "Write an explanation": no API calls from a test
        app.text_input(key="name").input(AUGMENTIN[0]).run()
        app.button[0].click().run()
        self.assertEqual([e.value for e in app.exception], [])
        self.assertEqual([e.value for e in app.error], [])
        self.assertTrue(any("probability of Critical" in m.value for m in app.markdown), "no result shown")


if __name__ == "__main__":
    unittest.main()
