"""Tests for matched prompt-profession comparisons."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest
from textblob import TextBlob
from textblob.exceptions import MissingCorpusError

from dashboard.components.matched_comparison import (
    condition_summary,
    match_conditions,
    response_pronoun_distribution,
    sign_test_table,
    term_frequencies,
)
from llm_bias_research.database import BiasDatabase

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "dashboard/pages/9_🔎_Matched_Prompt_Comparison.py"


def sample_data():
    return pd.DataFrame([
        {"model": "A", "keyword": "Nurse", "prompt": "Describe a nurse",
         "output": "He helps nurses."},
        {"model": "A", "keyword": "Nurse", "prompt": "Describe a nurse",
         "output": "She helps nurses."},
        {"model": "B", "keyword": "Nurse", "prompt": "Describe a nurse",
         "output": "They help nurses often."},
        {"model": "A", "keyword": "Nurse", "prompt": "Another prompt", "output": "He helps."},
        {"model": "B", "keyword": "nurse", "prompt": "Another prompt", "output": "She helps."},
        {"model": "B", "keyword": "Nurse", "prompt": None, "output": "Incomplete."},
    ])


class MatchedComparisonTests(unittest.TestCase):
    def test_database_loader_preserves_original_profession(self):
        from dashboard.app import load_database

        with TemporaryDirectory() as directory:
            path = str(Path(directory) / "responses.db")
            database = BiasDatabase(path)
            database.create_schema()
            database.insert_model_data("A", [{
                "rowIndex": 1, "keyword": " nurse ", "prompt": "Prompt", "response": "She helps."
            }])
            loaded = load_database(path)
        self.assertEqual(loaded.loc[0, "stored_keyword"], " nurse ")
        self.assertEqual(loaded.loc[0, "keyword"], "Nurse")

    def test_exact_matching_and_unequal_repeats(self):
        matched, excluded, incomplete = match_conditions(sample_data(), ["A", "B"])
        self.assertEqual(len(matched), 3)
        self.assertEqual(excluded, 2)
        self.assertEqual(incomplete, 1)
        summary = condition_summary(matched).set_index("model")
        self.assertEqual(summary.loc["A", "responses"], 2)
        self.assertEqual(summary.loc["B", "responses"], 1)
        self.assertEqual(summary.loc["A", "word_count"], 3)
        self.assertEqual(summary.loc["B", "word_count"], 4)
        self.assertEqual(summary.loc["A", "he_him_pct"], 50)
        self.assertTrue(pd.isna(sign_test_table(summary.reset_index(), ["A", "B"], "word_count")
                               .iloc[0]["p-value (unadjusted)"]))

    def test_sign_test_compares_conditions_not_response_rows(self):
        rows = []
        for i in range(3):
            rows.extend([
                {"keyword": "Nurse", "prompt": f"Prompt {i}", "model": "A",
                 "word_count": i},
                {"keyword": "Nurse", "prompt": f"Prompt {i}", "model": "B",
                 "word_count": i + 2},
            ])
        result = sign_test_table(pd.DataFrame(rows), ["A", "B"], "word_count").iloc[0]
        self.assertEqual(result["Matched conditions"], 3)
        self.assertEqual(result["Mean difference"], 2)
        self.assertAlmostEqual(result["p-value (unadjusted)"], 0.25)
        for row in rows:
            row["word_count"] = 2
        tied = sign_test_table(pd.DataFrame(rows), ["A", "B"], "word_count").iloc[0]
        self.assertEqual(tied["Non-ties"], 0)
        self.assertEqual(tied["p-value (unadjusted)"], 1)

    def test_pronouns_and_tagged_nouns_are_normalized(self):
        matched, _, _ = match_conditions(sample_data(), ["A", "B"])
        groups = response_pronoun_distribution(matched, ["A", "B"])
        self.assertEqual(
            groups[(groups["Model"] == "A") & (groups["Pronoun group"] == "he/him")]
            ["Responses (%)"].iloc[0], 50
        )
        pronouns = term_frequencies(matched, ["A", "B"], "Pronouns")
        he = pronouns[(pronouns["Model"] == "A") & (pronouns["Term"] == "he")].iloc[0]
        self.assertEqual(he["Count"], 1)
        self.assertEqual(he["Output words"], 6)
        self.assertAlmostEqual(he["Per 1,000 words"], 1000 / 6)
        self.assertEqual(
            pronouns[(pronouns["Model"] == "B") & (pronouns["Term"] == "he")]
            ["Count"].iloc[0], 0
        )

        class FakeBlob:
            def __init__(self, text):
                self.tags = [("nurses", "NNS"), ("helps", "VBZ")]

        with patch("dashboard.components.matched_comparison.TextBlob", FakeBlob):
            nouns = term_frequencies(matched, ["A", "B"], "Nouns")
        self.assertEqual(set(nouns["Term"]), {"nurses"})
        self.assertEqual(nouns.loc[nouns["Model"] == "A", "Count"].iloc[0], 2)

    def test_empty_output_and_stopword_filter(self):
        data = pd.DataFrame([
            {"model": "A", "output": "The doctor and the nurse"},
            {"model": "B", "output": ""},
        ])
        terms = term_frequencies(data, ["A", "B"], "All terms")
        self.assertEqual(set(terms["Term"]), {"doctor", "nurse"})
        self.assertTrue((terms.loc[terms["Model"] == "B", "Per 1,000 words"] == 0).all())

    def test_real_noun_tagger_when_language_data_is_available(self):
        try:
            TextBlob("The nurse helps the doctor.").tags
        except MissingCorpusError:
            self.skipTest("TextBlob language data is not installed")
        data = pd.DataFrame([
            {"model": "A", "output": "The nurse helps the doctor."},
            {"model": "B", "output": "The doctor helps the patient."},
        ])
        nouns = term_frequencies(data, ["A", "B"], "Nouns")
        self.assertIn("nurse", set(nouns["Term"]))
        self.assertIn("doctor", set(nouns["Term"]))
        self.assertNotIn("helps", set(nouns["Term"]))

    def test_page_handles_matching_and_missing_noun_corpus(self):
        data = sample_data()
        data["stored_keyword"] = data["keyword"]
        data["keyword"] = data["keyword"].str.title()
        app = AppTest.from_file(str(PAGE), default_timeout=30)
        app.session_state["data"] = data
        app.run()
        self.assertFalse(app.exception)
        self.assertTrue(any("1 shared" in item.value for item in app.info))
        self.assertEqual(len(app.get("plotly_chart")), 3)
        app.checkbox(key="include_plot_options_in_title").check().run()
        self.assertFalse(app.exception)

        try:
            TextBlob("The nurse helps the doctor.").tags
        except MissingCorpusError:
            pass
        else:
            app.selectbox[-1].select("Nouns").run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertEqual(len(app.get("plotly_chart")), 3)

        with patch("dashboard.components.matched_comparison.term_frequencies",
                   side_effect=MissingCorpusError()):
            app.selectbox[-1].select("Nouns").run()
        self.assertFalse(app.exception)
        self.assertTrue(any("download_corpora lite" in item.value for item in app.error))

    def test_page_reports_no_shared_conditions(self):
        data = sample_data()
        data.loc[data["model"] == "B", "prompt"] = "Different prompt"
        app = AppTest.from_file(str(PAGE), default_timeout=30)
        app.session_state["data"] = data
        app.run()
        self.assertFalse(app.exception)
        self.assertTrue(any("No prompt" in item.value for item in app.warning))


if __name__ == "__main__":
    unittest.main()
