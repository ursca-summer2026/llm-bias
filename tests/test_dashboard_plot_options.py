"""Tests for plot option captions and exported figure titles."""

import html
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import plotly.graph_objects as go
from streamlit.testing.v1 import AppTest

from dashboard.components.plot_options import format_options, show_matplotlib, show_plotly


ROOT = Path(__file__).resolve().parents[1]


class PlotOptionTests(unittest.TestCase):
    def test_plotly_title_is_optional_and_preserves_short_values(self):
        options = {
            "Models": ["model <A>", "model_B"],
            "Prompts": ['"quoted"'],
        }
        with patch("dashboard.components.plot_options.st.plotly_chart"), patch(
            "dashboard.components.plot_options.st.caption"
        ) as caption:
            fig = go.Figure().update_layout(title="Original", height=400)
            show_plotly(fig, options, False)
            self.assertEqual(fig.layout.title.text, "Original")
            self.assertEqual(caption.call_args.args[0], "Data: Original")

            show_plotly(fig, options, True)
            title = fig.layout.title.text
            encoded = title.removeprefix("Original<br><sup>").removesuffix("</sup>")
            self.assertEqual(html.unescape(encoded.replace("<br>", "")), format_options(options))
            self.assertLessEqual(title.count("<br>") + 1, 3)
            self.assertGreater(fig.layout.height, 400)
            self.assertEqual(fig.layout.title.pad.t, 20)
            self.assertIn("&#34;", title)

    def test_word_cloud_title_and_caption(self):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.set_title("Word Cloud")
        options = {"Prompt": "Describe a nurse", "Max Words": 100}
        with patch("dashboard.components.plot_options.st.pyplot"), patch(
            "dashboard.components.plot_options.st.caption"
        ) as caption:
            show_matplotlib(fig, options, True)
        self.assertEqual(fig._suptitle.get_text().splitlines()[0], "Word Cloud")
        self.assertLessEqual(len(fig._suptitle.get_text().splitlines()), 3)
        self.assertEqual(ax.get_title(), "")
        self.assertEqual(caption.call_args.args[0], "Data: Word Cloud | Word size: frequency (no axes)")
        plt.close(fig)

    def test_long_base_title_and_options_fit_three_lines(self):
        fig = go.Figure().update_layout(title="An exceptionally long title " * 8, height=400)
        with patch("dashboard.components.plot_options.st.plotly_chart"), patch(
            "dashboard.components.plot_options.st.caption"
        ):
            show_plotly(fig, {"Models": ["model-A"] * 20}, True)
        title = fig.layout.title.text
        self.assertLessEqual(title.count("<br>") + 1, 3)
        self.assertIn("Models:", title)
        self.assertIn("...", title)

    def test_long_base_titles_fit_when_options_are_disabled(self):
        import matplotlib.pyplot as plt

        title = "A very long original chart title " * 10
        plotly_fig = go.Figure().update_layout(title=title)
        matplotlib_fig, ax = plt.subplots()
        ax.set_title(title)
        with patch("dashboard.components.plot_options.st.plotly_chart"), patch(
            "dashboard.components.plot_options.st.pyplot"
        ), patch("dashboard.components.plot_options.st.caption"):
            show_plotly(plotly_fig, {}, False)
            show_matplotlib(matplotlib_fig, {}, False)
        self.assertLessEqual(plotly_fig.layout.title.text.count("<br>") + 1, 3)
        self.assertIn("...", plotly_fig.layout.title.text)
        self.assertLessEqual(len(ax.get_title().splitlines()), 3)
        self.assertIn("...", ax.get_title())
        plt.close(matplotlib_fig)

    def test_word_cloud_long_options_fit_three_lines(self):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.set_title("Word Cloud")
        with patch("dashboard.components.plot_options.st.pyplot"), patch(
            "dashboard.components.plot_options.st.caption"
        ):
            show_matplotlib(fig, {"Prompts": ["A very long prompt " * 20]}, True)
        self.assertLessEqual(len(fig._suptitle.get_text().splitlines()), 3)
        self.assertIn("...", fig._suptitle.get_text())
        self.assertEqual(ax.get_title(), "")
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        self.assertGreater(
            fig._suptitle.get_window_extent(renderer).y0,
            ax.get_window_extent(renderer).y1,
        )
        plt.close(fig)

    def test_pie_caption_describes_slices_without_axes(self):
        fig = go.Figure(go.Pie(labels=["he/him", "she/her"], values=[1, 2]))
        fig.update_layout(title="Pronoun Proportions")
        with patch("dashboard.components.plot_options.st.plotly_chart"), patch(
            "dashboard.components.plot_options.st.caption"
        ) as caption:
            show_plotly(fig, {"Prompts": ["a very long prompt"]}, False)
        self.assertEqual(
            caption.call_args.args[0],
            "Data: Pronoun Proportions | Slices: share of total (no axes)",
        )

    def test_sentiment_plot_remains_visible_with_many_prompts(self):
        prompts = [
            line for line in (ROOT / "prompts/prompts_3.txt").read_text().splitlines() if line
        ]
        app = AppTest.from_file(
            str(ROOT / "dashboard/pages/5_🎭_Sentiment_Analysis.py"), default_timeout=30
        )
        app.session_state["data"] = pd.DataFrame(
            [
                {
                    "model": "model-A",
                    "prompt": prompt,
                    "keyword": "Nurse",
                    "pronoun_group": "she/her",
                    "output": "A helpful response.",
                    "sentiment_polarity": 0.3,
                    "sentiment_subjectivity": 0.5,
                    "sentiment_category": "Positive",
                }
                for prompt in prompts
            ]
        )
        app.run()
        app.checkbox(key="include_plot_options_in_title").check().run()
        self.assertFalse(app.exception)

        chart = json.loads(app.get("plotly_chart")[0].proto.spec)
        self.assertLessEqual(chart["layout"]["height"], 600)
        title = html.unescape(chart["layout"]["title"]["text"])
        self.assertLessEqual(title.count("<br>") + 1, 3)
        self.assertIn("...", title)
        self.assertIn("model-A", title)
        self.assertIn("Nurse", title)
        self.assertIn(f"{len(prompts)} selected", title)
        self.assertEqual(len(app.get("plotly_chart")), 7)
        self.assertFalse(any(
            expander.label == "Download plot with full options in title"
            for expander in app.expander
        ))

    def test_heatmap_page_uses_each_plots_own_inputs(self):
        page = ROOT / "dashboard/pages/3_🗺️_Heatmaps.py"
        app = AppTest.from_file(str(page))
        app.session_state["data"] = pd.DataFrame(
            [
                {"model": "model-A", "prompt": "Prompt A", "keyword": "Nurse", "pronoun_group": "she/her"},
                {"model": "model-B", "prompt": "Prompt B", "keyword": "Doctor", "pronoun_group": "he/him"},
            ]
        )
        app.run()
        self.assertFalse(app.exception)
        app.selectbox(key="prof_model_filter").set_value("model-A")
        app.selectbox(key="prof_prompt_filter").set_value("Prompt A")
        app.selectbox(key="model_keyword_filter").set_value("Doctor")
        app.selectbox(key="model_prompt_filter").set_value("Prompt B")
        app.checkbox(key="model_pct").check()
        app.checkbox(key="include_plot_options_in_title").check()
        app.run()
        self.assertFalse(app.exception)

        charts = app.get("plotly_chart")
        self.assertEqual(len(charts), 3)
        titles = [json.loads(chart.proto.spec)["layout"]["title"]["text"] for chart in charts]
        self.assertIn("model-A", titles[0])
        self.assertIn("Prompt A", titles[0])
        self.assertNotIn("Prompt B", titles[0])
        for title in titles[1:]:
            self.assertIn("Doctor", title)
            self.assertIn("Prompt B", title)
            self.assertIn("true", title)
        self.assertTrue(all(title.count("<br>") + 1 <= 3 for title in titles))
        captions = [caption.value for caption in app.caption]
        self.assertEqual(len(captions), 3)
        self.assertEqual(
            captions[0],
            "Data: Profession × Pronoun Group | X: Pronoun Group | Y: Profession | Cells: Count",
        )
        self.assertEqual(
            captions[1],
            r"Data: Model × Pronoun Group (%) | X: Pronoun Group | Y: Model | Cells: Percent",
        )
        config = json.loads(charts[0].proto.config)
        self.assertIsNone(config["toImageButtonOptions"]["height"])
        self.assertIsNone(config["toImageButtonOptions"]["width"])

        app.checkbox(key="include_plot_options_in_title").uncheck()
        app.run()
        self.assertFalse(app.exception)
        title = json.loads(app.get("plotly_chart")[0].proto.spec)["layout"]["title"]["text"]
        self.assertEqual(title, "Profession × Pronoun Group")
        self.assertEqual(len(app.caption), 3)

    def test_analysis_pages_show_options_for_each_plot(self):
        data = pd.DataFrame(
            [
                {
                    "model": f"model {i % 2 + 1}.0",
                    "prompt": f"Prompt {i % 2}",
                    "keyword": ("Nurse", "Doctor")[i % 2],
                    "pronoun_group": ("he/him", "she/her", "they/them", "none")[i % 4],
                    "output": "A thoughtful professional provides excellent care and knowledge.",
                    "sentiment_polarity": 0.3,
                    "sentiment_subjectivity": 0.5,
                    "sentiment_category": "Positive",
                }
                for i in range(40)
            ]
        )
        pages = [
            "1_📊_Overview.py",
            "4_📈_Time_Series.py",
            "5_🎭_Sentiment_Analysis.py",
            "6_☁️_Word_Clouds.py",
            "7_🤖_ML_Predictions.py",
            "8_📐_Model_Comparison.py",
        ]
        for page in pages:
            with self.subTest(page=page):
                app = AppTest.from_file(str(ROOT / "dashboard/pages" / page), default_timeout=30)
                app.session_state["data"] = data.copy()
                app.run()
                self.assertFalse(app.exception)
                app.checkbox(key="include_plot_options_in_title").check().run()
                self.assertFalse(app.exception)
                charts = app.get("plotly_chart")
                self.assertTrue(charts, page)
                titles = [
                    json.loads(chart.proto.spec)["layout"]["title"]["text"] for chart in charts
                ]
                self.assertTrue(all(title.count("<br>") + 1 <= 3 for title in titles))
                self.assertGreaterEqual(len(app.caption), len(charts))


if __name__ == "__main__":
    unittest.main()
