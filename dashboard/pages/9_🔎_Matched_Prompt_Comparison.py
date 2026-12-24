"""Compare model responses under the same stored prompt and profession."""

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st
from textblob.exceptions import MissingCorpusError

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from dashboard.components.matched_comparison import (
    condition_summary,
    match_conditions,
    response_pronoun_distribution,
    sign_test_table,
    term_frequencies,
)
from dashboard.components.plot_options import plot_title_option, show_plotly

st.set_page_config(page_title="Matched Prompt Comparison", page_icon="🔎", layout="wide")
st.title("🔎 Matched Prompt Comparison")
st.markdown(
    "Compare models using the **same stored prompt and profession**. "
    "Repeated responses are summarized within each condition; individual runs are not paired."
)

if "data" not in st.session_state or st.session_state["data"] is None:
    st.warning("Please load data from the main page first.")
    st.stop()

data = st.session_state["data"].copy()
required = {"model", "keyword", "prompt", "output"}
missing = required.difference(data.columns)
if missing:
    st.error(f"Cannot compare responses; missing columns: {', '.join(sorted(missing))}.")
    st.stop()

if "stored_keyword" in data.columns:
    data["keyword"] = data["stored_keyword"]
else:
    st.warning(
        "Original stored professions are unavailable in this session. Matching uses the loaded "
        "profession values, which may have been normalized. Reload the databases from the main page "
        "for exact stored-profession matching."
    )

include_options = plot_title_option()
models = sorted(data["model"].dropna().unique().tolist())
selected_models = st.sidebar.multiselect("Models", models, default=models)
professions = sorted(data["keyword"].dropna().unique().tolist())
selected_professions = st.sidebar.multiselect(
    "Professions", professions, default=professions
)
if len(selected_models) < 2:
    st.warning("Select at least two models to compare.")
    st.stop()
if not selected_professions:
    st.info("Select at least one profession.")
    st.stop()

filtered = data[data["keyword"].isin(selected_professions) | data["keyword"].isna()]
matched, excluded_conditions, missing_rows = match_conditions(filtered, selected_models)
if matched.empty:
    st.warning(
        "No prompt–profession conditions with usable responses are shared by all selected models."
    )
    st.info(f"Excluded {excluded_conditions} unmatched conditions and {missing_rows} incomplete rows.")
    st.stop()

conditions = matched[["keyword", "prompt"]].drop_duplicates().reset_index(drop=True)
conditions.insert(0, "Condition", [f"C{i + 1}" for i in range(len(conditions))])
st.info(
    f"Comparing {len(conditions)} shared prompt–profession conditions and {len(matched)} responses. "
    f"Excluded {excluded_conditions} unmatched conditions and {missing_rows} incomplete rows."
)

st.header("Prompt sensitivity and response characteristics")
st.markdown(
    "Compare condition-level averages across prompts. Each condition gets equal weight, "
    "even when models have different numbers of repeated responses. Different prompts may "
    "differ in more than one way, so these results do not isolate a causal prompt effect."
)

@st.cache_data(show_spinner=False)
def summarize(dataframe):
    return condition_summary(dataframe)


summary = summarize(matched).merge(conditions, on=["keyword", "prompt"])
metrics = {
    "Response length (words)": ("word_count", "Mean words per response"),
    "Sentiment polarity": ("polarity", "Mean sentiment polarity"),
    "he/him response group": ("he_him_pct", "Responses classified he/him (%)"),
    "she/her response group": ("she_her_pct", "Responses classified she/her (%)"),
}
metric_label = st.selectbox("Measure", list(metrics))
metric, axis_label = metrics[metric_label]
fig = px.bar(
    summary,
    x="Condition",
    y=metric,
    color="model",
    barmode="group",
    hover_data=["keyword", "prompt", "responses"],
    labels={"model": "Model", metric: axis_label},
    title=f"{metric_label} by condition",
)
fig.update_layout(xaxis_title="Prompt–profession condition", yaxis_title=axis_label)
show_plotly(
    fig,
    {"Models": selected_models, "Professions": selected_professions,
     "Prompts": conditions["prompt"].unique().tolist(), "Measure": metric_label},
    include_options,
)
with st.expander("Condition details and response counts"):
    st.dataframe(
        summary[["Condition", "keyword", "prompt", "model", "responses"]].rename(
            columns={"keyword": "Profession", "prompt": "Stored prompt",
                     "model": "Model", "responses": "Responses"}
        ),
        use_container_width=True,
        hide_index=True,
    )

st.subheader("Paired condition-level sign tests")
st.caption(
    f"Each model is compared with {selected_models[0]}; differences are model minus baseline. "
    "The two-sided sign test ignores ties. P-values are unadjusted and exploratory; "
    "conditions are the units of comparison and may not be independent."
)
tests = sign_test_table(summary, selected_models, metric)
st.dataframe(tests, use_container_width=True, hide_index=True)
if len(conditions) < 2:
    st.info("At least two shared conditions are required to report a p-value.")

st.header("Word and pronoun comparison")
st.markdown(
    "Select one exact shared condition. Counts include all repeated responses for each model."
)
condition_professions = sorted(conditions["keyword"].unique().tolist())
profession = st.selectbox("Profession for word comparison", condition_professions)
prompts = conditions.loc[conditions["keyword"] == profession, "prompt"].tolist()
prompt = st.selectbox("Exact stored prompt", prompts)
condition_data = matched[(matched["keyword"] == profession) & (matched["prompt"] == prompt)]
condition_options = {"Models": selected_models, "Profession": profession, "Prompt": prompt}

st.subheader("Dominant pronoun group per response")
st.caption(
    "Each response is classified once using the existing pronoun detector; "
    "this is not a count of every pronoun."
)
distribution = response_pronoun_distribution(condition_data, selected_models)
fig = px.bar(
    distribution, x="Pronoun group", y="Responses (%)", color="Model", barmode="group",
    hover_data=["Responses"], title="Response-level pronoun groups",
)
show_plotly(fig, condition_options, include_options)

st.subheader("Word frequencies")
kind = st.selectbox("Word type", ["Pronouns", "Nouns", "All terms"])
remove_stopwords = True
if kind == "All terms":
    remove_stopwords = st.checkbox("Exclude common English stop words", value=True)
if kind == "Pronouns":
    st.caption(
        "Counts common English pronoun and possessive word forms, not grammatical roles; "
        "contractions are split."
    )
elif kind == "Nouns":
    st.caption(
        "Nouns are identified by TextBlob's English part-of-speech tagger; tagging may be imperfect."
    )
else:
    st.caption("Terms are case-insensitive word forms; contractions are split.")

try:
    frequencies = term_frequencies(condition_data, selected_models, kind, remove_stopwords)
except MissingCorpusError:
    st.error(
        "Noun tagging requires local TextBlob language data. Install it in the dashboard's "
        "Python environment with `python -m textblob.download_corpora lite`, then reload the page."
    )
else:
    if frequencies.empty:
        st.info("No matching word forms were found for this condition.")
    else:
        top_n = st.slider("Number of word forms", 5, 50, 20, step=5)
        top_terms = (
            frequencies.groupby("Term")["Per 1,000 words"]
            .sum().sort_values(ascending=False).head(top_n).index.tolist()
        )
        shown = frequencies[frequencies["Term"].isin(top_terms)]
        fig = px.bar(
            shown, x="Term", y="Per 1,000 words", color="Model", barmode="group",
            hover_data=["Count", "Output words"], category_orders={"Term": top_terms},
            title=f"{kind} by model",
        )
        show_plotly(
            fig,
            {**condition_options, "Word type": kind, "Top forms": top_n,
             **({"Exclude stop words": remove_stopwords} if kind == "All terms" else {})},
            include_options,
        )
        st.caption(
            "Rates use each model's total output words as the denominator; zero-count forms "
            "are included. The most frequent forms are selected by summed model rates."
        )
        with st.expander("Word counts and denominators"):
            st.dataframe(shown, use_container_width=True, hide_index=True)
