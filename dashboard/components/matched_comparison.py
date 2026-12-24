"""Analysis helpers for comparisons within shared prompt-profession conditions."""

import re
from collections import Counter

import pandas as pd
from scipy.stats import binomtest
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from textblob import TextBlob

from llm_bias_research.bias_detector import detect_pronoun

CONDITION_COLUMNS = ["keyword", "prompt"]
PRONOUN_FORMS = {
    "i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves",
    "you", "your", "yours", "yourself", "yourselves",
    "he", "him", "his", "himself", "she", "her", "hers", "herself",
    "they", "them", "their", "theirs", "themselves", "themself",
    "it", "its", "itself", "who", "whom", "whose",
}


def match_conditions(data, models):
    """Keep conditions with a usable response for every selected model."""
    if len(set(models)) < 2:
        raise ValueError("Select at least two distinct models.")
    required = {"model", "keyword", "prompt", "output"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    selected = data[data["model"].isin(models)]
    valid = selected.dropna(subset=["keyword", "prompt", "output"])
    conditions = valid.groupby(CONDITION_COLUMNS, sort=False)["model"].nunique()
    common = conditions[conditions == len(set(models))].reset_index()[CONDITION_COLUMNS]
    matched = valid.merge(common, on=CONDITION_COLUMNS, how="inner")
    return matched, len(conditions) - len(common), len(selected) - len(valid)


def words(text):
    """Return case-insensitive word forms, splitting contractions."""
    return re.findall(r"[^\W\d_]+", text.casefold(), flags=re.UNICODE)


def condition_summary(matched):
    """Average repeated responses within each model and matched condition."""
    data = matched.copy()
    data["word_count"] = data["output"].map(lambda text: len(words(text)))
    data["polarity"] = data["output"].map(lambda text: TextBlob(text).sentiment.polarity)
    groups = data["output"].map(detect_pronoun)
    data["he_him_pct"] = groups.eq("he/him").astype(float) * 100
    data["she_her_pct"] = groups.eq("she/her").astype(float) * 100
    return data.groupby(CONDITION_COLUMNS + ["model"], as_index=False, sort=False).agg(
        responses=("output", "size"),
        word_count=("word_count", "mean"),
        polarity=("polarity", "mean"),
        he_him_pct=("he_him_pct", "mean"),
        she_her_pct=("she_her_pct", "mean"),
    )


def sign_test_table(summary, models, metric):
    """Compare condition-level model means against the first selected model."""
    wide = summary.pivot(index=CONDITION_COLUMNS, columns="model", values=metric)
    baseline = models[0]
    results = []
    for model in models[1:]:
        differences = (wide[model] - wide[baseline]).dropna()
        nonzero = differences[differences != 0]
        p_value = None
        if len(differences) >= 2:
            p_value = (
                binomtest(int((nonzero > 0).sum()), len(nonzero), 0.5).pvalue
                if len(nonzero)
                else 1.0
            )
        results.append({
            "Model": model,
            "Baseline": baseline,
            "Matched conditions": len(differences),
            "Non-ties": len(nonzero),
            "Mean difference": differences.mean(),
            "Median difference": differences.median(),
            "p-value (unadjusted)": p_value,
        })
    return pd.DataFrame(results)


def response_pronoun_distribution(data, models):
    """Count dominant response-level pronoun groups for one condition."""
    groups = ["he/him", "she/her", "they/them", "none"]
    result = []
    for model in models:
        responses = data.loc[data["model"] == model, "output"]
        counts = responses.map(detect_pronoun).value_counts()
        for group in groups:
            count = int(counts.get(group, 0))
            result.append({
                "Model": model,
                "Pronoun group": group,
                "Responses": count,
                "Responses (%)": 100 * count / len(responses),
            })
    return pd.DataFrame(result)


def term_frequencies(data, models, kind, remove_stopwords=True):
    """Count word forms or POS-tagged nouns per 1,000 output words."""
    if kind not in {"Pronouns", "Nouns", "All terms"}:
        raise ValueError(f"Unknown term kind: {kind}")
    counts_by_model = {}
    totals = {}
    for model in models:
        counts = Counter()
        total = 0
        for text in data.loc[data["model"] == model, "output"]:
            tokens = words(text)
            total += len(tokens)
            if kind == "Pronouns":
                counts.update(word for word in tokens if word in PRONOUN_FORMS)
            elif kind == "Nouns":
                counts.update(
                    str(word).casefold()
                    for word, tag in TextBlob(text).tags
                    if tag in {"NN", "NNS", "NNP", "NNPS"} and str(word).isalpha()
                )
            else:
                counts.update(
                    word for word in tokens
                    if not remove_stopwords or word not in ENGLISH_STOP_WORDS
                )
        counts_by_model[model] = counts
        totals[model] = total

    vocabulary = sorted(set().union(*(counts for counts in counts_by_model.values())))
    rows = []
    for model in models:
        for term in vocabulary:
            count = counts_by_model[model][term]
            rows.append({
                "Model": model,
                "Term": term,
                "Count": count,
                "Output words": totals[model],
                "Per 1,000 words": 1000 * count / totals[model] if totals[model] else 0.0,
            })
    return pd.DataFrame(
        rows, columns=["Model", "Term", "Count", "Output words", "Per 1,000 words"]
    )
