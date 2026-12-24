"""Display plot inputs and optionally include them in exported figures."""

import html
import json
import re
import textwrap

import streamlit as st


def plot_title_option():
    return st.sidebar.checkbox(
        "Include plot options in title",
        value=False,
        help="Include selected options in plot titles, limited to three lines.",
        key="include_plot_options_in_title",
    )


def format_options(options):
    """Keep short values and summarize long multi-selections."""
    parts = []
    for label, value in options.items():
        text = json.dumps(value, ensure_ascii=False, default=str)
        if isinstance(value, (list, tuple)) and len(value) > 1 and len(text) > 60:
            text = f"{len(value)} selected"
        parts.append(f"{label}: {text}")
    return "; ".join(parts)


def _title_lines(title, options, width):
    option_text = format_options(options)
    title = re.sub(r"(?i)<br\s*/?>", " ", title)
    title_lines = textwrap.wrap(
        title, width=width, max_lines=1 if option_text else 3, placeholder="..."
    )
    option_lines = textwrap.wrap(
        option_text,
        width=width,
        max_lines=3 - len(title_lines),
        placeholder="...",
        replace_whitespace=False,
        drop_whitespace=False,
    )
    return title_lines, option_lines


def _plotly_text(line):
    # Plotly displays &quot; literally; numeric entities render as quotation marks.
    return html.escape(line, quote=False).replace('"', "&#34;")


def _caption_value(value):
    return re.sub(r"([\\`*_\[\]<>])", r"\\\1", str(value))


def _plotly_caption(fig):
    parts = []
    title = fig.layout.title.text
    if title:
        parts.append(f"Data: {_caption_value(title)}")

    if any(trace.type == "pie" for trace in fig.data):
        parts.append("Slices: share of total (no axes)")
    else:
        for label, axis in (("X", fig.layout.xaxis), ("Y", fig.layout.yaxis)):
            if axis.title.text:
                parts.append(f"{label}: {_caption_value(axis.title.text.replace('_', ' '))}")
        for trace in fig.data:
            if trace.type == "heatmap":
                colorbar = trace.colorbar
                if trace.coloraxis:
                    colorbar = getattr(fig.layout, trace.coloraxis).colorbar
                if colorbar.title.text:
                    parts.append(f"Cells: {_caption_value(colorbar.title.text)}")
                break
    return " | ".join(parts)


def show_plotly(fig, options, include_options):
    caption = _plotly_caption(fig)
    if "db_sources" in st.session_state:
        options = {**options, "Databases": st.session_state["db_sources"]}
    title = fig.layout.title.text or ""
    title_lines, option_lines = _title_lines(title, options if include_options else {}, 45)
    if include_options or title_lines != ([title] if title else []):
        title_text = "<br>".join(_plotly_text(line) for line in title_lines)
        if option_lines:
            title_text += ("<br>" if title_text else "") + "<sup>"
            title_text += "<br>".join(_plotly_text(line) for line in option_lines) + "</sup>"
        extra_lines = max(0, len(title_lines) + len(option_lines) - 1)
        top = max(fig.layout.margin.t or 0, 80 + extra_lines * 18)
        fig.update_layout(
            title=dict(
                text=title_text,
                automargin=True,
                y=1,
                yanchor="top",
                pad=dict(t=20),
            ),
            margin=dict(t=top),
            height=(fig.layout.height or 450) + 20 + extra_lines * 18,
        )
    if include_options:
        st.plotly_chart(
            fig,
            use_container_width=True,
            config={"toImageButtonOptions": {"height": None, "width": None}},
        )
    else:
        st.plotly_chart(fig, use_container_width=True)
    if caption:
        st.caption(caption)


def show_matplotlib(fig, options, include_options):
    title = fig.axes[0].get_title() if fig.axes else ""
    caption = f"Data: {_caption_value(title)} | " if title else ""
    caption += "Word size: frequency (no axes)"
    if "db_sources" in st.session_state:
        options = {**options, "Databases": st.session_state["db_sources"]}
    title_lines, option_lines = _title_lines(title, options if include_options else {}, 75)
    if include_options:
        lines = title_lines + option_lines
        width, height = fig.get_size_inches()
        extra_height = len(lines) * 0.2
        fig.set_size_inches(width, height + extra_height)
        fig.subplots_adjust(top=(height - 0.4) / (height + extra_height))
        if fig.axes:
            fig.axes[0].set_title("")
        fig.suptitle("\n".join(lines), fontsize=9, y=0.99)
    elif fig.axes and title_lines != ([title] if title else []):
        fig.axes[0].set_title("\n".join(title_lines))
    st.pyplot(fig)
    st.caption(caption)
