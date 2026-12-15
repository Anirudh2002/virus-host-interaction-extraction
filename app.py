from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import live_predict as lp

TABLES = Path("outputs/tables")
FIGURES = Path("outputs/figures")
MODEL_DIR = Path("outputs/8_1_biobert_relation_model")
CORPUS_PATH = Path("data/processed/cleaned_virus_host_dataset.csv")

st.set_page_config(page_title="Virus-Host Interaction Extraction", layout="wide")


CHROME = {
    "surface": "#fcfcfb",
    "page": "#f9f9f7",
    "ink": "#0b0b0b",
    "ink_secondary": "#52514e",
    "ink_muted": "#898781",
    "gridline": "#e1e0d9",
    "axis": "#c3c2b7",
}

RELATION_COLORS = {
    "infection": "#2a78d6",       
    "resistance": "#e34948",     
    "unknown": "#898781",         
}
RELATION_ORDER = ["resistance", "infection", "unknown"]

ACCENT = RELATION_COLORS["infection"]
ACCENT_SECONDARY = "#4a3aa7"  
SEQUENTIAL_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

FONT_FAMILY = "system-ui, -apple-system, 'Segoe UI', sans-serif"

PAGES = [
    "Overview",
    "NER Performance",
    "Relation Extraction",
    "Resistance",
    "Virus-Host Network",
    "BioBERT Relation Model",
    "Live Prediction",
]

st.markdown(
    f"""
    <style>
    html, body, [class*="css"] {{ font-family: {FONT_FAMILY}; }}
    .stApp {{ background-color: {CHROME['page']}; }}

    /* ---- Sidebar ---- */
    section[data-testid="stSidebar"] {{
        background-color: {CHROME['surface']};
        border-right: 1px solid rgba(11,11,11,0.08);
    }}
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{
        color: {CHROME['ink_secondary']};
    }}
    section[data-testid="stSidebar"] .stRadio > div {{ gap: 2px; }}
    section[data-testid="stSidebar"] .stRadio label {{
        padding: 8px 12px;
        border-radius: 8px;
        transition: background-color 0.15s ease;
        width: 100%;
    }}
    section[data-testid="stSidebar"] .stRadio label:hover {{
        background-color: rgba(42,120,214,0.08);
    }}

    /* ---- Header banner ---- */
    .hero {{
        background: linear-gradient(120deg, {CHROME['ink']} 0%, #2c2b28 100%);
        border-radius: 14px;
        padding: 28px 32px;
        margin-bottom: 24px;
        box-shadow: 0 4px 18px rgba(11,11,11,0.14);
    }}
    .hero h1 {{
        color: #fcfcfb;
        font-size: 1.6rem;
        font-weight: 700;
        margin: 0 0 6px 0;
        letter-spacing: -0.01em;
    }}
    .hero p {{
        color: #c3c2b7;
        font-size: 0.92rem;
        margin: 0;
    }}
    .hero .hero-pill {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(255,255,255,0.08);
        border: 1px solid rgba(255,255,255,0.14);
        border-radius: 999px;
        padding: 4px 12px;
        font-size: 0.78rem;
        color: #e8e7e2;
        margin-top: 12px;
    }}

    /* ---- KPI cards (enhance stMetric into a card) ---- */
    [data-testid="stMetric"] {{
        background-color: {CHROME['surface']};
        border: 1px solid rgba(11,11,11,0.08);
        border-radius: 12px;
        padding: 18px 20px 14px 20px;
        box-shadow: 0 1px 3px rgba(11,11,11,0.05), 0 4px 12px rgba(11,11,11,0.04);
        transition: box-shadow 0.15s ease, transform 0.15s ease;
    }}
    [data-testid="stMetric"]:hover {{
        box-shadow: 0 2px 6px rgba(11,11,11,0.07), 0 8px 20px rgba(11,11,11,0.07);
        transform: translateY(-1px);
    }}
    [data-testid="stMetricLabel"] {{ color: {CHROME['ink_secondary']}; font-size: 0.82rem; }}
    [data-testid="stMetricValue"] {{ color: {CHROME['ink']}; font-weight: 700; }}

    /* ---- Section cards ---- */
    .section-card {{
        background-color: {CHROME['surface']};
        border: 1px solid rgba(11,11,11,0.08);
        border-radius: 12px;
        padding: 20px 22px;
        margin-bottom: 18px;
        box-shadow: 0 1px 3px rgba(11,11,11,0.04);
    }}
    .section-card h3, .section-card h4 {{ margin-top: 0; }}

    h1, h2, h3 {{ color: {CHROME['ink']}; letter-spacing: -0.01em; }}
    [data-testid="stExpander"] {{
        border: 1px solid rgba(11,11,11,0.10);
        border-radius: 10px;
    }}
    [data-testid="stDataFrame"] {{
        border: 1px solid rgba(11,11,11,0.10);
        border-radius: 8px;
    }}
    hr {{ border-color: {CHROME['gridline']}; }}
    .legend-strip {{ display: flex; gap: 18px; flex-wrap: wrap; margin: 4px 0 18px 0; }}
    .legend-chip {{ display: flex; align-items: center; gap: 6px; font-size: 0.82rem; color: {CHROME['ink_secondary']}; }}
    .legend-dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}

    .entity-chip {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(42,120,214,0.09);
        color: {ACCENT};
        border: 1px solid rgba(42,120,214,0.18);
        border-radius: 999px;
        padding: 4px 12px;
        font-size: 0.82rem;
        margin: 0 6px 6px 0;
    }}
    .entity-chip.host {{
        background: rgba(74,58,167,0.09);
        color: {ACCENT_SECONDARY};
        border-color: rgba(74,58,167,0.18);
    }}
    .verdict-badge {{
        display: inline-block;
        border-radius: 8px;
        padding: 3px 10px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.02em;
        text-transform: uppercase;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def section_start(title: str | None = None) -> None:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    if title:
        st.subheader(title)


def section_end() -> None:
    st.markdown("</div>", unsafe_allow_html=True)


def relation_legend() -> None:
    chips = "".join(
        f'<div class="legend-chip"><span class="legend-dot" style="background:{RELATION_COLORS[r]}"></span>{r}</div>'
        for r in RELATION_ORDER
    )
    st.markdown(f'<div class="legend-strip">{chips}</div>', unsafe_allow_html=True)


def relation_badge(relation: str, confidence: float | None = None) -> str:
    color = RELATION_COLORS.get(relation, CHROME["ink_muted"])
    label = relation.upper()
    if confidence is not None:
        label += f" · {confidence * 100:.0f}%"
    return (
        f'<span class="verdict-badge" style="background:{color}20; color:{color}; '
        f'border:1px solid {color}55;">{label}</span>'
    )


def themed(fig: go.Figure, legend: bool = False, height: int | None = None) -> go.Figure:
    fig.update_layout(
        paper_bgcolor=CHROME["surface"],
        plot_bgcolor=CHROME["surface"],
        font=dict(family=FONT_FAMILY, color=CHROME["ink_secondary"], size=13),
        title_font=dict(color=CHROME["ink"], size=15),
        margin=dict(l=10, r=10, t=40 if fig.layout.title.text else 20, b=10),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color=CHROME["ink_secondary"])),
        bargap=0.3,
        hoverlabel=dict(bgcolor=CHROME["surface"], font=dict(family=FONT_FAMILY, color=CHROME["ink"])),
    )
    fig.update_xaxes(gridcolor=CHROME["gridline"], linecolor=CHROME["axis"], zeroline=False, tickfont=dict(color=CHROME["ink_muted"]))
    fig.update_yaxes(gridcolor=CHROME["gridline"], linecolor=CHROME["axis"], zeroline=False, tickfont=dict(color=CHROME["ink_muted"]))
    if height:
        fig.update_layout(height=height)
    return fig


def relation_bar(df: pd.DataFrame, x: str, y: str, title: str | None = None, orientation: str = "v") -> go.Figure:
    ordered = df.set_index(x).reindex([r for r in RELATION_ORDER if r in df[x].values]).reset_index()
    fig = px.bar(
        ordered, x=x if orientation == "v" else y, y=y if orientation == "v" else x,
        orientation=orientation, title=title,
        color=x, color_discrete_map=RELATION_COLORS,
    )
    fig.update_traces(marker_line_width=0)
    return themed(fig, legend=False)


@st.cache_data
def load_csv(name: str) -> pd.DataFrame | None:
    path = TABLES / name
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data
def load_corpus() -> pd.DataFrame | None:
    if not CORPUS_PATH.exists():
        return None
    return pd.read_csv(CORPUS_PATH)


@st.cache_data
def corpus_kpis() -> dict[str, str] | None:
    df = load_corpus()
    if df is None:
        return None
    return {
        "Abstracts": f"{len(df):,}",
        "Unique viruses": f"{df['virus'].nunique():,}",
        "Unique hosts": f"{df['host'].nunique():,}",
        "Year range": f"{int(df['year'].min())}-{int(df['year'].max())}",
    }


def kpi_strip() -> None:
    kpis = corpus_kpis()
    if kpis is None:
        return
    for col, (label, value) in zip(st.columns(len(kpis)), kpis.items()):
        col.metric(label, value)
    st.markdown("<br>", unsafe_allow_html=True)


def missing(name: str) -> None:
    st.warning(f"`{name}` not found in outputs/tables/. Run the pipeline stage that produces it first.")


st.markdown(
    """
    <div class="hero">
        <h1>Virus-Host Interaction Extraction</h1>
        <p>COMP702 dissertation pipeline -- poxvirus corpus, rule-based + BioBERT relation classification</p>
        <span class="hero-pill">Rule-based classifier: 71.7% macro-F1 (dev) · 69.7% (test)</span>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("Evaluation status -- read before citing any number below", expanded=False):
    st.markdown(
        "- Relation classification is evaluated against `outputs/tables/9_1_relation_expert_review.csv` "
        "(178 rows) -- **LLM-drafted, then reviewed/corrected by the author, not an independently "
        "expert-annotated gold standard.** See `README.md` → Known limitations for the full "
        "provenance disclosure before citing any number here in the video or dissertation.\n"
        "- Negation handling is a character-window heuristic, not dependency-parse-based scope "
        "resolution -- the mechanism RESISTANCE detection depends on most.\n"
        "- NER is a dictionary/gazetteer lookup built from this corpus's own labels, not a "
        "fine-tuned token classifier -- it won't generalise to unseen virus/host names.\n"
        "- Full detail in `README.md` → Known limitations."
    )

with st.sidebar:
    st.markdown("### Navigate")
    page = st.radio(
        "Navigate",
        options=PAGES,
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("COMP702 · University of Liverpool")
    st.caption("BioBERT-based virus-host interaction extraction")

kpi_strip()

if page == "Overview":
    if load_corpus() is not None:
        col1, col2 = st.columns(2)
        with col1:
            section_start("Publications per year")
            if (FIGURES / "publication_trend.png").exists():
                st.image(str(FIGURES / "publication_trend.png"), width="stretch")
            section_end()
        with col2:
            section_start("Top 15 viruses by record count")
            if (FIGURES / "top_15_viruses.png").exists():
                st.image(str(FIGURES / "top_15_viruses.png"), width="stretch")
            section_end()
    else:
        st.warning(
            f"`{CORPUS_PATH}` not found -- it's gitignored (contains abstract text). "
            "Run `2_data_preprocessing.py` against `poxviruses_papers.xlsx` to regenerate it."
        )

elif page == "NER Performance":
    ner_sentences = load_csv("4_5_sentence_level_ner_review.csv")
    if ner_sentences is not None:
        ner_sentences = ner_sentences.copy()
        ner_sentences["total_entities"] = ner_sentences["virus_count"] + ner_sentences["host_count"]

        c1, c2, c3 = st.columns(3)
        c1.metric("Sentences scanned", f"{len(ner_sentences):,}")
        c2.metric("Sentences with a virus mention", f"{(ner_sentences['virus_count'] > 0).sum():,}")
        c3.metric("Sentences with a host mention", f"{(ner_sentences['host_count'] > 0).sum():,}")

        st.markdown("<br>", unsafe_allow_html=True)
        section_start("Entities detected per sentence")
        counts = ner_sentences["total_entities"].clip(upper=5).value_counts().sort_index().reset_index()
        counts.columns = ["entities_in_sentence", "sentence_count"]
        counts["entities_in_sentence"] = counts["entities_in_sentence"].replace({5: "5+"}).astype(str)
        fig = px.bar(counts, x="entities_in_sentence", y="sentence_count",
                     labels={"entities_in_sentence": "Entities in sentence", "sentence_count": "Sentences"})
        fig.update_traces(marker_color=ACCENT, marker_line_width=0)
        st.plotly_chart(themed(fig), width="stretch")
        section_end()

        ner_eval = load_csv("9_2_ner_evaluation_summary.csv")
        if ner_eval is not None:
            section_start("Expert-review accuracy (150-sentence sample)")
            cols = st.columns(len(ner_eval))
            for col, (_, row) in zip(cols, ner_eval.iterrows()):
                col.metric(
                    f"{row['entity_type'].capitalize()} -- fully correct",
                    f"{row['proportion_fully_correct'] * 100:.1f}%",
                    f"{int(row['scored'])} scored",
                )
            st.caption(
                "Coarse per-sentence correctness judgement, not entity-level precision/recall -- "
                "see README.md's Accuracy summary for the caveat on what this does and doesn't measure."
            )
            section_end()

        st.caption(
            "No entity_extraction_metrics.csv here by design -- the previous version compared "
            "detections against the source spreadsheet's virus/host columns as if they were gold "
            "labels, which they aren't (see the evaluation-status note above). "
            "`outputs/tables/9_1_ner_expert_review.csv` is the sentence-level sample built for "
            "independent expert scoring instead."
        )
    else:
        missing("4_5_sentence_level_ner_review.csv")

elif page == "Relation Extraction":
    relations = load_csv("classified_relation_results.csv")
    if relations is not None:
        relation_legend()
        section_start("Label distribution")
        counts = relations["relation_type"].value_counts().reset_index()
        counts.columns = ["relation_type", "count"]
        st.plotly_chart(relation_bar(counts, "relation_type", "count"), width="stretch")
        section_end()

        section_start("Browse predictions")
        c1, c2, c3 = st.columns(3)
        virus_filter = c1.multiselect("Virus", sorted(relations["virus"].dropna().unique()))
        host_filter = c2.multiselect("Host", sorted(relations["host"].dropna().unique()))
        relation_filter = c3.multiselect("Relation", RELATION_ORDER)

        filtered = relations
        if virus_filter:
            filtered = filtered[filtered["virus"].isin(virus_filter)]
        if host_filter:
            filtered = filtered[filtered["host"].isin(host_filter)]
        if relation_filter:
            filtered = filtered[filtered["relation_type"].isin(relation_filter)]

        st.caption(f"{len(filtered):,} of {len(relations):,} rows")
        st.dataframe(
            filtered[["PMID", "virus", "host", "evidence_sentence", "relation_type", "confidence"]],
            width="stretch", hide_index=True, height=400,
        )
        section_end()
    else:
        missing("classified_relation_results.csv")

elif page == "Resistance":
    summary = load_csv("resistance_summary.csv")
    if summary is not None:
        cols = st.columns(len(summary))
        for col, (_, row) in zip(cols, summary.iterrows()):
            col.metric(row["category"], f"{int(row['count']):,}")

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        section_start("Top resistance pairs")
        top_res = load_csv("top_resistance_pairs.csv")
        if top_res is not None:
            st.dataframe(top_res.head(20), width="stretch", hide_index=True)
        else:
            missing("top_resistance_pairs.csv")
        section_end()
    with col2:
        section_start("Resistance count by host")
        host_res = load_csv("host_resistance_summary.csv")
        if host_res is not None:
            fig = px.bar(host_res.head(15), x="host", y="resistance_count")
            fig.update_traces(marker_color=RELATION_COLORS["resistance"], marker_line_width=0)
            st.plotly_chart(themed(fig), width="stretch")
        else:
            missing("host_resistance_summary.csv")
        section_end()

    virus_res = load_csv("virus_resistance_summary.csv")
    if virus_res is not None:
        section_start("Resistance count by virus")
        fig = px.bar(virus_res.head(15), x="virus", y="resistance_count")
        fig.update_traces(marker_color=RELATION_COLORS["resistance"], marker_line_width=0)
        st.plotly_chart(themed(fig), width="stretch")
        section_end()

    section_start("Biological pattern summary")
    patterns = load_csv("biological_pattern_summary.csv")
    if patterns is not None:
        st.dataframe(patterns, width="stretch", hide_index=True, height=300)
    else:
        missing("biological_pattern_summary.csv")
    section_end()

elif page == "Virus-Host Network":
    section_start()
    if (FIGURES / "virus_host_network_final.png").exists():
        st.image(str(FIGURES / "virus_host_network_final.png"), width="stretch")
    else:
        st.warning("Network figure not found. Run `6_1_virus_host_network.py`.")
    section_end()

    stats = load_csv("network_statistics.csv")
    if stats is not None:
        cols = st.columns(len(stats))
        for col, (_, row) in zip(cols, stats.iterrows()):
            col.metric(row["metric"], row["value"])

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        section_start("Top viruses by centrality")
        vnet = load_csv("virus_network_analysis.csv")
        if vnet is not None:
            top_vnet = vnet.sort_values("degree_centrality", ascending=False).head(12)
            fig = px.bar(top_vnet, x="degree_centrality", y="virus", orientation="h")
            fig.update_traces(marker_color=ACCENT, marker_line_width=0)
            fig.update_yaxes(categoryorder="total ascending")
            st.plotly_chart(themed(fig, height=360), width="stretch")
        section_end()
    with col2:
        section_start("Top hosts by centrality")
        hnet = load_csv("host_network_analysis.csv")
        if hnet is not None:
            top_hnet = hnet.sort_values("degree_centrality", ascending=False).head(12)
            fig = px.bar(top_hnet, x="degree_centrality", y="host", orientation="h")
            fig.update_traces(marker_color=ACCENT_SECONDARY, marker_line_width=0)
            fig.update_yaxes(categoryorder="total ascending")
            st.plotly_chart(themed(fig, height=360), width="stretch")
        section_end()

elif page == "BioBERT Relation Model":
    results = load_csv("8_1_relation_results.csv")
    if results is not None:
        accuracy = results["correct"].mean()
        c1, c2 = st.columns(2)
        c1.metric("Validation accuracy", f"{accuracy * 100:.1f}%")
        c2.metric("Validation rows", f"{len(results):,}")
        st.caption(
            "Computed on a paper-level split of the pattern classifier's own weak labels -- "
            "not the gold set. On gold data BioBERT gets 0.00 RESISTANCE F1 -- see README.md's "
            "Accuracy summary. The rule-based classifier (Relation Extraction page) is the "
            "stronger approach for RESISTANCE specifically."
        )

        st.markdown("<br>", unsafe_allow_html=True)
        section_start("Predicted vs actual")
        ct = pd.crosstab(results["relation_type"], results["predicted_relation"])
        ct = ct.reindex(index=[r for r in RELATION_ORDER if r in ct.index],
                         columns=[r for r in RELATION_ORDER if r in ct.columns])
        fig = px.imshow(
            ct, text_auto=True, aspect="auto",
            labels=dict(x="Predicted", y="Actual", color="Count"),
            color_continuous_scale=SEQUENTIAL_BLUE,
        )
        fig.update_traces(xgap=2, ygap=2)
        st.plotly_chart(themed(fig), width="stretch")
        section_end()

        section_start("Misclassified examples")
        wrong = results[~results["correct"]][["PMID", "virus", "host", "relation_type", "predicted_relation", "confidence"]]
        st.dataframe(wrong, width="stretch", hide_index=True, height=300)
        section_end()
    else:
        missing("8_1_relation_results.csv")

elif page == "Live Prediction":
    st.caption(
        "Type any sentence in natural language -- entities are detected the same way the pipeline "
        "does (scientific names AND common-name synonyms, e.g. \"mice\" resolves to \"mus musculus\"). "
        "Both classifiers run on the detected pair: the rule-based classifier (the stronger approach "
        "for RESISTANCE -- see README.md) and, if trained, the fine-tuned BioBERT model."
    )

    default_sentence = (
        "Sheeppox virus failed to replicate in cattle despite repeated experimental inoculation."
    )
    sentence = st.text_area("Sentence", value=default_sentence, height=100)

    detected = lp.analyze_sentence(sentence) if sentence.strip() else {"viruses": [], "hosts": [], "is_multi_entity_sentence": False}

    chip_html = "".join(f'<span class="entity-chip">{v}</span>' for v in detected["viruses"])
    chip_html += "".join(f'<span class="entity-chip host">{h}</span>' for h in detected["hosts"])
    if chip_html:
        st.markdown(f"**Detected entities:** {chip_html}", unsafe_allow_html=True)
    elif sentence.strip():
        st.info("No known virus/host names detected in this sentence yet -- try editing it, or pick a pair manually below.")

    sentence_key = str(hash(sentence))

    c1, c2 = st.columns(2)
    virus_options = detected["viruses"] or [""]
    host_options = detected["hosts"] or [""]
    virus = c1.selectbox(
        "Virus (auto-detected, editable list)",
        options=virus_options + ["-- type manually --"],
        key=f"virus_select_{sentence_key}",
    )
    if virus == "-- type manually --":
        virus = c1.text_input("Virus mention", value="sheeppox virus", key=f"virus_manual_{sentence_key}")
    host = c2.selectbox(
        "Host (auto-detected, editable list)",
        options=host_options + ["-- type manually --"],
        key=f"host_select_{sentence_key}",
    )
    if host == "-- type manually --":
        host = c2.text_input("Host mention", value="cattle", key=f"host_manual_{sentence_key}")

    if detected["is_multi_entity_sentence"]:
        st.warning(
            "This sentence names more than one virus and/or host -- the pipeline's own "
            "multi-entity-sentence confidence discount would apply here too, because the "
            "keyword scorer cannot tell which of several co-occurring entities a keyword "
            "actually refers to. Pick the specific pair the sentence actually asserts "
            "before trusting the prediction."
        )

    if st.button("Predict relation", type="primary"):
        if not virus or not host:
            st.error("Need both a virus and a host to classify.")
        else:
            rule_result = lp.classify_relation(sentence, virus, host, detected["is_multi_entity_sentence"])

            col_rule, col_bert = st.columns(2)

            with col_rule:
                section_start("Rule-based classifier")
                st.markdown(
                    relation_badge(rule_result["relation_type"], rule_result["confidence"]),
                    unsafe_allow_html=True,
                )
                st.markdown(f"**Matched keywords:** {rule_result['matched_keywords'] or '--'}")
                st.caption(rule_result["reason"])
                section_end()

            with col_bert:
                section_start("Fine-tuned BioBERT")
                if not (MODEL_DIR / "model.safetensors").exists():
                    st.info(f"No trained model at `{MODEL_DIR}`. Run `8_1_biobert_relation_extraction.py` first.")
                else:
                    import re as _re

                    def mark_entity(text: str, mention: str, tag: str) -> tuple[str, bool]:
                        pattern = _re.compile(r"(?<![a-z])" + _re.escape(mention.lower()) + r"(?![a-z])", _re.IGNORECASE)
                        match = pattern.search(text)
                        if not match:
                            return text, False
                        marked = text[:match.start()] + f"[{tag}] " + match.group() + f" [/{tag}]" + text[match.end():]
                        return marked, True

                    @st.cache_resource
                    def load_model():
                        from transformers import AutoModelForSequenceClassification, AutoTokenizer
                        tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
                        mdl = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
                        mdl.eval()
                        return tok, mdl

                    tokenizer, model = load_model()

                    literal_host = lp.find_literal_mention(sentence, host, lp.HOST_SYNONYMS) if host else None
                    literal_virus = lp.find_literal_mention(sentence, virus, lp.VIRUS_SYNONYMS) if virus else None

                    if literal_host is None or literal_virus is None:
                        st.warning(
                            "BioBERT's training format needs both mentions to appear (as the "
                            "scientific name or a known synonym) in the sentence text -- couldn't "
                            "locate one of them here. Rule-based result on the left still applies."
                        )
                    else:
                        marked, host_found = mark_entity(sentence, literal_host, "HOST")
                        marked, virus_found = mark_entity(marked, literal_virus, "VIRUS")
                        assert host_found and virus_found
                        import torch

                        inputs = tokenizer(marked, return_tensors="pt", truncation=True, max_length=256)
                        with torch.no_grad():
                            logits = model(**inputs).logits
                        probs = torch.softmax(logits, dim=1)[0]
                        id2label = model.config.id2label
                        pred_df = pd.DataFrame({
                            "relation": [id2label[i] for i in range(len(probs))],
                            "probability": probs.tolist(),
                        }).sort_values("probability", ascending=False)
                        top = pred_df.iloc[0]
                        st.markdown(
                            relation_badge(top["relation"], top["probability"]),
                            unsafe_allow_html=True,
                        )
                        fig = px.bar(pred_df, x="probability", y="relation", orientation="h", color="relation",
                                     title="Predicted relation probabilities",
                                     color_discrete_map=RELATION_COLORS)
                        fig.update_yaxes(categoryorder="total ascending")
                        fig.update_traces(marker_line_width=0)
                        fig.update_xaxes(range=[0, 1], tickformat=".0%")
                        st.plotly_chart(themed(fig, legend=False, height=220), width="stretch")
                        st.caption(
                            "BioBERT gets 0.00 RESISTANCE F1 on gold data -- treat a RESISTANCE "
                            "disagreement here as BioBERT's known failure mode, not the rule-based "
                            "classifier being wrong."
                        )
                section_end()
