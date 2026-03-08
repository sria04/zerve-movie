import streamlit as st
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from difflib import SequenceMatcher

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🎬 CineMatch — Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Dark Cinema Theme CSS ─────────────────────────────────────────────────────
st.markdown("""
<style>
  .stApp {
    background-color: #0d0d0f;
    color: #fbfbff;
    font-family: 'Inter', sans-serif;
  }
  .hero-header {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    border-radius: 16px;
    padding: 2.5rem 2rem 2rem 2rem;
    margin-bottom: 2rem;
    border: 1px solid #ffd40030;
    box-shadow: 0 0 40px #ffd40015;
  }
  .hero-title {
    font-size: 2.8rem;
    font-weight: 800;
    color: #ffd400;
    margin: 0;
    letter-spacing: -1px;
  }
  .hero-subtitle {
    color: #909094;
    font-size: 1.05rem;
    margin-top: 0.4rem;
  }
  .input-section {
    background: #1a1a20;
    border: 1px solid #2a2a35;
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1.5rem;
  }
  .section-label {
    color: #ffd400;
    font-size: 0.85rem;
    font-weight: 600;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 1rem;
  }
  .rec-card {
    background: linear-gradient(135deg, #1a1a2e 0%, #1d1d28 100%);
    border: 1px solid #2a2a40;
    border-radius: 14px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
    transition: border-color 0.2s;
    position: relative;
    overflow: hidden;
  }
  .rec-card:hover { border-color: #ffd40060; }
  .rec-rank {
    position: absolute;
    top: 1.2rem;
    right: 1.4rem;
    font-size: 2.5rem;
    font-weight: 900;
    color: #ffd40015;
    line-height: 1;
  }
  .rec-title {
    font-size: 1.25rem;
    font-weight: 700;
    color: #fbfbff;
    margin-bottom: 0.25rem;
  }
  .rec-meta-row {
    display: flex;
    gap: 0.8rem;
    flex-wrap: wrap;
    align-items: center;
    margin-bottom: 0.75rem;
  }
  .meta-badge {
    background: #2a2a40;
    color: #A1C9F4;
    border-radius: 20px;
    padding: 0.2rem 0.75rem;
    font-size: 0.78rem;
    font-weight: 600;
    border: 1px solid #A1C9F420;
  }
  .meta-badge.year { color: #8DE5A1; background: #1a2e1f; border-color: #8DE5A120; }
  .meta-badge.director { color: #FFB482; background: #2e1f0a; border-color: #FFB48220; }
  .plot-snippet {
    color: #909094;
    font-size: 0.88rem;
    line-height: 1.55;
    margin-top: 0.6rem;
    border-left: 3px solid #ffd40030;
    padding-left: 0.8rem;
  }
  .confidence-label {
    color: #fbfbff;
    font-size: 0.82rem;
    font-weight: 600;
    margin-bottom: 0.3rem;
  }
  .conf-bar-bg {
    background: #2a2a35;
    border-radius: 100px;
    height: 8px;
    overflow: hidden;
    margin-bottom: 0.9rem;
  }
  .conf-bar-fill {
    height: 100%;
    border-radius: 100px;
    background: linear-gradient(90deg, #ffd400, #ff9500);
  }
  .stTextInput > div > input {
    background-color: #141418 !important;
    color: #fbfbff !important;
    border: 1px solid #2a2a40 !important;
    border-radius: 8px !important;
  }
  .stTextInput > div > input:focus {
    border-color: #ffd400 !important;
    box-shadow: 0 0 0 1px #ffd40040 !important;
  }
  .stButton > button {
    background: linear-gradient(135deg, #ffd400 0%, #ff9500 100%) !important;
    color: #0d0d0f !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.5rem 2rem !important;
    font-size: 1rem !important;
  }
  .stButton > button:hover { opacity: 0.9 !important; transform: translateY(-1px) !important; }
  button[kind="secondary"] {
    background: #1a1a20 !important;
    color: #909094 !important;
    border: 1px solid #2a2a40 !important;
    border-radius: 8px !important;
  }
  .results-header {
    color: #ffd400;
    font-size: 1rem;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
    padding: 1rem 0 0.5rem 0;
    border-bottom: 1px solid #2a2a35;
    margin-bottom: 1.2rem;
  }
  .no-results { text-align: center; padding: 3rem 1rem; color: #909094; }
  ::-webkit-scrollbar { width: 6px; }
  ::-webkit-scrollbar-track { background: #141418; }
  ::-webkit-scrollbar-thumb { background: #2a2a40; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ── Data loading & embedding (fully standalone — no Zerve canvas dependency) ──

@st.cache_resource(show_spinner="🎬 Loading & indexing 33,830 movies… (first run ~60s)")
def build_index():
    """
    Load CSV, clean data, build TF-IDF + LSA embeddings — all inline.
    Cached permanently for the session so subsequent interactions are instant.
    """
    # 1. Load raw CSV (must be present at app root or same directory)
    df = pd.read_csv("wiki_movie_plots_deduped.csv")

    # 2. Rename columns
    df = df.rename(columns={
        "Release Year": "year",
        "Title":        "title",
        "Origin/Ethnicity": "origin",
        "Director":     "director",
        "Cast":         "cast",
        "Genre":        "genre",
        "Wiki Page":    "wiki_page",
        "Plot":         "plot",
    })

    # 3. Drop rows with no plot / no title
    df = df[df["plot"].notna() & (df["plot"].str.strip() != "")]
    df = df[df["title"].notna() & (df["title"].str.strip() != "")]

    # 4. Fill missing metadata
    df["genre"]    = df["genre"].fillna("unknown").str.strip()
    df["director"] = df["director"].fillna("unknown").str.strip()
    df["cast"]     = df["cast"].fillna("unknown").str.strip()
    df["year"]     = pd.to_numeric(df["year"], errors="coerce").fillna(0).astype(int)

    # 5. Deduplicate
    df = df.drop_duplicates(subset=["title", "year"], keep="first")
    df["_plot_norm"] = df["plot"].str.lower().str.strip()
    df = df.drop_duplicates(subset=["_plot_norm"], keep="first").drop(columns=["_plot_norm"])
    df = df.reset_index(drop=True)

    # 6. Build metadata & plot DataFrames
    meta = df[["title", "genre", "year", "director", "cast"]].copy()
    meta["plot_snippet"] = df["plot"].str[:300]
    plots_full = df[["title", "genre", "year", "plot"]].copy()

    # 7. Build embedding texts (title + genre + plot)
    texts = (
        "Title: " + plots_full["title"] + ". Genre: " + plots_full["genre"] + ". " + plots_full["plot"]
    ).tolist()

    # 8. TF-IDF vectorization
    tfidf_vec = TfidfVectorizer(
        max_features=100_000,
        sublinear_tf=True,
        strip_accents="unicode",
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
    )
    tfidf_matrix = tfidf_vec.fit_transform(texts)

    # 9. LSA — 384 dimensions
    svd_model = TruncatedSVD(n_components=384, n_iter=5, random_state=42)
    lsa_emb   = svd_model.fit_transform(tfidf_matrix)

    # 10. L2-normalise for cosine similarity via dot product
    emb_matrix = normalize(lsa_emb, norm="l2").astype(np.float32)

    return meta, emb_matrix, tfidf_vec, svd_model


meta, emb_matrix, tfidf_vec, svd_model = build_index()


@st.cache_data(show_spinner=False)
def get_title_list():
    return sorted(meta["title"].tolist())

all_titles = get_title_list()


# ── Recommendation helpers ────────────────────────────────────────────────────

def _fuzzy_ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()

def _find_movie_index(user_input: str, threshold: float = 0.80):
    title_lower = user_input.strip().lower()
    exact = meta.index[meta["title"].str.lower() == title_lower].tolist()
    if exact:
        return exact[0], "exact"
    ratios = meta["title"].str.lower().apply(lambda t: _fuzzy_ratio(title_lower, t))
    best_idx = ratios.idxmax()
    if ratios[best_idx] >= threshold:
        return best_idx, f"fuzzy({ratios[best_idx]:.2f})"
    return None, None

def _embed_query(text: str) -> np.ndarray:
    vec = tfidf_vec.transform([text])
    lsa = svd_model.transform(vec)
    return normalize(lsa, norm="l2").astype(np.float32)[0]

def _genre_similarity(genres_a: list, genres_b_str: str) -> float:
    def parse(g):
        return set(x.strip().lower() for x in g.split(",") if x.strip() != "unknown")
    set_a = set()
    for g in genres_a:
        set_a |= parse(g)
    set_b = parse(genres_b_str)
    if not set_a or not set_b:
        return 0.5
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return inter / union if union else 0.0

def _year_similarity(years_a: list, year_b: int, sigma: float = 15.0) -> float:
    if year_b == 0:
        return 0.5
    sims = []
    for y in years_a:
        if y == 0:
            sims.append(0.5)
        else:
            diff = abs(y - year_b)
            sims.append(float(np.exp(-(diff ** 2) / (2 * sigma ** 2))))
    return float(np.mean(sims))

def _dc_similarity(dc_tokens_a: set, dc_str_b: str) -> float:
    def tokenize(s):
        return set(t.strip().lower() for t in s.replace(",", " ").split()
                   if len(t) > 2 and t.lower() != "unknown")
    set_b = tokenize(dc_str_b)
    if not dc_tokens_a or not set_b:
        return 0.0
    inter = len(dc_tokens_a & set_b)
    union = len(dc_tokens_a | set_b)
    return inter / union if union else 0.0

def run_recommendations(user_inputs: list, top_n: int = 10, max_per_director: int = 2):
    inputs = [u for u in user_inputs if u.strip()]
    if not inputs:
        return None, []

    query_vecs, query_genres, query_years = [], [], []
    query_dc_tok = set()
    matched_indices = set()
    input_log = []

    for ui in inputs:
        movie_idx, match_type = _find_movie_index(ui)
        if movie_idx is not None:
            q_vec    = emb_matrix[movie_idx]
            q_genre  = meta.at[movie_idx, "genre"]
            q_year   = int(meta.at[movie_idx, "year"])
            dir_tok  = set(meta.at[movie_idx, "director"].lower().split())
            cast_tok = set(t.strip().lower() for t in meta.at[movie_idx, "cast"].split(",") if len(t.strip()) > 2)
            query_dc_tok |= dir_tok | cast_tok
            matched_indices.add(movie_idx)
            input_log.append((ui, meta.at[movie_idx, "title"], match_type))
        else:
            q_vec    = _embed_query(ui)
            q_genre  = "unknown"
            q_year   = 0
            input_log.append((ui, None, "free-text"))
        query_vecs.append(q_vec)
        query_genres.append(q_genre)
        query_years.append(q_year)

    query_matrix = np.stack(query_vecs, axis=0)
    cos_matrix   = query_matrix @ emb_matrix.T
    plot_sim      = cos_matrix.mean(axis=0)

    n = len(meta)
    genre_sim = np.zeros(n, dtype=np.float32)
    year_sim  = np.zeros(n, dtype=np.float32)
    dc_sim    = np.zeros(n, dtype=np.float32)
    for i in range(n):
        genre_sim[i] = _genre_similarity(query_genres, meta.at[i, "genre"])
        year_sim[i]  = _year_similarity(query_years, int(meta.at[i, "year"]))
        dc_sim[i]    = _dc_similarity(query_dc_tok, meta.at[i, "director"] + " " + meta.at[i, "cast"])

    composite = 0.40 * plot_sim + 0.35 * genre_sim + 0.15 * year_sim + 0.10 * dc_sim
    for idx in matched_indices:
        composite[idx] = -1.0

    ranked_indices = np.argsort(composite)[::-1]
    director_counts = {}
    results = []
    for idx in ranked_indices:
        if len(results) >= top_n:
            break
        row_meta = meta.iloc[idx]
        director = row_meta["director"].strip()
        d_key = director.lower()
        if d_key != "unknown":
            if director_counts.get(d_key, 0) >= max_per_director:
                continue
            director_counts[d_key] = director_counts.get(d_key, 0) + 1
        results.append({
            "rank":            len(results) + 1,
            "title":           row_meta["title"],
            "genre":           row_meta["genre"],
            "year":            int(row_meta["year"]),
            "director":        director,
            "plot_snippet":    row_meta["plot_snippet"][:220].strip() + "…",
            "confidence_pct":  round(float(composite[idx]) * 100, 1),
            "score_breakdown": {
                "plot":  round(float(plot_sim[idx])  * 100, 1),
                "genre": round(float(genre_sim[idx]) * 100, 1),
                "year":  round(float(year_sim[idx])  * 100, 1),
                "dc":    round(float(dc_sim[idx])    * 100, 1),
            },
        })
    return pd.DataFrame(results), input_log


# ── Session state ─────────────────────────────────────────────────────────────
if "results_df" not in st.session_state:
    st.session_state.results_df = None
if "input_log" not in st.session_state:
    st.session_state.input_log = []
if "inputs" not in st.session_state:
    st.session_state.inputs = [""] * 5


# ── Hero header ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
  <div class="hero-title">🎬 CineMatch</div>
  <div class="hero-subtitle">
    AI-powered movie recommendations from a library of 33,830+ films.<br>
    Enter up to 5 movies you love — we'll find your next obsession.
  </div>
</div>
""", unsafe_allow_html=True)


# ── Input form ────────────────────────────────────────────────────────────────
st.markdown('<div class="input-section">', unsafe_allow_html=True)
st.markdown('<div class="section-label">🎞 Your Favourite Movies (up to 5)</div>', unsafe_allow_html=True)
st.caption("Start typing a title — select from the list or type freely for text-based matching.")

col_inputs = st.columns([1, 1])
input_labels = ["Movie 1 (required)", "Movie 2", "Movie 3", "Movie 4", "Movie 5"]
new_inputs = [""] * 5

for i, label in enumerate(input_labels):
    col = col_inputs[i % 2]
    with col:
        current_val = st.session_state.inputs[i]
        typed = st.text_input(
            label,
            value=current_val,
            key=f"inp_{i}",
            placeholder="e.g. The Dark Knight" if i == 0 else "Optional…",
        )
        if typed and len(typed) >= 2:
            typed_lower = typed.lower()
            suggestions = [t for t in all_titles if typed_lower in t.lower()][:8]
            if suggestions:
                selected = st.selectbox(
                    f"Suggestions for input {i+1}",
                    options=["— type or pick —"] + suggestions,
                    key=f"sel_{i}",
                    label_visibility="collapsed",
                )
                if selected != "— type or pick —":
                    typed = selected
        new_inputs[i] = typed

st.markdown('</div>', unsafe_allow_html=True)


# ── Action buttons ────────────────────────────────────────────────────────────
btn_col1, btn_col2, btn_col3 = st.columns([2, 1, 4])
with btn_col1:
    search_clicked = st.button("🔍 Find My Movies", use_container_width=True)
with btn_col2:
    reset_clicked = st.button("↺ Reset", use_container_width=True)

if reset_clicked:
    st.session_state.inputs = [""] * 5
    st.session_state.results_df = None
    st.session_state.input_log = []
    st.rerun()

if search_clicked:
    st.session_state.inputs = new_inputs
    active_inputs = [v for v in new_inputs if v.strip()]
    if not active_inputs:
        st.warning("⚠️ Please enter at least one movie title.")
    else:
        with st.spinner("🤖 Computing recommendations…"):
            results_df, input_log = run_recommendations(active_inputs, top_n=10)
        st.session_state.results_df = results_df
        st.session_state.input_log = input_log


# ── Results ───────────────────────────────────────────────────────────────────
if st.session_state.results_df is not None and len(st.session_state.results_df) > 0:
    results_df = st.session_state.results_df
    input_log  = st.session_state.input_log

    with st.expander("📋 How we interpreted your inputs", expanded=False):
        for (original, matched, mtype) in input_log:
            if matched:
                color = "#17b26a" if "exact" in mtype else "#ffd400"
                st.markdown(
                    f'<span style="color:{color}">✓</span> '
                    f'<b style="color:#fbfbff">"{original}"</b> → matched '
                    f'<em style="color:#A1C9F4">"{matched}"</em> '
                    f'<span style="color:#909094;font-size:0.85em">[{mtype}]</span>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<span style="color:#FFB482">~</span> '
                    f'<b style="color:#fbfbff">"{original}"</b> → '
                    f'<span style="color:#909094">embedded as free text</span>',
                    unsafe_allow_html=True,
                )

    st.markdown(f'<div class="results-header">🏆 Top {len(results_df)} Recommendations</div>', unsafe_allow_html=True)

    for _, row in results_df.iterrows():
        conf   = row["confidence_pct"]
        conf_w = max(2, min(100, conf))
        bd     = row["score_breakdown"]
        genre_display    = row["genre"].replace(",", " · ").title() if row["genre"] != "unknown" else "Unknown Genre"
        year_display     = str(row["year"]) if row["year"] > 0 else "N/A"
        director_display = row["director"] if row["director"].lower() != "unknown" else "Unknown Director"
        director_display = director_display.replace("Director: ", "").replace("Directors: ", "")

        st.markdown(f"""
<div class="rec-card">
  <div class="rec-rank">#{row['rank']}</div>
  <div class="rec-title">{row['title']}</div>
  <div class="rec-meta-row">
    <span class="meta-badge">{genre_display}</span>
    <span class="meta-badge year">📅 {year_display}</span>
    <span class="meta-badge director">🎬 {director_display[:40]}</span>
  </div>
  <div class="confidence-label">Confidence: {conf:.1f}%</div>
  <div class="conf-bar-bg">
    <div class="conf-bar-fill" style="width:{conf_w}%;"></div>
  </div>
  <div class="plot-snippet">"{row['plot_snippet']}"</div>
  <div style="margin-top:0.7rem;font-size:0.75rem;color:#505060;">
    Score breakdown — Plot: <span style="color:#A1C9F4">{bd['plot']}%</span> ·
    Genre: <span style="color:#8DE5A1">{bd['genre']}%</span> ·
    Era: <span style="color:#FFB482">{bd['year']}%</span> ·
    Dir/Cast: <span style="color:#D0BBFF">{bd['dc']}%</span>
  </div>
</div>
""", unsafe_allow_html=True)

elif st.session_state.results_df is not None:
    st.markdown('<div class="no-results">😕 No recommendations found. Try different movie titles.</div>', unsafe_allow_html=True)
else:
    st.markdown("""
<div style="text-align:center;padding:3rem 1rem;color:#505060;">
  <div style="font-size:3rem;margin-bottom:1rem;">🎞</div>
  <div style="font-size:1.1rem;color:#909094;">Enter your favourite movies above and hit <strong style="color:#ffd400">Find My Movies</strong></div>
  <div style="font-size:0.85rem;margin-top:0.5rem;color:#404050;">
    Our engine uses TF-IDF + LSA embeddings with weighted scoring across plot, genre, era & director/cast signals.
  </div>
</div>
""", unsafe_allow_html=True)


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;margin-top:3rem;padding:1rem;color:#303038;font-size:0.78rem;border-top:1px solid #1a1a25;">
  CineMatch · 33,830 films · TF-IDF + LSA Semantic Embeddings · Standalone Build
</div>
""", unsafe_allow_html=True)
