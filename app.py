# app.py
import streamlit as st
import pandas as pd
import numpy as np
import re
from io import StringIO
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
import plotly.express as px
import nltk
from nltk.corpus import stopwords

# Optional NRC (install nrclex)
try:
    from nrclex import NRCLex
    NRCLEX_AVAILABLE = True
except Exception:
    NRCLEX_AVAILABLE = False

nltk_stopwords = set(stopwords.words("english"))

st.set_page_config(layout="wide", page_title="Analyse de sentiment - Banques (Streamlit)")

st.title("Analyse de sentiment — Banques (Streamlit)")

# ---- Sidebar (inputs) ----
st.sidebar.header("Paramètres")
sheet_id = st.sidebar.text_input("Google Sheet ID", value="1nNxyH96D9xBCmvn3Npi5hgCpuBGsMX3NyuhJU9xHYTA")
use_csv_local = st.sidebar.checkbox("Utiliser fichier CSV local (si coché colle le chemin)", value=False)
local_csv_path = st.sidebar.text_input("Chemin CSV local (si coché)")
sample_n = st.sidebar.number_input("Échantillon (0 = tout)", min_value=0, max_value=50000, value=0, step=100)
minfreq = st.sidebar.slider("Min frequency pour wordcloud", 1, 500, 50)
top_n = st.sidebar.slider("Top N banques", 5, 100, 20)
show_wordcloud = st.sidebar.checkbox("Afficher wordcloud", value=True)
refresh = st.sidebar.button("Reload data")

# Helper: find best column name for text/bank/location
def pick_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    # try case-insensitive
    cols_low = {col.lower(): col for col in df.columns}
    for c in candidates:
        if c.lower() in cols_low:
            return cols_low[c.lower()]
    return None

# Load data
@st.cache_data(ttl=300)
def load_sheet(csv_url):
    # Charger les données
    try:
        df = pd.read_csv(csv_url)
    except Exception as e:
        st.error(f"Impossible de lire la Google Sheet ({e})")
        return pd.DataFrame()
    return df
csv_url = "https://docs.google.com/spreadsheets/d/1nNxyH96D9xBCmvn3Npi5hgCpuBGsMX3NyuhJU9xHYTA/export?format=csv"
df_raw = load_sheet(csv_url)
if df_raw.empty:
    st.warning("Aucune donnée chargée — vérifie l'ID de la Google Sheet ou le chemin CSV local.")
    st.stop()

# Try to detect columns
text_col = pick_col(df_raw, ["text", "review", "comment", "comments", "content"])
bank_col = pick_col(df_raw, ["bank", "company", "brand"])
loc_col  = pick_col(df_raw, ["location", "city", "place"])
star_col = pick_col(df_raw, ["star", "stars", "rating"])

if text_col is None or bank_col is None:
    st.error("Impossible de trouver les colonnes 'text' et/ou 'bank' dans la feuille. Colonnes trouvées : " + ", ".join(df_raw.columns))
    st.write("Colonnes candidates pour texte :", df_raw.columns.tolist())
    st.stop()

st.write(f"Colonnes détectées — texte: **{text_col}**, banque: **{bank_col}**, location: **{loc_col}**, stars: **{star_col}**")

# Preprocess and cleanup
df = df_raw.copy()

# If any cell is list-like (from sheets), coerce to string
def safe_to_str(x):
    if pd.isna(x):
        return ""
    if isinstance(x, list):
        return x[0] if len(x)>0 else ""
    return str(x)

df[text_col] = df[text_col].apply(safe_to_str)
df[bank_col]  = df[bank_col].apply(lambda x: safe_to_str(x).strip().lower())
if loc_col:
    df[loc_col] = df[loc_col].apply(lambda x: safe_to_str(x).strip())
if star_col:
    df[star_col] = pd.to_numeric(df[star_col], errors="coerce")

# Remove empty texts
df = df[df[text_col].str.strip() != ""].reset_index(drop=True)
if sample_n > 0 and sample_n < len(df):
    df = df.sample(sample_n, random_state=42).reset_index(drop=True)

# Filter banks with >10 occurrences (same logic que R)
counts = df[bank_col].value_counts()
keep = counts[counts > 10].index.tolist()
df = df[df[bank_col].isin(keep)].reset_index(drop=True)
if df.shape[0] == 0:
    st.warning("Après filtrage (banques avec >10 avis) il n'y a plus de lignes.")
    st.stop()

st.sidebar.markdown(f"**Lignes après filtrage :** {len(df)}")
st.sidebar.markdown(f"Banques retenues : {len(keep)}")

# Text cleaning function
def clean_text(s):
    s = re.sub(r"[^\x00-\x7F]+", " ", s)           # remove non-ascii
    s = s.lower()
    s = re.sub(r"http\S+|www\S+", " ", s)          # remove urls
    s = re.sub(r"[^a-z0-9\s]", " ", s)             # remove punctuation
    s = re.sub(r"\d+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    tokens = [t for t in s.split() if t not in nltk_stopwords and len(t) > 1]
    return " ".join(tokens)

st.info("Nettoyage du texte en cours (cela peut prendre quelques secondes)...")
df["_clean_text"] = df[text_col].astype(str).map(clean_text)

# Word frequencies (global)
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["_clean_text"])
freq = np.asarray(X.sum(axis=0)).ravel()
words = vectorizer.get_feature_names_out()
wf = pd.DataFrame({"word": words, "freq": freq}).sort_values("freq", ascending=False)

# Sentiment with VADER
analyzer = SentimentIntensityAnalyzer()
def vader_score(text):
    if not text or str(text).strip() == "":
        return 0.0
    return analyzer.polarity_scores(text)["compound"]

st.info("Calcul des sentiments (VADER)...")
df["vader_compound"] = df["_clean_text"].map(vader_score)
# class using same thresholds you used
df["sentiment_class"] = np.where(df["vader_compound"] > 0.3, 1,
                          np.where(df["vader_compound"] < -0.3, -1, 0))

# NRC-like scores (optional)
if NRCLEX_AVAILABLE:
    st.sidebar.success("nrclex disponible : calcul des scores NRC activé")
    emotions = []
    for t in df["_clean_text"]:
        if not t:
            emotions.append({})
            continue
        e = NRCLex(t)
        emotions.append(e.raw_emotion_scores)
    # build DataFrame of summed emotions
    # list of all possible emotion keys:
    all_keys = set()
    for dct in emotions:
        all_keys.update(dct.keys())
    emotion_sums = {k: sum(d.get(k,0) for d in emotions) for k in all_keys}
    nrc_df = pd.DataFrame(list(emotion_sums.items()), columns=["sentiment", "Score"]).sort_values("Score", ascending=False)
else:
    nrc_df = pd.DataFrame({"sentiment": [], "Score": []})

# Reactive UI: bank selector
banks = ["All"] + sorted(df[bank_col].unique().tolist())
sel_bank = st.selectbox("Choisir une banque :", banks)

# Build filtered views
if sel_bank == "All":
    df_view = df.copy()
else:
    df_view = df[df[bank_col] == sel_bank].copy()

# ---- Layout: Overview / Wordcloud / Top Banks / Details / Table ----
col1, col2 = st.columns([1,1])

with col1:
    st.subheader("NRC / Emotions")
    if not nrc_df.empty:
        fig = px.bar(nrc_df, x="sentiment", y="Score", title="Sentiment total (NRC-like)")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("NRC non calculé (installe 'nrclex' pour cela).")

with col2:
    st.subheader("Répartition sentiment (VADER)")
    counts = df["sentiment_class"].value_counts().reindex([-1,0,1]).fillna(0).astype(int)
    labels = ["negatif","neutre","positif"]
    vals = [counts.get(-1,0), counts.get(0,0), counts.get(1,0)]
    fig2 = px.pie(values=vals, names=labels, title="Répartition des sentiments (global)")
    st.plotly_chart(fig2, use_container_width=True)

st.markdown("---")
# Wordcloud area
if show_wordcloud:
    st.subheader("Wordcloud")
    if sel_bank == "All":
        wf_show = wf
    else:
        # recompute for selected bank
        vec = CountVectorizer()
        Xb = vec.fit_transform(df_view["_clean_text"])
        freqb = np.asarray(Xb.sum(axis=0)).ravel()
        wf_show = pd.DataFrame({"word": vec.get_feature_names_out(), "freq": freqb}).sort_values("freq", ascending=False)
    wf_show = wf_show[wf_show["freq"] >= minfreq]
    if wf_show.shape[0] == 0:
        st.write("Aucun mot atteint la fréquence minimale.")
    else:
        wc = WordCloud(width=800, height=400, background_color="white").generate_from_frequencies(dict(zip(wf_show.word, wf_show.freq)))
        fig, ax = plt.subplots(figsize=(10,4))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        st.pyplot(fig)

st.markdown("---")
# Top banks by positive sentiment
st.subheader(f"Top {top_n} banques par sentiment positif (somme des scores VADER)")
top_banks = df[df["sentiment_class"]==1].groupby(bank_col).agg(total=("vader_compound","sum")).reset_index().sort_values("total", ascending=False).head(top_n)
if top_banks.empty:
    st.write("Pas de banques avec sentiment positif.")
else:
    fig = px.bar(top_banks, x=bank_col, y="total", title=f"Top {top_n} banques - sentiment positif", text="total")
    fig.update_layout(xaxis={"categoryorder":"total descending"})
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
# Bank details: positive/negative by location
st.subheader("Détails par banque (localités)")
if sel_bank == "All":
    st.info("Sélectionne une banque pour voir les localités.")
else:
    # positive locations
    pos_loc = df_view[df_view["sentiment_class"]==1].groupby(loc_col if loc_col else bank_col).agg(total=("vader_compound","sum")).reset_index().sort_values("total", ascending=False).head(5)
    neg_loc = df_view[df_view["sentiment_class"]==-1].groupby(loc_col if loc_col else bank_col).agg(total=("vader_compound","count")).reset_index().sort_values("total", ascending=False).head(5)
    if not pos_loc.empty:
        figp = px.bar(pos_loc, x=(loc_col if loc_col else bank_col), y="total", title="Top localités (positif)")
        st.plotly_chart(figp, use_container_width=True)
    else:
        st.write("Pas de localités avec sentiment positif.")
    if not neg_loc.empty:
        fign = px.bar(neg_loc, x=(loc_col if loc_col else bank_col), y="total", title="Top localités (négatif)")
        st.plotly_chart(fign, use_container_width=True)
    else:
        st.write("Pas de localités avec sentiment négatif.")

st.markdown("---")
st.subheader("Table (aperçu)")
st.dataframe(df_view[[bank_col, text_col, "_clean_text", "vader_compound", "sentiment_class"]].rename(columns={
    bank_col:"bank", text_col:"text", "_clean_text":"clean_text"
}).reset_index(drop=True), height=400)

st.caption("Astuce : si tu veux le même comportement que ton script R, installe 'nrclex' pour obtenir les scores NRC.")
