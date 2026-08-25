# AI-Explorer-System — Study Guide

Source of truth: `app.py` (823 lines, the entire application — this is a
single-file Streamlit app, there is no other source directory), plus
`requirements.txt`. There's also a `.env` holding `GEMINI_API_KEY` (not
committed with a real value in what I reviewed — treat this as a secret,
never print it) and two bundled PDFs (`2025-Budget-Statement-and-Economic-
Policy_v4.pdf`, `handbook.pdf`) that are the fixed corpus for the LLM Q&A
tab, plus two sample CSVs (`Ghana_Election_Result.csv`,
`california_Housing.csv`) presumably for demoing the regression/clustering
tabs.

## What it does

A single Streamlit dashboard with four independent tabs, selected via a
sidebar radio: (1) upload-a-CSV linear regression with custom prediction,
(2) upload-a-CSV K-Means clustering with 2D/3D/PCA/t-SNE visualization,
(3) upload-a-CSV feed-forward neural-network classifier trained live in
the browser session, and (4) a retrieval-augmented Q&A tool over two
preloaded PDFs (Ghana's 2025 budget statement and the Academic City
student handbook) using Gemini 1.5 Flash. Each tab is a fully self-
contained, from-scratch mini-app: upload data, choose columns, handle
missing values, train, visualize, predict.

## Architecture / how it works (as implemented)

`app.py` is one linear script with an `if/elif` chain gated on
`st.sidebar.radio("Select Task", [...])` (`app.py:94-97`). Streamlit
re-runs the whole script top-to-bottom on every interaction, so each
branch re-derives its state from `st.session_state` where persistence
across reruns is needed (used for the Neural Network tab's trained model,
scaler, and label encoder — `app.py:610-617`).

**Regression tab** (`app.py:103-264`): CSV upload → target/feature column
pickers → three missing-value strategies (drop / mean-or-mode fill / none)
→ `pd.get_dummies` for categorical features → `train_test_split` →
`sklearn.linear_model.LinearRegression` → MAE/R² → predicted-vs-actual
scatter (matplotlib) → for single-feature cases, a fitted regression line
→ a custom-input form that rebuilds the one-hot columns and reindexes them
against the training matrix (`custom_df.reindex(columns=X.columns,
fill_value=0)`, `app.py:262`) before calling `model.predict`.

**Clustering tab** (`app.py:281-449`): CSV upload → multi-feature selection
(min 2) → optional missing-value drop → k slider (2-10) →
`sklearn.cluster.KMeans` → visualization branches on feature count: exactly
2 features gets a raw 2D scatter, exactly 3 offers a 2D-PCA-or-3D-Plotly
choice, more than 3 forces a PCA-or-t-SNE 2D projection. Centroids are
computed in the *one-hot-encoded* feature space and then separately
projected through the same PCA/t-SNE transform used for the points
(`centroid_components = pca.transform(centroids)`, `app.py:414`) so they
land in the same 2D coordinate system as the data. Ends with a CSV
download of the clustered dataframe.

**Neural Network tab** (`app.py:455-690`): CSV upload → target/feature
selection → missing-value drop → target binning (if the target has >50
unique values, it's treated as continuous and `pd.qcut` bins it into 10
classes, or the user is told to use the Regression tab instead) → label
encoding for non-numeric targets → numeric features standardized
(`StandardScaler`), categorical features one-hot encoded → hyperparameter
sliders (epochs, batch size, learning rate) → a 3-layer
`tf.keras.Sequential` (`Dense(64,relu) → Dense(32,relu) →
Dense(num_classes,softmax)`) trained with `sparse_categorical_crossentropy`
and a **custom `Callback`** (`StreamlitCallback`, `app.py:596-599`) that
updates a Streamlit progress bar and status text on `on_epoch_end` — this
is the one piece of code doing something Streamlit-specific and non-
trivial (bridging a blocking Keras `.fit()` call to live UI feedback).
Trained artifacts (model, scaler, encoders, dummy columns) are stashed in
`st.session_state` so the custom-prediction form below survives the
script's rerun.

**LLM Q&A tab** (`app.py:699-816`) — this is the RAG piece:
1. `genai.configure(api_key=...)` + `GenerativeModel("gemini-1.5-flash")`.
2. `extract_text_from_pdf()` (`@st.cache_data`) runs `PyPDF2.PdfReader` and
   joins `page.extract_text()` across all pages into one string — cached
   so repeat runs of the same PDF don't re-parse.
3. **"Retrieval"** is `content.split("\n\n")` to get paragraphs, then for a
   user query: tokenize the query into a lowercased word set via
   `re.findall(r'\w+', query.lower())`, do the same for every paragraph,
   score each paragraph by the size of the set intersection, sort
   descending, and concatenate the top-`num_passages` paragraphs
   (`app.py:789-796`). **This is word-overlap ranking, not embeddings** —
   there's no vector index, no `sentence-transformers`, no FAISS/Chroma,
   nothing semantic. It'll retrieve a paragraph that literally shares
   words with the query and nothing else.
4. The concatenated top passages plus the raw query are passed straight
   into `model.generate_content([retrieval_context, query])` — Gemini
   itself does all the actual language understanding; the "retrieval"
   step's only job is to keep the context under Gemini's input limits and
   nudge it toward the relevant part of a multi-page PDF, not to do
   any semantic matching itself.

## Why these tools/libraries

- **Streamlit over Flask/FastAPI** — right call for this project. It's a
  form-driven, single-user, "upload data → see a chart → tweak a slider"
  tool, which is exactly Streamlit's sweet spot (`st.file_uploader`,
  `st.slider`, `st.session_state` handling reruns for you). Flask would've
  meant hand-rolling all of that. A production multi-user app or one
  needing an API surface would need something else, but that's not this
  project's brief.
- **`sklearn.linear_model.LinearRegression` / `KMeans` / `StandardScaler`
  / `PCA` / `TSNE`** — all standard, appropriate choices for the intended
  "explore classic ML on your own CSV" use case. Nothing exotic needed
  here; a from-scratch or more complex model would add nothing for the
  stated goal of letting a user quickly try regression/clustering on
  arbitrary tabular data.
- **TensorFlow/Keras `Sequential`** for the neural-net tab — reasonable
  for a small feed-forward classifier trained live in a browser session;
  a from-scratch NumPy backprop implementation would be needless effort,
  and PyTorch would work equally well but adds nothing here — mostly a
  familiarity choice given the other TF code in the portfolio (the
  landslide project).
- **PyPDF2 for PDF text extraction** — simple, dependency-light, works for
  text-based PDFs. Weakness: PyPDF2's `extract_text()` is fairly naive
  about layout — tables, multi-column budget-statement layouts, and
  headers/footers can come out garbled or interleaved, which directly
  hurts the paragraph-splitting step downstream (`content.split("\n\n")`
  assumes clean paragraph breaks that PyPDF2 doesn't reliably preserve).
- **Word-overlap retrieval instead of embeddings** — this is the one
  choice I'd call a shortcut rather than a considered tradeoff. It's fast,
  has zero extra dependencies, and needs no vector store or embedding API
  calls, which matters for a lightweight Streamlit demo, but it's
  brittle: it can't match a query to a paragraph that expresses the same
  idea with different words (no lexical overlap = zero score), it has no
  notion of term importance (a paragraph that happens to repeat "the"
  several times gets no boost, but neither does one with a rare, highly
  relevant term), and it will silently return whatever paragraphs happen
  to share the most words even if none of them are actually relevant
  (there's no minimum-score floor — `ranked.sort()` just takes the top-N
  regardless of how low the actual overlap score is). A proper RAG setup
  would embed paragraphs once (e.g., with a sentence-transformer or the
  Gemini embedding API) and rank by cosine similarity.
- **Gemini 1.5 Flash over another LLM API** — likely chosen for cost/speed
  (Flash is Google's cheap, low-latency tier) and because Google offers a
  generous free tier, which matters for a student project with no
  production budget. No retrieval-augmented reasoning or tool-use features
  of Gemini are actually used here — it's a single `generate_content` call
  with context stuffed into the prompt, so nothing about the choice is
  Gemini-specific beyond availability/cost; any chat-completion API would
  have worked identically.
- **`python-dotenv`** for the API key — standard, correct practice
  (`.env` kept out of version control, loaded via `load_dotenv`) rather
  than hardcoding the key in `app.py`.

## Key functions to be able to explain

**1. The tab dispatcher** — the whole app's control flow.
```python
task = st.sidebar.radio("Select Task", ["Regression", "Clustering", "Neural Network", "LLM Q&A"])
if task == "Regression": ...
elif task == "Clustering": ...
```

**2. Custom-prediction alignment (Regression tab)** — rebuilding a
one-hot-encoded single-row input to match the training matrix's columns.
```python
custom_df = pd.DataFrame([custom_input])
custom_df = pd.get_dummies(custom_df)
custom_df = custom_df.reindex(columns=X.columns, fill_value=0)
custom_pred = model.predict(custom_df)[0]
```

**3. Centroid re-projection for clustering visualization** — computing
centroids in the original (one-hot) feature space, then projecting them
through the *same fitted* PCA/t-SNE transform as the data points so they
land in a consistent 2D coordinate system.
```python
components = pca.fit_transform(X)
centroid_components = pca.transform(centroids)
```

**4. `StreamlitCallback` (Neural Network tab)** — bridges a blocking
Keras training loop to live Streamlit UI updates.
```python
class StreamlitCallback(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        progress_bar.progress((epoch + 1) / epochs)
        status_text.text(f"Epoch {epoch + 1} / {epochs}")
```

**5. Target binning for the classifier** — detects a likely-continuous
target and forces the user to either bin it or use the regression tab
instead of silently training a nonsensical 1000-class classifier.
```python
if unique_target_vals > 50:
    if st.checkbox("Apply automatic binning (10 bins) to target"):
        df[target_column] = pd.qcut(df[target_column], q=10, labels=False)
```

**6. `extract_text_from_pdf(file_path)`** — cached PDF-to-text extraction.
```python
@st.cache_data(show_spinner=False)
def extract_text_from_pdf(file_path):
    reader = PyPDF2.PdfReader(file)
    return "\n".join([page.extract_text() or "" for page in reader.pages])
```

**7. The retrieval scorer** — the entire "RAG" ranking logic, in full.
```python
query_terms = set(re.findall(r'\w+', query.lower()))
ranked = []
for p in paragraphs:
    p_terms = set(re.findall(r'\w+', p.lower()))
    score = len(query_terms.intersection(p_terms))
    ranked.append((score, p))
ranked.sort(key=lambda x: x[0], reverse=True)
retrieval_context = "\n\n".join([p for score, p in ranked[:num_passages]])
```

**8. The Gemini call** — where retrieval context and query actually reach
the model.
```python
response = model.generate_content([retrieval_context, query])
```

## Known weaknesses / what I'd do differently

- **Retrieval is keyword/word-overlap intersection, not embeddings.** This
  is the single biggest simplification in the app and the one I'd fix
  first — swap in sentence embeddings (even a lightweight local model, or
  the Gemini embedding endpoint) with cosine-similarity ranking, and add a
  minimum-similarity floor so an unrelated query doesn't silently get fed
  whatever paragraphs happen to share the most common words.
- **No chunk-size control for retrieval** — paragraphs are whatever
  `"\n\n"` happens to split the PDF into, which for a poorly-extracted
  budget-statement PDF (tables, multi-column text) could mean very large
  or very small "paragraphs" with inconsistent information density.
- **PDF extraction quality is never verified** — `PyPDF2.extract_text()`
  can return garbled or empty text for scanned pages, complex layouts, or
  tables (a real risk with a government budget PDF full of tables), and
  the code has no fallback (like OCR) if extraction quality is poor.
- **Each tab re-runs its full pipeline on every Streamlit interaction**
  (e.g. moving the test-size slider re-fits the regression model from
  scratch) with no caching of the trained model — fine for the tiny
  demo datasets bundled here, but would get slow with a larger upload.
  `st.cache_data`/`st.cache_resource` is used for the PDF tab but not for
  the regression/clustering/NN training paths.
- **Neural network hyperparameters have no validation split tuning or
  early stopping** — a fixed number of epochs is trained regardless of
  whether validation loss has plateaued or is overfitting, and there's no
  option to stop early or inspect per-class metrics.
- **The `st.strings` monkeypatch at the top of the file**
  (`np.strings = str` if missing) is a compatibility band-aid for a numpy
  version mismatch somewhere in the dependency chain, not something I'd
  want to defend as good practice — better to pin the actual compatible
  numpy version in `requirements.txt` and remove the patch.
- **No error handling around the Gemini call failing due to quota/rate
  limits** beyond a generic `except Exception` that just prints the error
  string — fine for a demo, not production-grade.
- **Everything lives in one 823-line file.** For a demo app this is
  arguably fine (there's a real velocity benefit to not over-engineering a
  student project), but if this grew at all I'd split each tab into its
  own module and pull the shared "upload CSV, handle missing values"
  logic out into one function instead of it being copy-pasted three times
  nearly verbatim across the Regression/Clustering/NN tabs.

## Likely interview questions about this repo

**Q: You call this "RAG" — walk me through what's actually happening at
retrieval time.**
A: It's word-overlap, not embeddings. The query and every paragraph get
tokenized into lowercase word sets with a regex, and each paragraph is
scored by the size of the intersection with the query's word set. Top-N
paragraphs by that score get concatenated and stuffed into the Gemini
prompt alongside the raw query. There's no semantic matching — a
paraphrase of the right answer that doesn't share vocabulary with the
query would score zero and never get retrieved. It's the simplest thing
that could plausibly work for a small, two-document demo corpus, not a
production retrieval design.

**Q: What would you change first if this were becoming a real product?**
A: Retrieval. I'd replace the word-overlap scorer with embedding-based
similarity — chunk the PDFs more deliberately (fixed token windows with
overlap, not just naive `\n\n` splits), embed each chunk once and cache
it, embed the query at request time, and rank by cosine similarity with a
minimum-score cutoff so an off-topic question doesn't just retrieve
whatever happens to share the most common words.

**Q: How does the custom-prediction form in the regression tab handle a
categorical feature the user didn't originally select, or a category
value it hasn't seen before?**
A: The training features are one-hot encoded via `pd.get_dummies`, and the
custom-input dataframe is separately one-hot encoded then
`reindex(columns=X.columns, fill_value=0)` — any dummy column that exists
in training but wasn't produced by the custom input (e.g. because the user
typed a category value that didn't appear in the training data) gets
filled with 0, effectively meaning "none of the known categories." It
degrades gracefully rather than erroring, but it also silently treats an
unseen category as "no category," which could be a confusing/wrong
prediction I don't think the app calls out.

**Q: Why bin the target automatically instead of just letting the user
train a huge multi-class classifier on a continuous column?**
A: If a numeric column has more unique values than a reasonable class
count (I used 50 as the cutoff), it's almost certainly a regression target
by nature, and `sparse_categorical_crossentropy` with hundreds or
thousands of near-unique classes would be meaningless — the model would
never see more than one example per class. I added an explicit check that
warns the user and offers automatic `pd.qcut` decile binning, or points
them at the Regression tab instead, rather than silently training a
model that can't possibly generalize.

**Q: Gemini 1.5 Flash specifically — why that model?**
A: Mainly cost and latency for a demo app with no production budget —
Flash is Google's cheaper, faster tier, and Google's free API tier made it
accessible for a student project. Nothing in the app actually depends on
Flash specifically over Pro or another provider's chat model; it's a
single `generate_content([context, query])` call with no tool use or
multi-turn state, so the model choice is really just "cheapest capable
option available," not a technical requirement.

**Q: Is there anything unsafe about how you're handling the Gemini API
key?**
A: It's loaded from a `.env` file via `python-dotenv` and never
hardcoded in `app.py`, and the app fails fast with a clear error if the
key is missing rather than silently proceeding. The `.env` file itself
needs to stay out of version control (it's meant to be gitignored) — that's
the one thing I'd double check is actually enforced rather than assumed.

**Q: The clustering tab supports PCA, t-SNE, and raw 2D/3D depending on
feature count — walk me through why centroids still line up correctly
after a PCA/t-SNE projection.**
A: KMeans fits centroids in the original (one-hot-encoded) feature space,
not in the projected space. For PCA specifically, I reuse the *same fitted*
`pca` object — `pca.fit_transform(X)` for the data points and
`pca.transform(centroids)` for the centroids — so both go through the
identical linear projection and stay consistent. t-SNE doesn't have an
equivalent `.transform()` for new points (it's not a parametric mapping),
so for the t-SNE branch I don't project the centroids through t-SNE at
all — I instead compute each cluster's mean position directly in the
already-computed t-SNE 2D embedding
(`df.groupby("Cluster")[["tSNE1","tSNE2"]].mean()`), which is an
approximation, not a true projection of the original centroid.
