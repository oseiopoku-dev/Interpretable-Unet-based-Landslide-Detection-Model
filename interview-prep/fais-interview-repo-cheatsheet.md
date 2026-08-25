# FAIS Interview — Repo Cheat Sheet

One page, skim right before walking in. Full detail in the per-repo study
guides in this same folder.

---

## 1. Interpretable-Unet-based-Landslide-Detection-Model

**What it is:** Progressive U-Net segmentation (baseline → +ASPP →
+ResNet50 encoder+CBAM) on 6-channel Sentinel-2 + ALOS PALSAR DEM patches
(RGB, NDVI, Slope, Elevation) for landslide detection in Ghana. Val F1:
0.67 → 0.69 → 0.71. Includes a Grad-CAM/LIME/channel-ablation
interpretability audit that **validated** the model was keying on
physically meaningful cues (Red/soil-color and Slope were the two
strongest channels) — it confirmed sound reasoning, it did not catch the
model cheating.

**Tech stack:** TensorFlow/Keras, h5py, ResNet50 (ImageNet-pretrained,
weight-inflated to 6 channels), custom ASPP + CBAM blocks, mixed-precision
two-phase training, LIME, OpenCV (Grad-CAM heatmap resize/overlay).

**Biggest gotcha:** *"What data was that F1 actually measured on?"* — it's
a held-out 20% slice of the **training** data (`sklearn.train_test_split`
inside each notebook), not Landslide4Sense's official validation/test
split (which is loaded without masks, for visualization only). Also: the
three model variants used different training-data slice sizes
(2500/3600/2600 files) and independent random splits, so the F1
progression isn't a strictly controlled ablation — be ready to say that
plainly rather than oversell it as a clean architecture-only comparison.
Also know the README describes a `src/`/`configs/`/CLI structure that
doesn't exist — the real repo is three Colab notebooks.

---

## 2. AI-Explorer-System

**What it is:** Single-file (`app.py`, ~820 lines) Streamlit dashboard
with four tabs: CSV linear regression, CSV K-Means clustering (2D/3D/PCA/
t-SNE), a live-trained feed-forward NN classifier, and a "RAG" Q&A tool
over two preloaded PDFs (Ghana's 2025 budget + a student handbook) using
Gemini 1.5 Flash.

**Tech stack:** Streamlit, pandas/scikit-learn (LinearRegression, KMeans,
PCA, TSNE, StandardScaler), TensorFlow/Keras `Sequential` NN, PyPDF2,
`google-generativeai` (Gemini 1.5 Flash), python-dotenv.

**Biggest gotcha:** *"Is this real RAG?"* — no. "Retrieval" is pure
word-overlap: tokenize query and every PDF paragraph into lowercase word
sets, score by set-intersection size, take the top-N paragraphs, stuff
them in the prompt. No embeddings, no vector store, no semantic matching
at all — Gemini does all the actual language understanding. Say this
directly if asked; don't call it semantic search.

---

## 3. Interactive-Map-with-OpenCV

**What it is:** Gesture-controlled physical map: manual 4-point click
calibration + perspective warp (`get_map.py`) → manual polygon tracing to
label countries (`get_countries.py`) → live app (`front_end_logic.py`)
that tracks a fingertip via MediaPipe/`cvzone`, maps it into the
calibrated map's coordinate space, tests it against saved country
polygons (`cv2.pointPolygonTest`), and — with two fingers on two
countries — overlays an estimated flight distance/time computed from free
Nominatim geocoding + `geopy` geodesic distance.

**Tech stack:** OpenCV (perspective transform, point-in-polygon, drawing),
`cvzone.HandTrackingModule` (MediaPipe wrapper), pickle (calibration/
polygon persistence), `requests` + Nominatim/OpenStreetMap (geocoding,
rate-limited to 1 req/sec, cached), `geopy.distance` (ellipsoidal
distance).

**Biggest gotcha:** README claims Docker, YOLO, and a `src/
map_detector.py` entry point — none of that is real. No
`requirements.txt` either. The actual entry point is
`GetCountryPolygons/front_end_logic.py`. There's also a hardcoded,
machine-specific absolute path in `get_countries.py`
(`/Users/nosei-opoku/Desktop/...`) that would need fixing before the
script runs on any other machine — a genuine portability bug, not a
design choice. If pressed on architecture depth: everything is manual
calibration/tracing, no automatic corner detection or map recognition.
