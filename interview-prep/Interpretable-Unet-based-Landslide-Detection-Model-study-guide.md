# Interpretable-Unet-based-Landslide-Detection-Model — Study Guide

Source of truth for this guide: the three Colab notebooks under
`Landslide Publication Code&Images - Nana Kwaku/Notebooks/` —
`BaselineUnet.ipynb`, `Unet&ASPP.ipynb`, `Unet&ResNet50.ipynb`. These are
the *only* code artifacts in the repo. The top-level `README.md` describes
an idealized `data/`, `models/`, `src/`, `scripts/`, `configs/` package
layout with a CLI (`train.py`, `predict.py`, etc.) — **none of that
exists**. The real repo is three standalone, largely copy-pasted Colab
notebooks that were run manually, in Google Drive, one variant at a time.
If an interviewer opens the repo, be ready to explain that gap honestly:
the README documents an intended/idealized structure, the actual
deliverable was research-notebook code.

## What it does

Segments landslide-affected pixels in 128×128 Sentinel-2 + ALOS PALSAR DEM
image patches from the Landslide4Sense benchmark, covering terrain in
Ghana's Eastern, Western, and Volta regions. Three U-Net variants were
trained with increasing complexity — a plain encoder-decoder baseline, the
same network with an ASPP bottleneck, and a ResNet50-encoder version with
ASPP + CBAM attention — with validation F1 rising from 0.67 to 0.69 to
0.71. Alongside the segmentation model, the project runs an interpretability
audit (Grad-CAM variants, LIME, and per-channel ablation sensitivity) on
the final model's predictions. That audit's role was to check *what the
model was actually keying on* — it confirmed the model was weighting
physically meaningful cues (soil/vegetation color in the Red channel and
terrain slope) rather than being blindly asserted as trustworthy; it
wasn't run because the model was suspected of exploiting a shortcut, and
it didn't uncover one.

## Architecture / how it works (as implemented)

### Data pipeline — `load_dataset()` (identical in all three notebooks)

Each Landslide4Sense `.h5` sample is a 14-channel stack (Sentinel-2 bands +
2 DEM-derived layers). `load_dataset()`:

1. Opens each `img_*.h5` with `h5py`, pulls the `'img'` dataset, replaces
   `NaN` with `1e-6`.
2. Computes per-image midpoints (`max()/2`) for the RGB block, the slope
   channel (index 12), and the elevation channel (index 13).
3. Computes NDVI from `data[:,:,7]` (NIR) and `data[:,:,3]` (Red):
   `ndvi = (nir - red) / (nir + red + 1e-6)`.
4. Builds a **6-channel** array per patch: R, G, B, NDVI, Slope, Elevation.
5. RGB/Slope/Elevation are **not** simply min-max normalized — they're
   transformed as `1.0 - channel / (per-image-max/2)`. This is an inverted,
   per-image-relative normalization, not a fixed global scale. It means the
   same physical reflectance value gets a different normalized value in a
   bright vs. dark patch, and the `1.0 -` inversion flips the sign of the
   feature (higher reflectance → lower value). This was a normalization
   choice made early and then carried through all three notebooks
   unquestioned — it works, but it's non-standard and worth being able to
   defend or admit as arbitrary.
6. Masks are loaded the same way from `mask_*.h5` (`'mask'` key).
7. Prints a data-quality summary (corrupted file counts, landslide-positive
   vs. negative counts) — the only real "EDA" in the whole project.

Training data is loaded with a **different slice size per notebook**:
first 2500 files for baseline, 3600 for ASPP, 2600 for ResNet50+CBAM. Then
each notebook does its own `sklearn.train_test_split(test_size=0.2)` to
carve out train/valid. **This means the three variants were not trained or
validated on the same data split** — the F1 progression (0.67 → 0.69 →
0.71) is not a clean controlled ablation; part of the delta could be
attributable to different training subsets, not just architecture. Also
important: the "ValidateData" folder from Landslide4Sense is loaded
*without masks* (`load_dataset(img_val_paths, mask_paths=None)`) purely
for visualization — the reported F1/precision/recall numbers all come from
the internal 80/20 split of *TrainData*, not from Landslide4Sense's
official validation or test split. If asked "what set was that F1
measured on," the honest answer is: a held-out slice of the training data,
not the benchmark's official val/test set.

### Augmentation & `tf.data` pipeline

`random_flip()` is a `@tf.function` that applies independent random
horizontal and vertical flips to image+mask pairs. That's the entire
augmentation strategy — no rotation, no crop, no photometric jitter (which
would be riskier here anyway, since some "channels" are physical
quantities like slope, not photometric RGB). `tf.data.Dataset` is batched
at 16 and prefetched with `AUTOTUNE`.

### Losses & metrics

`bce_dice_loss = BinaryCrossentropy() + (1 - dice_coefficient)`. Standard
combination for segmentation with class imbalance (landslide pixels are a
small minority per patch) — BCE alone tends to be dominated by the
easy negative class, Dice pushes directly on the overlap metric being
reported. `f1_m` / `precision_m` / `recall_m` are hand-rolled Keras-backend
metrics using `K.round(K.clip(...))`, which implicitly thresholds
predictions at 0.5 — the decision threshold is fixed, not tuned per model.

### Three architectures

**1. Baseline U-Net (`unet_baseline`)** — classic 4-level encoder/decoder,
`Conv2D→Dropout→Conv2D→MaxPool` per level (16→32→64→128 filters), 256-filter
bottleneck, `Conv2DTranspose` upsampling with skip concatenation
(`up()` helper). Standard Ronneberger et al. U-Net, no tricks.

**2. U-Net + ASPP (`unet_with_aspp`)** — same encoder/decoder, but the
bottleneck output passes through `aspp_module()`: a 1×1 conv branch, four
3×3 atrous (dilated) conv branches at rates 1/6/12/18, and a global-average-
pool branch upsampled back to spatial size — all concatenated and fused
with a final 1×1 conv. This is DeepLab-style ASPP (Chen et al.), meant to
capture landslide-relevant context at multiple spatial scales (a slope
failure can be a few pixels or span most of a 128×128 patch) without
losing resolution the way deeper pooling would.

**3. ResNet50 + CBAM + ASPP (`build_resunet_aspp_cbam`)** — the most
involved model:
- **`get_inflated_resnet50()`**: loads a standard ImageNet ResNet50 (3-channel
  input) purely to grab its pretrained `conv1_conv` weights, then builds a
  *second* ResNet50 with 6-channel input and no weights, and manually
  copies in `w6 = concatenate([w3, w3], axis=2) / 2.0` — duplicating the
  3-channel filters across the 6 input channels and halving their
  magnitude so the pre-activation scale stays roughly comparable to the
  pretrained case. This is the standard "weight inflation" trick for
  adapting an RGB-pretrained backbone to extra input channels (same idea
  used in I3D for video, and in other multispectral remote-sensing work)
  — it gives the extra channels *some* sane initialization instead of
  random weights, but there's no guarantee the inflated filters are
  meaningful for slope/elevation/NDVI specifically; it's a warm start, not
  a principled adaptation.
- **`cbam_block()`**: Convolutional Block Attention Module (Woo et al.
  2018) — channel attention first (avg-pool and max-pool descriptors, both
  passed through a shared bottleneck MLP `d1`→`d2`, summed, sigmoid, used
  to rescale channels), then spatial attention (channel-wise avg and max
  maps concatenated, 7×7 conv, sigmoid, used to rescale spatially). Applied
  once, at the bottleneck.
- **`aspp_module()`** here is a second, slightly different implementation
  from the ASPP-only notebook: filters=128, dilation rates only (6,12,18)
  plus a 1×1 branch and the GAP branch, and it adds `BatchNormalization` +
  `SpatialDropout2D` after fusion — more regularized than the earlier ASPP
  notebook's version. Worth knowing these two ASPP implementations aren't
  literally identical if asked to compare them.
- Skip connections are pulled from named ResNet50 layers:
  `conv1_relu`, `conv2_block3_out`, `conv3_block4_out`, `conv4_block6_out`,
  with the final backbone output as the bottleneck — the encoder is wrapped
  in a sub-`Model` (`enc_model`) that returns all four skips plus the
  bottleneck in one forward pass.
- Decoder (`up_block`) is `Conv2DTranspose → concat skip → Conv2D → BatchNorm
  → SpatialDropout2D`, applied 4 times, plus one final `Conv2DTranspose`
  to get back to full 128×128 resolution before the 1×1 sigmoid head.
- **Two-phase training**: Phase 1 freezes all ResNet layers and trains the
  new (ASPP/CBAM/decoder) weights at `lr=1e-4` for 20 epochs; Phase 2
  unfreezes everything and fine-tunes the whole network at `lr=1e-5` for 30
  epochs with `ReduceLROnPlateau`. This is the textbook transfer-learning
  recipe (train the head first so large random-init gradients don't
  destroy the pretrained backbone, then fine-tune end-to-end at a lower
  rate) and is the most "production-grade" piece of training code in the
  project.
- **Mixed precision** (`mixed_precision.set_global_policy('mixed_float16')`)
  is used only in this notebook — matches the README's claim of ~30% GPU
  memory savings. The output layer is explicitly cast back to `float32`
  (`dtype='float32'` on the final `Conv2D`) since sigmoid outputs and loss
  computation are numerically safer in full precision even under a
  mixed-precision policy.

### Interpretability stack

All three notebooks include some subset of: SmoothGrad saliency, Grad-CAM,
Integrated Gradients (baseline notebook only), LIME, and per-channel
ablation sensitivity. The `Unet&ResNet50.ipynb` notebook has the most
complete version and adds a **Guided Grad-CAM** step: elementwise product
of the raw Grad-CAM heatmap and a plain gradient-saliency map, thresholded
at the 75th percentile, with the predicted-mask contour drawn on top via
`cv2.findContours`/`drawContours`. See "Key functions" below for the actual
code.

One README/code mismatch worth knowing: the README describes a "6-panel
grid" that includes a channel-sensitivity **bar chart** as one of the
panels. In the actual notebook, channel sensitivity is only ever printed
to stdout as text (a loop of `print(f"ch {c}: {sensitivity:.4f}")`) — there
is no bar-chart plotting code anywhere in any notebook. If asked to show
the sensitivity results, be ready to say the numbers came from console
output, not a saved chart, and that building the actual bar chart would be
a five-minute follow-up, not something already done.

### On the interpretability audit's purpose (important framing)

The Grad-CAM/LIME/channel-sensitivity work was **not** a debugging step
that caught the model exploiting a shortcut. It was run to *validate* that
the model's attention aligned with physically sensible cues before trusting
it — and it did: channel-ablation sensitivity showed the Red band (soil/
vegetation color proxy) and Slope were the two strongest single-channel
contributors to the prediction (roughly 0.13 mean prediction-impact each
when zeroed out, vs. under 0.01 for Elevation), which lines up with actual
landslide geomorphology — bare, disturbed soil and steep slope are real
physical risk factors. Grad-CAM/LIME visualizations corroborated that the
highlighted regions were the actual scarps/soil-exposure areas in the
image, not e.g. image borders or unrelated background. So: interpretability
here is confirmatory evidence of sound reasoning, not a fraud-detection
step, and it didn't catch the model "cheating." Keep that framing exact if
this comes up in the interview.

## Why these tools/libraries

- **TensorFlow/Keras** — reasonable default for a from-scratch U-Net with a
  Keras-Applications pretrained backbone (`ResNet50`) plugged straight in;
  the functional API is what makes multi-output skip extraction
  (`enc_model` returning 5 tensors) clean to write. No strong reason it
  had to be TF over PyTorch — mostly familiarity/course context.
- **h5py** — Landslide4Sense ships patches as HDF5 (`.h5`) files with `img`
  and `mask` datasets; h5py is the standard, unavoidable choice here, not
  really a "decision."
- **ASPP (DeepLab-style)** — chosen for genuine architectural reasons:
  landslide extent varies a lot in scale, and dilated convolutions grow
  receptive field without the resolution loss of more pooling. Solid
  choice, well-motivated by the problem, not a shortcut.
- **CBAM** — cheap, drop-in attention (no extra learned queries/keys the
  way full self-attention would need); reasonable for a 128×128 patch
  where a full transformer-style attention block would be overkill and
  expensive. Reasonable choice, though there's no ablation showing CBAM
  alone (only ASPP+CBAM together) — you can't currently point to a number
  and say "CBAM specifically bought us X"; the README's per-variant table
  attributes gains cumulatively, not per-component.
- **ResNet50 pretrained on ImageNet, 6-channel weight-inflated** — using a
  pretrained backbone on a small(ish) dataset (a few thousand 128×128
  patches) is the standard way to fight overfitting and speed convergence;
  the weight-inflation trick is a legitimate, known technique, not
  hand-waved. Honest caveat: ImageNet features are tuned for natural
  RGB photos, not calibrated multispectral/terrain data, so the pretrained
  prior is a rough approximation at best for the NDVI/slope/elevation
  channels specifically — those channels' inflated weights are just
  duplicated RGB filters, with no NDVI/slope-specific pretraining behind
  them.
- **LIME** — chosen to get a model-agnostic, superpixel-level explanation
  as a second, independent check against Grad-CAM (which is gradient/
  architecture-dependent). Reasonable for cross-validating Grad-CAM, but
  LIME is designed for classification (explaining *one* predicted class
  per image), not per-pixel segmentation output. The code adapts it by
  flattening the (128,128,1) mask into a giant "multi-label" vector
  (`preds.reshape((N, -1))`) and just reading off `top_labels[0]` — that's
  a pragmatic hack to get *something* out of LIME's classification API,
  not a principled segmentation-explanation method. Good to have as a
  second opinion; not something to oversell as rigorous.
- **Mixed precision / two-phase fine-tuning** — solid, standard practice
  once you're using a pretrained backbone; correctly reserved for only the
  heaviest (ResNet50) model where it actually matters.

## Key functions to be able to explain

**1. `load_dataset(image_paths, mask_paths=None)`** — reads Landslide4Sense
`.h5` patches, engineers the 6-channel input (RGB + NDVI + Slope +
Elevation) with the inverted per-image normalization, and reports data
quality stats.
```python
img_array[:, :, 0] = 1.0 - (data[:, :, 3] / (mid_rgb + 1e-6))     # R
img_array[:, :, 3] = ndvi
img_array[:, :, 4] = 1.0 - (data[:, :, 12] / (mid_slope + 1e-6))  # Slope
```

**2. `unet_baseline(img_height, img_width, img_channels)`** — the reference
encoder-decoder; know the filter progression (16→32→64→128→256) and that
`up()` is a small local closure doing transpose-conv + skip-concat + conv.

**3. `aspp_module(inputs, filter_size=256)`** (ASPP notebook version) —
multi-branch dilated convolutions fused by concatenation + 1×1 conv.
```python
conv3_6  = Conv2D(filter_size, 3, dilation_rate=6,  ...)(inputs)
conv3_12 = Conv2D(filter_size, 3, dilation_rate=12, ...)(inputs)
pool = GlobalAveragePooling2D()(inputs)
pool = UpSampling2D(size=(H, W), interpolation='bilinear')(...)
aspp = concatenate([conv1, conv3_1, conv3_6, conv3_12, conv3_18, pool], axis=-1)
```

**4. `cbam_block(x, ratio=8)`** — channel attention then spatial attention.
```python
avg = GlobalAveragePooling2D()(x); max_ = GlobalMaxPooling2D()(x)
a1, a2 = d2(d1(avg)), d2(d1(max_))         # shared MLP
attn = Activation('sigmoid')(Add()([a1, a2]))
x = multiply([x, attn])                     # channel gate
sp = Conv2D(1, 7, activation='sigmoid', padding='same')(concat([avg_sp, max_sp]))
return multiply([x, sp])                    # spatial gate
```

**5. `get_inflated_resnet50(input_shape)`** — pretrained-weight duplication
trick to adapt a 3-channel ImageNet backbone to 6 input channels.
```python
w6 = np.concatenate([w3, w3], axis=2) / 2.0
new_first.set_weights([w6, b3])
```

**6. `build_resunet_aspp_cbam(h, w, c)`** — wires the inflated ResNet50
encoder (with 4 named skip layers) through ASPP → CBAM at the bottleneck,
then a 4-stage transpose-conv decoder with skip concatenation.

**7. `compute_gradcam(model, img, layer_name=None)`** — standard Grad-CAM:
gradient of the summed output mask w.r.t. the last conv layer's feature
maps, global-average-pooled into channel weights, weighted sum, ReLU,
normalize, resize to input resolution.
```python
grads   = tape.gradient(loss, fmap)[0]
weights = tf.reduce_mean(grads, axis=(0,1))
cam     = tf.reduce_sum(fmap[0] * weights, axis=-1)
cam     = tf.nn.relu(cam)
```

**8. `channel_sensitivity(model, x, channel_idx, baseline='zero')`** —
ablation-based interpretability: zero out (or mean-fill) one input channel,
re-predict, and measure the mean absolute change in the predicted mask.
This is the function behind the Red/Slope-dominant sensitivity numbers
cited in the README.

## Known weaknesses / what I'd do differently

- **No real project structure.** Everything lives in three Colab
  notebooks with copy-pasted `load_dataset`, loss functions, and
  interpretability code repeated near-verbatim across files (and even
  duplicated within the same notebook — `channel_sensitivity` is defined
  twice in `Unet&ResNet50.ipynb`). I'd factor this into a small package
  (`data.py`, `models.py`, `losses.py`, `interpretability.py`) with one
  notebook per experiment that imports from it, which is what the README
  pretends already exists.
- **Inconsistent training data across the three variants.** Different
  slice sizes (2500 / 3600 / 2600 files) and independent random 80/20
  splits mean the F1 progression isn't a controlled ablation — some of the
  reported improvement could be data-split variance rather than
  architecture. A fair comparison needs a fixed train/val split shared
  across all three notebooks (e.g., serialize the split indices once).
- **"Validation F1" is measured on a held-out slice of the training data,
  not Landslide4Sense's official validation/test split.** The official
  ValidateData is loaded without masks and used only for qualitative
  visualization. This is fine for an internal training-time metric, but
  it should not be described as "benchmark validation performance"
  without that caveat, and there's no reported test-set number at all.
- **Fixed 0.5 decision threshold**, hardcoded into the custom Keras
  metrics via `K.round`. No threshold sweep/PR-curve analysis was done to
  check whether 0.5 is actually optimal for this class-imbalanced problem.
- **Non-standard, inverted per-image normalization** (`1.0 - x/(max/2)`)
  chosen early and never revisited or ablated against a simpler min-max or
  z-score normalization.
- **LIME's adaptation to segmentation is a hack**, not a principled
  method — flattening a 128×128 mask into per-pixel "labels" for LIME's
  classification API works but isn't how LIME was designed to be used;
  I'd either aggregate to a scalar score (e.g., total predicted landslide
  area, matching what Grad-CAM already does with `reduce_sum`) before
  calling LIME, or use a segmentation-specific explainability library.
- **No ablation isolating CBAM's individual contribution** — ASPP and
  CBAM were added together in the third variant, so the reported +0.02 F1
  over the ASPP-only model can't be cleanly attributed to CBAM alone.
- **Weight-inflated backbone channels have no calibration check** — never
  verified whether the duplicated ImageNet filters are actually doing
  anything useful on the NDVI/slope/elevation channels versus just riding
  along on the RGB channels' pretrained strength.
- **Small absolute F1 (0.71)** and no comparison against a non-deep
  baseline (e.g., a random forest on hand-engineered slope/NDVI features)
  to establish how much the deep architecture is actually buying over a
  simpler model — the README's "future work" list (Focal Tversky loss,
  boundary-aware losses, uncertainty estimation) is honest that these
  weren't tried.

## Likely interview questions about this repo

**Q: Walk me through why F1 went from 0.67 to 0.71 across your three
models — what's actually driving that?**
A: ASPP gave the biggest single jump (0.67→0.69), mostly on recall — multi-
scale dilated convolutions at the bottleneck let the model catch landslide
regions at different extents without losing resolution. The final model
added a pretrained ResNet50 encoder plus CBAM attention, which brought
another +0.02, mostly by giving the network better low-level features from
ImageNet pretraining and slightly re-weighting channels/spatial regions.
I'd flag honestly that these three runs used slightly different training
data slices and independent random splits, so part of that delta is not a
clean architecture-only ablation.

**Q: How do you know the model is looking at the right thing, and not,
say, a colored border or an image-capture artifact?**
A: That's exactly what the interpretability pass was for — not because I
suspected a shortcut, but as a validation step before trusting the model.
Grad-CAM and LIME both localize to plausible slope/soil-exposure regions
rather than image edges, and the channel-ablation sensitivity numbers show
Red (soil/vegetation color) and Slope are by far the two most influential
channels, with Elevation contributing almost nothing. Both signals line up
with real landslide geomorphology, so the audit confirmed sound reasoning
rather than surfacing a problem.

**Q: Why zero out a channel to measure sensitivity instead of something
like SHAP or permutation importance?**
A: Zero-baseline ablation is the simplest faithful proxy for "how much
does this channel matter to this specific prediction" and it's cheap — one
extra forward pass per channel, no sampling or approximation needed.
Permutation importance and SHAP are both more statistically grounded (SHAP
in particular has game-theoretic guarantees ablation doesn't), but they're
heavier to compute per-pixel for a segmentation output, and given the
short project timeline this was the pragmatic choice. I'd consider SHAP or
mean-baseline ablation (used as a secondary option in the code, via
`baseline='mean'`) as a next step to cross-check the zero-baseline results.

**Q: Why inflate a 3-channel pretrained ResNet50 to 6 channels instead of
training the encoder from scratch, or dropping the extra channels?**
A: The dataset is small — a few thousand 128×128 patches — so a from-
scratch ResNet50 would be prone to overfitting and slower to converge.
Weight inflation gives the extra channels a non-random starting point by
duplicating the pretrained RGB filters and halving their magnitude to keep
activation scale consistent, which is a known trick from video models
(I3D) adapted here. It's a warm start, not a claim that those duplicated
filters are meaningful for slope or NDVI specifically — the two-phase
fine-tuning (frozen encoder, then full fine-tune at a lower LR) is what
actually lets the network adapt those channels' filters to the real
signal.

**Q: What's the biggest limitation of this project as it stands?**
A: Honestly, two things: it's still Colab-notebook code, not a
reproducible package, and the three architecture variants weren't trained
on identical data splits, so the F1 progression isn't a rigorously
controlled ablation. I'd want to fix the data-split issue first — it's a
one-line change (persist the split once, reuse it across all three
notebooks) — before trusting the 0.67→0.71 number as a clean measure of
architectural improvement.

**Q: The README describes a full `src/`, `configs/`, CLI-driven project
structure — is that what's actually here?**
A: No — that's an idealized/aspirational structure I wrote into the README
but didn't build out. The actual repo is the three notebooks. I'd rather
say that directly than have you discover the mismatch by browsing the
repo.

**Q: Your loss combines BCE and Dice — why not just one or the other?**
A: BCE alone is dominated by the easy majority class (non-landslide
pixels), since landslide extent is a small fraction of most patches — the
model can get a deceptively low BCE by just predicting mostly-background.
Dice pushes directly on the overlap metric we actually care about and is
more robust to that imbalance, but it's less stable early in training
(near-empty or near-full predictions produce noisy/discontinuous
gradients). Summing both — `BCE + (1 - Dice)` — is a standard fix that
takes BCE's smoother gradient signal early on and Dice's overlap-focused
signal later. It's not tuned (equal weighting of the two terms, no
sweep), which the README's future-work note about Focal Tversky Loss is
implicitly acknowledging.

**Q: Is LIME actually giving you a valid explanation for a segmentation
model?**
A: Not in a fully rigorous sense — LIME's `lime_image` API is built for
single-label image classification, and getting it to say anything about a
per-pixel mask means flattening the (128,128,1) output into a huge
"multi-label" vector and reading off the first label. It's useful as a
second, model-agnostic, superpixel-level sanity check alongside Grad-CAM
— and in this project the two methods did agree on the regions that
matter — but I wouldn't claim it's a principled segmentation-explanation
method as implemented. If I redid this, I'd either reduce the mask to a
scalar (e.g., total predicted landslide area, the way Grad-CAM's loss term
already does with `reduce_sum`) before handing it to LIME, or look for an
explainer built for segmentation specifically.
