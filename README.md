# Interpretable-Unet-based-Landslide-Detection-Model

An interpretable deep learning system for detecting landslide-prone areas in Ghana using satellite imagery. This project combines state-of-the-art computer vision techniques with explainable AI methods to provide transparent and actionable insights for disaster management teams.

## 🎯 Project Overview

Landslides pose serious threats to communities in Ghana's Eastern, Western, and Volta regions. This project addresses the critical need for **transparent and explainable AI** in disaster risk management by developing a U-Net-based model that not only detects landslide-prone areas but also explains *why* it makes those predictions.

### Key Features

- 🎯 **High Accuracy**: Achieved 71% F1-score on the Landslide4Sense dataset
- 🔍 **Full Interpretability**: Multiple explainability techniques (Grad-CAM, LIME, channel sensitivity)
- 🏗️ **Progressive Architecture**: Three model variants with incremental improvements
- 📊 **Multi-Scale Feature Extraction**: ASPP module for capturing terrain patterns at different scales
- 🧠 **Attention Mechanisms**: CBAM integration for focused feature learning
- 🛰️ **Multi-Source Data**: Leverages Sentinel-2 imagery and ALOS PALSAR DEM data

## 📋 Table of Contents

- [Background](#background)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Interpretability](#interpretability)
- [Project Structure](#project-structure)
- [Future Work](#future-work)
- [Contributing](#contributing)
- [Citation](#citation)
- [License](#license)
- [Acknowledgments](#acknowledgments)

---

## 🌍 Background

### The Problem

Traditional AI systems for landslide detection operate as "black boxes," making it difficult for disaster management teams to trust and act on their predictions. When AI predicts high landslide risk in an area, stakeholders need to understand:

- **What terrain features** contributed to the prediction?
- **Which areas** are most at risk and why?
- **How confident** is the model in its assessment?

### Our Solution

This project develops an interpretable U-Net-based system that:

1. **Detects** landslide-prone areas from satellite imagery
2. **Explains** predictions using multiple interpretability techniques
3. **Identifies** key terrain features (slope, soil color, vegetation) driving landslide risk
4. **Provides** transparent insights for disaster prevention planning

---

## 📊 Dataset

### Landslide4Sense Dataset

- **Training Set**: 3,799 image patches (128×128 pixels)
- **Validation Set**: 245 image patches
- **Test Set**: 800 image patches

### Input Channels (6 channels)

1. **Red, Green, Blue (RGB)** - Normalized optical bands from Sentinel-2
2. **NDVI** - Normalized Difference Vegetation Index
   ```
   NDVI = (NIR - RED) / (NIR + RED + 1e-6)
   ```
3. **Slope** - Terrain gradient from ALOS PALSAR DEM
4. **Elevation** - Height information from ALOS PALSAR DEM

### Data Sources

- **Sentinel-2**: Multispectral satellite imagery (Bands B1-B12)
- **ALOS PALSAR**: Digital Elevation Model (DEM) for topographic data

---

## 🏗️ Model Architecture

### Three Progressive Variants

#### 1. Baseline U-Net
- Standard encoder-decoder architecture
- 4 encoder blocks with max-pooling
- 4 decoder blocks with skip connections
- **Validation F1**: 0.67

#### 2. U-Net + ASPP
- Added Atrous Spatial Pyramid Pooling at bottleneck
- Multi-scale feature extraction with dilation rates (1, 6, 12, 18)
- Global average pooling branch
- **Validation F1**: 0.69

#### 3. Enhanced U-Net (ResNet50 + CBAM + ASPP)
- ResNet50 encoder (pretrained on ImageNet, inflated to 6 channels)
- Convolutional Block Attention Module (CBAM)
- ASPP module for multi-scale context
- **Validation F1**: 0.71

### Architecture Diagram

```
Input (128×128×6)
      ↓
[ResNet50 Encoder]
      ↓
[CBAM Attention]
      ↓
[ASPP Module]
      ↓
[U-Net Decoder + Skip Connections]
      ↓
Output (128×128×1)
```

### Loss Function

Combined Binary Cross-Entropy and Dice Loss:
```python
Loss = BCE + (1 - Dice)
```

---

## 🚀 Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended)
- 16GB+ RAM

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/oseiopoku-dev/Interpretable-Unet-based-Landslide-Detection-Model.git
   cd Interpretable-Unet-based-Landslide-Detection-Model
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

### Required Libraries

```txt
tensorflow>=2.8.0
numpy>=1.21.0
opencv-python>=4.5.0
matplotlib>=3.5.0
scikit-learn>=1.0.0
scikit-image>=0.19.0
lime>=0.2.0
h5py>=3.6.0
```

---

## 💻 Usage

### Training the Model

```python
from models import build_enhanced_unet
from train import train_model

# Build model
model = build_enhanced_unet(input_shape=(128, 128, 6))

# Train
history = train_model(
    model=model,
    train_data=train_dataset,
    val_data=val_dataset,
    epochs=50,
    batch_size=16
)
```

### Making Predictions

```python
from predict import predict_landslide

# Load trained model
model = load_model('models/best_model.h5')

# Predict on new image
prediction = predict_landslide(
    model=model,
    image_path='path/to/satellite_image.tif'
)
```

### Generating Interpretability Visualizations

```python
from interpretability import generate_interpretability_grid

# Generate all interpretability visualizations
interpretability_grid = generate_interpretability_grid(
    model=model,
    image=test_image,
    mask=predicted_mask
)
```

### Command Line Interface

```bash
# Train model
python train.py --config configs/enhanced_unet.yaml --epochs 50

# Evaluate model
python evaluate.py --model models/best_model.h5 --test-data data/test/

# Generate predictions with interpretability
python predict.py --model models/best_model.h5 --input data/sample.tif --visualize
```

---

## 📈 Results

### Model Performance Comparison

| Model Variant | Val F1 | Val Precision | Val Recall | Val Loss |
|---------------|--------|---------------|------------|----------|
| Baseline U-Net | 0.67 | 0.74 | 0.64 | 0.43 |
| U-Net + ASPP | 0.69 | 0.74 | 0.69 | 0.35 |
| U-Net + ResNet50 + CBAM + ASPP | **0.71** | **0.74** | **0.70** | **0.32** |

### Key Findings

✅ **Precision remained stable** across all variants (~0.74), showing consistent reliability

✅ **Recall improved significantly** with ASPP (+5 points) and CBAM (+1 point)

✅ **Multi-scale context** (ASPP) and **pretrained representations** (ResNet50) complemented each other

✅ **Training efficiency**: Mixed-precision training reduced GPU memory usage by ~30%

---

## 🔍 Interpretability

### Implemented Techniques

#### 1. **Grad-CAM** (Gradient-weighted Class Activation Mapping)
Visualizes which regions of the image the model focuses on when making predictions.

#### 2. **Smooth Grad-CAM**
More stable variant that reduces noise by averaging multiple perturbed inputs.

#### 3. **Guided Grad-CAM**
Combines Grad-CAM with saliency maps for pixel-level precision.

#### 4. **LIME** (Local Interpretable Model-Agnostic Explanations)
Highlights the top-k superpixels driving each prediction.

#### 5. **Channel Sensitivity Analysis**
Reveals which input channels (RGB, NDVI, Slope, Elevation) contribute most to predictions.

### Channel Sensitivity Results

| Channel | Mean Prediction Impact |
|---------|----------------------|
| **Red** | **0.1315** ⭐ |
| Green | 0.0588 |
| Blue | 0.0443 |
| NDVI | 0.0763 |
| **Slope** | **0.1313** ⭐ |
| Elevation | 0.0057 |

**Key Insight**: Soil color (Red band) and terrain gradient (Slope) are the strongest predictors of landslide risk.

### Interpretability Visualization Grid

The model generates a comprehensive 6-panel visualization showing:

1. Raw Grad-CAM heatmap
2. Grad-CAM overlay on RGB
3. Smooth Grad-CAM
4. LIME superpixel explanation
5. Guided Grad-CAM with threshold
6. Channel sensitivity bar chart

---

## 📁 Project Structure

```
Interpretable-Unet-based-Landslide-Detection-Model/
│
├── data/                           # Dataset directory
│   ├── train/                      # Training images and masks
│   ├── val/                        # Validation images and masks
│   └── test/                       # Test images and masks
│
├── models/                         # Model architectures
│   ├── baseline_unet.py            # Baseline U-Net implementation
│   ├── unet_aspp.py                # U-Net with ASPP
│   └── enhanced_unet.py            # ResNet50 + CBAM + ASPP
│
├── notebooks/                      # Jupyter notebooks
│   ├── 01_EDA.ipynb                # Exploratory Data Analysis
│   ├── 02_Model_Training.ipynb     # Training experiments
│   └── 03_Interpretability.ipynb   # Interpretability analysis
│
├── src/                            # Source code
│   ├── data_loader.py              # Data loading and preprocessing
│   ├── augmentation.py             # Data augmentation
│   ├── losses.py                   # Custom loss functions
│   ├── metrics.py                  # Evaluation metrics
│   └── interpretability.py         # Interpretability methods
│
├── configs/                        # Configuration files
│   ├── baseline_unet.yaml
│   ├── unet_aspp.yaml
│   └── enhanced_unet.yaml
│
├── scripts/                        # Utility scripts
│   ├── train.py                    # Training script
│   ├── evaluate.py                 # Evaluation script
│   └── predict.py                  # Prediction script
│
├── results/                        # Training results
│   ├── plots/                      # Training curves
│   ├── interpretability/           # Interpretability visualizations
│   └── predictions/                # Model predictions
│
├── docs/                           # Documentation
│   ├── architecture.md
│   ├── interpretability.md
│   └── dataset.md
│
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── LICENSE                         # MIT License
└── .gitignore
```

---

## 🔮 Future Work

### Immediate Improvements

- [ ] Implement **Focal Tversky Loss** to better handle class imbalance
- [ ] Add **boundary-aware losses** for improved edge segmentation
- [ ] Explore **self-supervised pretraining** on BigEarthNet or EuroSAT
- [ ] Implement **uncertainty estimation** using Bayesian dropout

### Advanced Research Directions

- [ ] **Multi-temporal analysis**: Incorporate time-series data to track landslide evolution
- [ ] **SAR integration**: Add Synthetic Aperture Radar data for all-weather monitoring
- [ ] **Domain adaptation**: Test transferability to other regions in Ghana and Africa
- [ ] **Real-time deployment**: Optimize for edge devices and create web API
- [ ] **Ensemble methods**: Combine multiple architectures for robust predictions
- [ ] **Contrastive learning**: Reduce dependency on labeled data

### Deployment Goals

- [ ] Build REST API for model serving
- [ ] Create web dashboard for disaster management teams
- [ ] Integrate with early warning systems
- [ ] Mobile app for field validation

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### Contribution Guidelines

- Follow PEP 8 style guide for Python code
- Add docstrings to all functions and classes
- Include unit tests for new features
- Update documentation as needed

---

## 📝 Citation

If you use this work in your research, please cite:

```bibtex
@misc{osei-opoku2025interpretable,
  title={Interpretable U-Net-Based Landslide Detection Model},
  author={Osei-Opoku, Nana Kwaku},
  year={2025},
  institution={Academic City University College},
  howpublished={\url{https://github.com/oseiopoku-dev/Interpretable-Unet-based-Landslide-Detection-Model}}
}
```

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

### Dataset
- **Landslide4Sense**: Reference benchmark dataset ([GitHub](https://github.com/IAMSPACEorg/landslide4sense))

### Inspiration & References
This work builds upon several key papers in landslide detection and semantic segmentation:

1. Ghorbanzadeh et al. (2022) - Landslide4Sense benchmark
2. Ronneberger et al. (2015) - U-Net architecture
3. Chen et al. (2017) - DeepLab and ASPP
4. Woo et al. (2018) - CBAM attention mechanism
5. Selvaraju et al. (2017) - Grad-CAM interpretability

### Tools & Frameworks
- TensorFlow/Keras for deep learning
- LIME for model interpretability
- Sentinel-2 & ALOS PALSAR for satellite data

---

## 📧 Contact

**Nana Kwaku Osei-Opoku**
- GitHub: [@oseiopoku-dev](https://github.com/oseiopoku-dev)
- LinkedIn: [Your LinkedIn Profile]
- Email: [Your Email]

**Institution**: Academic City University College

---

## 🌟 Star History

If you find this project helpful, please consider giving it a star ⭐!

[![Star History Chart](https://api.star-history.com/svg?repos=oseiopoku-dev/Interpretable-Unet-based-Landslide-Detection-Model&type=Date)](https://star-history.com/#oseiopoku-dev/Interpretable-Unet-based-Landslide-Detection-Model&Date)

---

<div align="center">
  
**Built with ❤️ for disaster prevention and community safety**

[Report Bug](https://github.com/oseiopoku-dev/Interpretable-Unet-based-Landslide-Detection-Model/issues) · [Request Feature](https://github.com/oseiopoku-dev/Interpretable-Unet-based-Landslide-Detection-Model/issues)

</div>
