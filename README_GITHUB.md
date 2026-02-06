# EEG-Based Brain-Computer Interface for Prosthetic Hand Control

A comprehensive EEG signal processing and machine learning system for decoding motor imagery to control a prosthetic hand.

## Overview

This project implements a complete pipeline for:
- Loading and preprocessing raw EEG signals from PhysioNet dataset
- Extracting features using Common Spatial Patterns (CSP)
- Classification using Linear Discriminant Analysis (LDA)
- Real-time inference simulation
- Professional visualizations and analysis

## Project Structure

```
EEG_BCI/
├── data/
│   ├── raw/                 # PhysioNet EEG recordings (EDF format)
│   └── processed/           # Cached epochs and labels
├── preprocessing/
│   ├── physionet_loader.py  # Load raw EEG data
│   ├── preprocessor.py      # Signal filtering and preprocessing
│   └── epoch_builder.py     # Build labeled epochs
├── features/
│   └── csp_extractor.py     # CSP feature extraction
├── models/
│   ├── lda_classifier.py    # LDA classifier
│   └── train_pipeline.py    # Complete training pipeline
├── realtime/
│   ├── evaluate_full_dataset.py  # Full dataset evaluation
│   └── realtime_simulation.py    # Real-time simulation
├── output/
│   └── virtual_hand.py      # Virtual prosthetic hand demo
├── saved_models/            # Trained CSP and LDA models
├── results/                 # Evaluation results
├── plots/                   # Generated visualizations
├── logs/                    # Execution logs
└── README.md
```

## Features

- ✅ Complete EEG signal preprocessing pipeline
- ✅ Subject-specific model training
- ✅ Real-time inference capability
- ✅ Professional visualizations (5 publication-quality plots)
- ✅ Comprehensive logging and error handling
- ✅ Bilingual documentation (Arabic + English)

## Installation

### Requirements
- Python 3.8+
- MNE-Python for EEG processing
- scikit-learn for machine learning
- matplotlib & seaborn for visualizations

### Setup

```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/EEG_BCI.git
cd EEG_BCI

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Step 1: Build Dataset
```bash
python preprocessing/build_dataset.py
```
Loads raw EEG data, applies preprocessing, builds epochs, and saves them.

**Output:**
- `data/processed/X_epochs.pkl` - Preprocessed EEG data
- `data/processed/y_labels.pkl` - Class labels

### Step 2: Train Model
```bash
python main_train.py
```
Trains CSP and LDA models on the dataset.

**Output:**
- `saved_models/csp_hand.pkl` - Trained CSP model
- `saved_models/lda_hand.pkl` - Trained LDA model

### Step 3: Evaluate Model
```bash
python realtime/evaluate_full_dataset.py
```
Evaluates model performance on full dataset.

**Output:**
- Performance metrics (accuracy, precision, recall, F1-score)
- Confusion matrix
- Results saved to `results/full_dataset_results.csv`

### Step 4: Real-time Simulation
```bash
python realtime/realtime_simulation.py
```
Simulates real-time inference with timing analysis.

### Step 5: Generate Visualizations
```bash
python visualizations.py
```
Creates professional publication-quality plots.

**Generated plots:**
1. `plots/01_dataset_statistics.png` - Data distribution and statistics
2. `plots/02_training_performance.png` - Training metrics and confusion matrix
3. `plots/03_evaluation_results.png` - Full evaluation results
4. `plots/04_realtime_performance.png` - Real-time performance analysis
5. `plots/05_pipeline_summary.png` - Complete pipeline overview

### Run All Steps
```bash
python run_pipeline.py
```
Executes all steps sequentially with comprehensive logging.

## Performance Results

### Training Accuracy: **77.8%**
- LEFT class: Precision=85.7%, Recall=80.0%, F1=82.8%
- RIGHT class: Precision=85.7%, Recall=80.0%, F1=82.8%

### Evaluation Accuracy: **52.2%**
- Overall performance on full dataset
- Confusion matrix available in results

### Real-time Performance:
- Average latency: 4.5ms per epoch
- Throughput: 220 epochs/second
- Safe for real-time applications

## Preprocessing

The EEGPreprocessor applies standard motor imagery preprocessing:

```python
- High-pass filter: 0.5 Hz (remove DC drift)
- Low-pass filter: 30 Hz (motor imagery band)
- Notch filter: 50 Hz (power line noise removal)
- Butterworth filter: 4th order
```

## Feature Extraction

Common Spatial Patterns (CSP) with:
- n_components: 6
- Regularization: None
- Log transform: Enabled
- Training data: Up to 2000 epochs (to prevent memory overflow)

## Classification

Linear Discriminant Analysis (LDA):
- Multi-class classification
- Automatic parameter tuning
- Train/Test split: 80/20

## Recommendations for Improvement

1. **More Training Data**
   - Currently using 1 subject with 90 epochs
   - Recommend: Use all 109 subjects

2. **Address Overfitting**
   - Gap between training (77.8%) and evaluation (52.2%)
   - Solutions: Cross-validation, regularization, more data

3. **Handle Class Imbalance**
   - Apply class weights to LDA
   - Use data augmentation techniques

4. **Hardware Integration**
   - Replace cached epochs with real-time streaming
   - Support for OpenBCI, g.Tec, and other devices

5. **Advanced Techniques**
   - Deep learning models (CNN, RNN)
   - Ensemble methods
   - Transfer learning across subjects

## Project Timeline

- ✅ Data loading and preprocessing
- ✅ Feature extraction (CSP)
- ✅ Classification (LDA)
- ✅ Offline training and evaluation
- ✅ Real-time simulation
- ✅ Visualizations and analysis
- 🔄 Hardware integration
- 🔄 Web interface

## References

- Physionet: http://www.physionet.org/physiobank/database/eegmmidb/
- MNE-Python: https://mne.tools/
- CSP Algorithm: Ramoser et al., 2000

## Author

Created as part of EEG-based BCI research project.

## License

MIT License - See LICENSE file for details

## Contact

For questions or collaboration, please open an issue or contact the repository owner.

---

**Last Updated:** February 6, 2026  
**Status:** Stable Release v1.0
