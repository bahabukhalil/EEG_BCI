🧠 EEG-Based Brain–Computer Interface for Prosthetic Hand Control

This project implements a non-invasive EEG-based Brain–Computer Interface (BCI) system that decodes motor imagery signals to control a prosthetic hand.
The system follows a strict offline training → online inference architecture to ensure stability, safety, and real-time feasibility.

📂 Project Structure
EEG_BCI/
│
├── data/
│   ├── raw/                # PhysioNet raw EEG data (EDF files)
│   └── processed/          # Cached epochs and labels (.pkl)
│
├── preprocessing/
│   ├── physionet_loader.py # Load raw EEG data
│   ├── preprocessor.py    # Signal preprocessing (filtering)
│   └── epoch_builder.py   # Build labeled EEG epochs
│
├── features/
│   └── csp_extractor.py   # CSP feature extraction
│
├── models/
│   ├── lda_classifier.py  # LDA classifier
│   └── training_pipeline.py # Full offline training pipeline
│
├── realtime/
│   ├── evaluate_full_dataset.py # Offline inference & evaluation
│   └── realtime_simulation.py   # Real-time inference simulation
│
├── output/
│   └── virtual_hand.py    # Virtual prosthetic hand (demo output)
│
├── saved_models/
│   ├── csp_hand.pkl       # Trained CSP model
│   └── lda_hand.pkl       # Trained LDA model
│
├── results/
│   └── full_dataset_results.csv # Detailed inference results
│
└── README.md

🧩 System Pipeline Overview
Raw EEG
→ Preprocessing
→ Epoching & Labeling
→ CSP Feature Extraction
→ LDA Classification
→ Save Trained Models
→ Inference / Evaluation
→ Virtual Hand Output

⚙️ Environment Setup
1️⃣ Create Python environment (recommended)
python -m venv venv
source venv/bin/activate   # Linux / Mac
venv\Scripts\activate      # Windows

2️⃣ Install required libraries
pip install numpy scipy scikit-learn mne joblib matplotlib

▶️ How to Run the Project (Step-by-Step)
🟢 Step 1: Build the EEG Dataset

Loads raw EEG, preprocesses it, builds epochs, and saves them.

python preprocessing/build_dataset.py


Output:

data/processed/X_epochs.pkl
data/processed/y_labels.pkl

🟢 Step 2: Offline Training (CSP + LDA)

Trains subject-specific models and saves them for real-time use.

python main_train.py


Output:

saved_models/csp_hand.pkl
saved_models/lda_hand.pkl

🟢 Step 3: Full Dataset Evaluation

Runs inference on all epochs and computes performance metrics.

python realtime/evaluate_full_dataset.py


Output:

Accuracy

Confusion Matrix

Classification Report

CSV file:

results/full_dataset_results.csv

🟢 Step 4: Real-Time Inference Simulation

Simulates real-time behavior on a single EEG epoch.

python realtime/realtime_simulation.py


Output Example:

Expected: LEFT (Open)
Predicted: LEFT (Open)

✋ Virtual Prosthetic Hand Output

The VirtualHand class provides a simple software-based visualization of the final system output, translating decoded commands into readable prosthetic actions (OPEN / CLOSE).

This allows demonstration of system behavior without requiring physical hardware.

🎓 Key Design Principles

Non-invasive EEG only (no EMG, no implants)

Offline training, online inference

Discrete command-based control

Subject-specific personalization

Real-time safe and stable operation

🧠 Academic Note

The system strictly separates training and inference phases.
No model retraining or adaptation occurs during real-time operation.

“The classifier is trained offline using the full dataset, and during real-time operation, the system performs inference only by applying the learned spatial filters and classification weights to incoming EEG data.”

📌 Author

EEG-Based Brain–Computer Interface for Prosthetic Hand Control
Graduation Project – Computer Systems Engineering