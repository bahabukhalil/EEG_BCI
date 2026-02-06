"""
This script demonstrates real-time inference simulation for the EEG-based
BCI system. Unlike offline evaluation (evaluate_full_dataset.py), this
script simulates streaming EEG data processing, where epochs arrive
sequentially and predictions are made with minimal latency.

The script loads pre-trained CSP and LDA models, then simulates
real-time classification by processing epochs one at a time, applying
band-pass filtering, feature extraction, and prediction in order.
Classification results are printed live with timestamps.

Pipeline Position:
- Stage 8: Real-time Inference Simulation

This script can be extended to interface with actual real-time EEG
streaming hardware (OpenBCI, g.Tec, etc.) by replacing the cached
epoch loader with a hardware interface.

-------------------------
Arabic Explanation:
-------------------------
هذا السكربت يوضح محاكاة الاستدلال بالوقت الحقيقي (Real-time Inference)
لنظام الـ BCI المعتمد على الـ EEG. على عكس التقييم الكامل في الـ
evaluate_full_dataset.py، يحاكي هذا السكربت معالجة بيانات Streaming
حيث تأتي الـ epochs بشكل متسلسل والتنبؤات تتم مع تأخير زمني أقل.

يقوم السكربت بتحميل نماذج CSP و LDA المدربة، ثم يحاكي معالجة البيانات
بالوقت الحقيقي بمعالجة epoch واحد في كل مرة، تطبيق الفلترة، استخراج
الميزات، والتنبؤ بالتسلسل الطبيعي. تُطبع نتائج التصنيف مباشرة مع
الوقت (timestamp).

موقعه في الـ Pipeline:
- المرحلة الثامنة: محاكاة الاستدلال بالوقت الحقيقي

يمكن توسيع هذا السكربت لواجهة أجهزة EEG فعلية (OpenBCI, g.Tec, وغيرها)
بتبديل آلية جلب الـ epochs من الـ cache إلى واجهة أجهزة مباشرة.
"""

import sys
import os
import time
from datetime import datetime

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

# ======================================
# Imports
# ======================================
import numpy as np
import joblib
from scipy.signal import butter, filtfilt

# ======================================
# Config
# ======================================
FS = 160                    # Sampling frequency (Hz)
LOW = 8                     # Low-pass cutoff (Hz)
HIGH = 30                   # High-pass cutoff (Hz)
SIMULATION_SPEED = 1.0      # Speed multiplier for simulation (1.0 = real-time)

LABEL_NAMES = {
    0: "LEFT (Open)",
    1: "RIGHT (Close)",
    2: "FEET (Rotate)",
    3: "TONGUE (Stop)"
}

# ======================================
# Load pre-trained models
# ======================================
print("🔄 Loading pre-trained models...")
try:
    csp = joblib.load("saved_models/csp_hand.pkl")
    lda = joblib.load("saved_models/lda_hand.pkl")
    print("✅ Models loaded successfully")
except FileNotFoundError as e:
    print(f"❌ Error: Could not find saved models. {e}")
    print("   Please run 'python main_train.py' first to train the models.")
    sys.exit(1)

# ======================================
# Load cached dataset for simulation
# ======================================
print("📦 Loading cached EEG epochs for simulation...")
try:
    X_epochs = joblib.load("data/processed/X_epochs.pkl")
    y_true = joblib.load("data/processed/y_labels.pkl")
    print(f"✅ Loaded {X_epochs.shape[0]} epochs")
except FileNotFoundError as e:
    print(f"❌ Error: Could not find cached epochs. {e}")
    print("   Please run 'python preprocessing/build_dataset.py' first.")
    sys.exit(1)

# ======================================
# Band-pass filter function
# ======================================
def bandpass_filter(data, fs=FS, low=LOW, high=HIGH):
    """
    Apply band-pass Butterworth filter to EEG data.
    
    Parameters
    ----------
    data : np.ndarray
        Raw EEG epoch [channels, samples]
    fs : float
        Sampling frequency (Hz)
    low : float
        Low-pass cutoff (Hz)
    high : float
        High-pass cutoff (Hz)
    
    Returns
    -------
    filtered : np.ndarray
        Filtered EEG epoch
    """
    nyquist = fs / 2
    b, a = butter(4, [low/nyquist, high/nyquist], btype="band")
    return filtfilt(b, a, data, axis=1)


# ======================================
# Real-time inference simulation
# ======================================
def run_realtime_simulation(max_epochs=None):
    """
    Simulate real-time inference on cached epochs.
    
    Parameters
    ----------
    max_epochs : int or None
        Maximum number of epochs to process.
        If None, process all epochs.
    """
    n_epochs = X_epochs.shape[0]
    
    if max_epochs is not None:
        n_epochs = min(max_epochs, n_epochs)
    
    print(f"\n{'='*50}")
    print(f"🎯 Starting Real-time Inference Simulation")
    print(f"{'='*50}")
    print(f"📊 Processing {n_epochs} epochs")
    print(f"⏱️  Simulation speed: {SIMULATION_SPEED}x")
    print(f"{'='*50}\n")
    
    correct_count = 0
    start_time = time.time()
    epoch_times = []
    
    for epoch_idx in range(n_epochs):
        # Simulate streaming delay
        if SIMULATION_SPEED > 0:
            epoch_duration = X_epochs[epoch_idx].shape[1] / FS  # Duration in seconds
            sleep_time = epoch_duration / SIMULATION_SPEED
            time.sleep(sleep_time)
        
        epoch_process_start = time.time()
        
        # Get raw epoch
        raw_epoch = X_epochs[epoch_idx]
        true_label = y_true[epoch_idx]
        
        # 1️⃣ Apply band-pass filter
        filtered = bandpass_filter(raw_epoch, fs=FS, low=LOW, high=HIGH)
        
        # 2️⃣ Extract CSP features
        X_csp = csp.transform(filtered[np.newaxis, :, :])
        
        # 3️⃣ Predict using LDA
        pred_label = lda.predict(X_csp)[0]
        
        epoch_process_time = time.time() - epoch_process_start
        epoch_times.append(epoch_process_time)
        
        # Check if prediction is correct
        is_correct = (pred_label == true_label)
        if is_correct:
            correct_count += 1
        
        # Print result with formatting
        status_icon = "✅" if is_correct else "❌"
        timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        
        print(
            f"{status_icon} [{timestamp}] Epoch {epoch_idx+1:3d} | "
            f"True: {LABEL_NAMES[true_label]:15s} | "
            f"Pred: {LABEL_NAMES[pred_label]:15s} | "
            f"Time: {epoch_process_time*1000:.2f}ms"
        )
        
        # Show progress every 10 epochs
        if (epoch_idx + 1) % 10 == 0:
            running_acc = correct_count / (epoch_idx + 1)
            avg_time = np.mean(epoch_times[-10:])
            print(f"   📈 Running Accuracy: {running_acc:.2%} | Avg Process Time: {avg_time*1000:.2f}ms\n")
    
    # ======================================
    # Summary Statistics
    # ======================================
    total_time = time.time() - start_time
    final_accuracy = correct_count / n_epochs
    avg_process_time = np.mean(epoch_times)
    max_process_time = np.max(epoch_times)
    min_process_time = np.min(epoch_times)
    
    print(f"\n{'='*50}")
    print(f"🏁 Real-time Simulation Complete")
    print(f"{'='*50}")
    print(f"📊 Final Accuracy: {final_accuracy:.2%} ({correct_count}/{n_epochs})")
    print(f"⏱️  Total Simulation Time: {total_time:.2f}s")
    print(f"⚡ Average Processing Time per Epoch: {avg_process_time*1000:.2f}ms")
    print(f"   Min: {min_process_time*1000:.2f}ms | Max: {max_process_time*1000:.2f}ms")
    print(f"{'='*50}\n")


# ======================================
# Main execution
# ======================================
if __name__ == "__main__":
    try:
        # Run simulation on all epochs (or customize with max_epochs parameter)
        run_realtime_simulation(max_epochs=None)
        print("✅ Simulation completed successfully!")
    except KeyboardInterrupt:
        print("\n\n⚠️  Simulation interrupted by user")
    except Exception as e:
        print(f"\n❌ Error during simulation: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
