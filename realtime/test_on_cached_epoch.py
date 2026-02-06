"""
This script simulates real-time inference for the EEG-based BCI system
using pre-trained CSP and LDA models. It randomly selects a single EEG
epoch from the cached dataset, applies the same band-pass filtering
used during training, transforms the signal using CSP, and predicts
the motor imagery class using the trained LDA classifier.

The purpose of this script is to validate the real-time inference
pipeline without performing any retraining or preprocessing steps.
It demonstrates how a single incoming EEG window would be processed
and classified during live system operation.

Pipeline Position:
- Stage 8: Real-Time Inference Simulation

-------------------------
Arabic Explanation:
-------------------------
هذا السكربت يقوم بمحاكاة عملية التنبؤ بالوقت الحقيقي (Real-Time
Inference) في نظام الـ BCI باستخدام نماذج CSP و LDA المدربة مسبقًا.
يتم اختيار epoch عشوائي واحد من البيانات المخزنة، ثم تطبيق نفس
فلترة الـ band-pass المستخدمة أثناء التدريب، وبعدها تحويل الإشارة
باستخدام CSP والتنبؤ بالكلاس المناسب عبر LDA.

هدف هذا السكربت هو التأكد من أن مسار الـ real-time inference يعمل
بشكل صحيح بدون أي إعادة تدريب أو معالجة إضافية. كما يوضّح كيف
سيتم التعامل مع نافذة EEG واحدة عند تشغيل النظام بشكل حي.
"""

import sys
import os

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
FS = 160
LOW = 8
HIGH = 30

LABEL_NAMES = {
    0: "LEFT (Open)",
    1: "RIGHT (Close)",
    2: "FEET (Rotate)",
    3: "TONGUE (Stop)"
}

# ======================================
# Load trained models
# ======================================
csp = joblib.load("saved_models/csp_hand.pkl")
lda = joblib.load("saved_models/lda_hand.pkl")

# ======================================
# Load cached dataset (NO preprocessing here)
# ======================================
X = joblib.load("data/processed/X_epochs.pkl")
y = joblib.load("data/processed/y_labels.pkl")

print(f"📦 Loaded cached dataset")
print(f"   X shape: {X.shape}")
print(f"   y shape: {y.shape}")

# ======================================
# Band-pass filter (same as real-time)
# ======================================
def bandpass(data, fs=FS, low=LOW, high=HIGH):
    b, a = butter(4, [low/(fs/2), high/(fs/2)], btype="band")
    return filtfilt(b, a, data, axis=1)

# ======================================
# Pick random epoch
# ======================================
idx = np.random.randint(0, X.shape[0])

raw_epoch = X[idx]       # shape (64, 481)
true_label = y[idx]

# ======================================
# Simulate real-time inference
# ======================================
filtered = bandpass(raw_epoch)
X_rt = filtered[np.newaxis, :, :]   # (1, 64, 481)

X_csp = csp.transform(X_rt)
pred_label = lda.predict(X_csp)[0]

# ======================================
# Result
# ======================================
print("=" * 45)
print(f"🧠 Epoch index : {idx}")
print(f"✅ Expected   : {LABEL_NAMES.get(true_label, true_label)}")
print(f"🤖 Predicted  : {LABEL_NAMES.get(pred_label, pred_label)}")
print("=" * 45)

