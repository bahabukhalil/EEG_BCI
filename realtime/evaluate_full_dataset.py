"""
This script performs full-dataset inference and evaluation using the
trained CSP and LDA models. It simulates real-time behavior by loading
pre-trained models, applying the same band-pass filtering used during
training, transforming EEG epochs using CSP, and predicting class
labels using the LDA classifier.

The script evaluates system performance by computing accuracy,
confusion matrix, and detailed classification metrics, and saves
per-epoch prediction results to a CSV file for further analysis.
No training or model updating is performed in this stage.

Pipeline Position:
- Stage 7: Offline Inference and System Evaluation

-------------------------
Arabic Explanation:
-------------------------
هذا السكربت مسؤول عن تنفيذ مرحلة التنبؤ (Inference) والتقييم على
كامل مجموعة البيانات باستخدام نماذج CSP و LDA المدربة مسبقًا.
يقوم بمحاكاة سلوك النظام بالوقت الحقيقي من خلال تحميل النماذج،
تطبيق نفس الفلترة المستخدمة أثناء التدريب، تحويل الـ epochs
باستخدام CSP، ثم التنبؤ بالكلاس المناسب باستخدام LDA.

يحسب السكربت مؤشرات الأداء مثل الدقة (accuracy)، مصفوفة
الالتباس، وتقرير التصنيف الكامل، كما يقوم بحفظ نتائج التنبؤ
لكل epoch في ملف CSV للتحليل لاحقًا. لا يتم تنفيذ أي تدريب
أو تحديث للنموذج في هذه المرحلة.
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
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import csv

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

OUTPUT_FILE = "results/full_dataset_results.csv"

# ======================================
# Load models
# ======================================
csp = joblib.load("saved_models/csp_hand.pkl")
lda = joblib.load("saved_models/lda_hand.pkl")

# ======================================
# Load cached dataset
# ======================================
X = joblib.load("data/processed/X_epochs.pkl")
y_true = joblib.load("data/processed/y_labels.pkl")

print(f"📦 Loaded dataset: X={X.shape}, y={y_true.shape}")

# ======================================
# Band-pass filter
# ======================================
def bandpass(data, fs=FS, low=LOW, high=HIGH):
    b, a = butter(4, [low/(fs/2), high/(fs/2)], btype="band")
    return filtfilt(b, a, data, axis=1)

# ======================================
# Inference loop
# ======================================
y_pred = []

for i in range(X.shape[0]):
    raw_epoch = X[i]
    filtered = bandpass(raw_epoch)

    X_rt = filtered[np.newaxis, :, :]
    X_csp = csp.transform(X_rt)
    pred = lda.predict(X_csp)[0]

    y_pred.append(pred)

y_pred = np.array(y_pred)

# ======================================
# Metrics
# ======================================
acc = accuracy_score(y_true, y_pred)
cm = confusion_matrix(y_true, y_pred)

print("\n================ RESULTS ================")
print(f"🔥 Overall Accuracy: {acc:.3f}")
print("\n🧩 Confusion Matrix:")
print(cm)

print("\n📊 Classification Report:")
print(classification_report(
    y_true,
    y_pred,
    target_names=[LABEL_NAMES[i] for i in np.unique(y_true)]
))

# ======================================
# Save detailed results
# ======================================
os.makedirs("results", exist_ok=True)

with open(OUTPUT_FILE, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Epoch Index", "Expected", "Predicted", "Correct"])

    for i in range(len(y_true)):
        writer.writerow([
            i,
            LABEL_NAMES.get(y_true[i], y_true[i]),
            LABEL_NAMES.get(y_pred[i], y_pred[i]),
            int(y_true[i] == y_pred[i])
        ])

print(f"\n💾 Full results saved to: {OUTPUT_FILE}")
