"""
This script builds the EEG dataset used for training and evaluation
in the BCI system. It connects the preprocessing pipeline by loading
raw EEG recordings, applying signal preprocessing, segmenting the
data into labeled epochs, and saving the final feature-ready dataset
to disk.

Execution:
- This file is intended to be run as a standalone script.
- Running it generates and stores the processed EEG epochs (X) and
  their corresponding class labels (y) as serialized files.

Pipeline Position:
- Stage 1: Raw EEG loading (PhysioNetLoader)
- Stage 2: Signal preprocessing (EEGPreprocessor)
- Stage 3: Epoch building and labeling (EpochBuilder)

Dependencies:
- Relies on PhysioNetLoader to provide raw EEG data.
- Uses EEGPreprocessor for filtering and signal conditioning.
- Uses EpochBuilder to create fixed-length labeled epochs.

-------------------------
Arabic Explanation:
-------------------------
هذا السكربت مسؤول عن بناء مجموعة البيانات النهائية المستخدمة في
تدريب وتقييم نظام الـ BCI. يقوم بربط مراحل المعالجة معًا، حيث
يبدأ بتحميل إشارات الـ EEG الخام، ثم تطبيق المعالجة المسبقة،
وبعدها تقسيم الإشارة إلى مقاطع زمنية معنونة (epochs)، وأخيرًا
حفظ البيانات الناتجة على القرص.

طريقة التشغيل:
- هذا الملف يُشغَّل مباشرة كسكربت مستقل.
- عند تشغيله، يتم إنشاء ملفات تحتوي على بيانات الـ EEG المعالجة
  (X) والتسميات المقابلة لها (y).

موقعه في الـ Pipeline:
- المرحلة الأولى: تحميل البيانات الخام
- المرحلة الثانية: المعالجة المسبقة للإشارة
- المرحلة الثالثة: بناء الـ epochs والتسميات

الاعتماديات:
- يعتمد على PhysioNetLoader لجلب الإشارة الخام.
- يستخدم EEGPreprocessor لتنظيف وفلترة الإشارة.
- يستخدم EpochBuilder لإنشاء البيانات الجاهزة للتعلم الآلي.
"""


import sys
import os
import joblib

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

from preprocessing.physionet_loader import PhysioNetLoader
from preprocessing.preprocessor import EEGPreprocessor
from preprocessing.epoch_builder import EpochBuilder

OUTPUT_DIR = "data/processed"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def main():
    loader = PhysioNetLoader(
        data_path="data/raw",
        subjects=[1],
        runs=[3, 4, 6, 8, 10, 12]
    )

    raws = loader.load_all()

    pre = EEGPreprocessor()
    raws = pre.process(raws)

    builder = EpochBuilder()
    X, y = builder.build(raws)

    joblib.dump(X, f"{OUTPUT_DIR}/X_epochs.pkl")
    joblib.dump(y, f"{OUTPUT_DIR}/y_labels.pkl")

    print("✅ Dataset built and saved:")
    print(f"   X: {X.shape}")
    print(f"   y: {y.shape}")

if __name__ == "__main__":
    main()

