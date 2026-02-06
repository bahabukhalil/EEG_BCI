"""
This class implements the complete offline training pipeline for the
EEG-based prosthetic hand control system. It orchestrates all major
stages of the BCI workflow, including raw EEG loading, preprocessing,
epoch construction, feature extraction using CSP, and multi-class
classification using LDA.

The TrainingPipeline performs subject-specific training, evaluates
model performance, and saves the trained CSP and LDA models for later
use during real-time inference. This class is executed once during
the offline phase and is never used during real-time operation.

-------------------------
Arabic Explanation:
-------------------------
هذا الكلاس مسؤول عن تنفيذ خط التدريب الكامل (Offline Training)
لنظام التحكم باليد الاصطناعية المعتمد على الـ EEG. يقوم بربط جميع
مراحل نظام الـ BCI، بدءًا من تحميل الإشارات الخام، مرورًا
بالمعالجة المسبقة، وبناء الـ epochs، واستخراج الميزات باستخدام
CSP، وانتهاءً بتصنيف الإشارات باستخدام LDA.

يقوم TrainingPipeline بتدريب النظام على بيانات خاصة بمستخدم واحد،
تقييم أداء النموذج، وحفظ نماذج CSP و LDA المدربة لاستخدامها لاحقًا
في مرحلة التشغيل بالوقت الحقيقي. يتم تشغيل هذا الكلاس مرة واحدة
فقط أثناء مرحلة التدريب، ولا يُستخدم نهائيًا أثناء الـ real-time
operation.
"""

import numpy as np
import joblib
from sklearn.model_selection import train_test_split

from preprocessing.physionet_loader import PhysioNetLoader
from preprocessing.preprocessor import EEGPreprocessor
from preprocessing.epoch_builder import EpochBuilder
from features.csp_extractor import CSPFeatureExtractor
from models.lda_classifier import LDAClassifier


class TrainingPipeline:
    """
    Subject-specific multi-class hand control training
    """

    def __init__(self, data_path):
        self.data_path = data_path

    def run(self):
        # 1️⃣ Load ONE subject
        loader = PhysioNetLoader(
            data_path=self.data_path,
            subjects=[1],  # 🔥 SUBJECT-SPECIFIC
            runs=[3, 4, 6, 8, 10, 12]
        )
        raws = loader.load_all()

        # 2️⃣ Preprocess
        pre = EEGPreprocessor()
        raws = pre.process(raws)

        # 3️⃣ Epoching
        builder = EpochBuilder()
        X, y = builder.build(raws)

        print(f"🧠 Total epochs: {X.shape[0]}")

        # 4️⃣ CSP (subset only)
        MAX_CSP = 2000
        if X.shape[0] > MAX_CSP:
            idx = np.random.choice(X.shape[0], MAX_CSP, replace=False)
            X_csp_train = X[idx]
            y_csp_train = y[idx]
        else:
            X_csp_train, y_csp_train = X, y

        csp = CSPFeatureExtractor(n_components=6)
        csp.fit(X_csp_train, y_csp_train)

        X_csp = csp.transform(X)

        # 5️⃣ Train/Test
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_csp, y, test_size=0.2, random_state=42, stratify=y
        )

        lda = LDAClassifier()
        lda.train(X_tr, y_tr)

        acc, cm = lda.evaluate(X_te, y_te)

        print(f"🔥 Accuracy: {acc:.3f}")
        print("🧩 Confusion Matrix:")
        print(cm)

        # 6️⃣ Save models
        joblib.dump(csp.get_model(), "saved_models/csp_hand.pkl")
        joblib.dump(lda.get_model(), "saved_models/lda_hand.pkl")

        print("💾 Hand-control models saved")
