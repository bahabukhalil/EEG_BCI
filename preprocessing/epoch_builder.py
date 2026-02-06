"""
This class is responsible for converting raw EEG recordings into
labeled epochs suitable for machine learning. It extracts motor
imagery events from EEG annotations, segments the continuous signal
into fixed-length time windows (epochs), and assigns a numerical
class label to each epoch based on the motor imagery task.

The EpochBuilder operates after raw data loading and before feature
extraction. It ensures consistent epoch length across recordings
and produces the final (X, y) dataset used for training and
evaluation in the BCI pipeline.

-------------------------
Arabic Explanation:
-------------------------
هذا الكلاس مسؤول عن تحويل إشارات الـ EEG الخام إلى مقاطع زمنية
(Epochs) جاهزة للاستخدام في التعلم الآلي. يقوم باستخراج أحداث
الـ Motor Imagery من التعليقات (annotations)، ثم يقسم الإشارة
المستمرة إلى نوافذ زمنية ثابتة الطول، ويعطي كل مقطع تسمية رقمية
تمثل نوع الحركة المتخيلة.

يعمل هذا الكلاس بعد تحميل البيانات الخام مباشرة، وقبل مرحلة
استخراج الميزات (CSP). كما يضمن توحيد طول الـ epochs بين جميع
التسجيلات، ويُنتج مصفوفات البيانات النهائية (X, y) التي تُستخدم
في تدريب وتقييم نظام الـ BCI.
"""


import numpy as np
import mne


class EpochBuilder:
    """
    Subject-specific multi-class epoch builder
    """

    CLASS_MAP = {
        'T1': 0,  # LEFT  -> Open
        'T2': 1,  # RIGHT -> Close
        'T3': 2,  # FEET  -> Rotate
        'T4': 3   # TONGUE -> Stop
    }

    def __init__(self, tmin=0.0, tmax=3.0):
        self.tmin = tmin
        self.tmax = tmax
        self.target_samples = None

    def build(self, raws):
        X_all, y_all = [], []

        for i, raw in enumerate(raws):
            print(f"🧠 Building epochs from recording {i+1}/{len(raws)}")

            events, event_id = mne.events_from_annotations(raw, verbose=False)
            if len(events) == 0:
                continue

            rev = {v: k for k, v in event_id.items()}

            valid_events = [
                e for e in events
                if rev.get(e[2]) in self.CLASS_MAP
            ]

            if not valid_events:
                continue

            epochs = mne.Epochs(
                raw,
                np.array(valid_events),
                event_id={k: event_id[k] for k in self.CLASS_MAP if k in event_id},
                tmin=self.tmin,
                tmax=self.tmax,
                preload=True,
                baseline=None,
                verbose=False
            )

            X = epochs.get_data().astype(np.float32)
            labels = epochs.events[:, -1]

            y = np.array(
                [self.CLASS_MAP[rev[l]] for l in labels],
                dtype=np.int64
            )

            if self.target_samples is None:
                self.target_samples = X.shape[2]
                print(f"📏 Epoch length = {self.target_samples} samples")

            keep = [i for i in range(X.shape[0]) if X[i].shape[1] == self.target_samples]

            if not keep:
                continue

            X_all.append(X[keep])
            y_all.append(y[keep])

        X_final = np.concatenate(X_all, axis=0)
        y_final = np.concatenate(y_all, axis=0)

        print("✅ Epoch building completed")
        print("📊 X:", X_final.shape)
        print("📊 y:", y_final.shape)

        return X_final, y_final
