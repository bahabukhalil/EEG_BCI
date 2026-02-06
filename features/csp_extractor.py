"""
This class is responsible for extracting discriminative features
from EEG epochs using the Common Spatial Patterns (CSP) algorithm.
It learns spatial filters during training that maximize variance
differences between motor imagery classes, and then transforms EEG
epochs into compact feature vectors suitable for classification.

The CSPFeatureExtractor operates after epoch building and before
machine learning classification. It is trained once during the
offline training phase and reused during real-time inference
without retraining.

-------------------------
Arabic Explanation:
-------------------------
هذا الكلاس مسؤول عن استخراج الميزات (features) من مقاطع الـ EEG
باستخدام خوارزمية Common Spatial Patterns (CSP). يقوم بتعلّم
مرشحات مكانية أثناء التدريب تعمل على تعظيم الفروقات بين
كلاسات الـ Motor Imagery، ثم يحوّل إشارات الـ EEG إلى متجهات
ميزات صغيرة ومناسبة للتصنيف.

يعمل هذا الكلاس بعد مرحلة بناء الـ epochs وقبل مرحلة التصنيف
بالتعلم الآلي. يتم تدريبه مرة واحدة في مرحلة التدريب offline،
ويُعاد استخدامه لاحقًا في الـ real-time inference بدون أي إعادة
تدريب.
"""

from mne.decoding import CSP


class CSPFeatureExtractor:
    """
    CSP feature extractor with controlled training size
    to avoid memory overflow.
    """

    def __init__(self, n_components=4):
        self.n_components = n_components
        self.csp = CSP(
            n_components=self.n_components,
            reg=None,
            log=True,
            norm_trace=False
        )

    def fit(self, X, y):
        """
        Train CSP on a subset of epochs.
        """
        self.csp.fit(X, y)

    def transform(self, X):
        """
        Apply trained CSP to EEG data.
        """
        return self.csp.transform(X)

    def get_model(self):
        return self.csp
