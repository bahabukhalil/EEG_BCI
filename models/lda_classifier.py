"""
This class implements a Linear Discriminant Analysis (LDA) classifier
used to decode motor imagery intentions from CSP feature vectors.
It is responsible for training the classification model, performing
predictions on unseen data, and evaluating classification performance
using accuracy and confusion matrix metrics.

The LDAClassifier operates after feature extraction (CSP) and serves
as the final decision-making component in the machine learning stage
of the BCI pipeline. The trained model is saved and later reused
during real-time inference without retraining.

-------------------------
Arabic Explanation:
-------------------------
هذا الكلاس مسؤول عن تنفيذ مصنّف Linear Discriminant Analysis (LDA)
لفك ترميز نوايا المستخدم اعتمادًا على ميزات CSP المستخرجة من
إشارات الـ EEG. يقوم بتدريب نموذج التصنيف، تنفيذ التنبؤ على
بيانات جديدة، وتقييم الأداء باستخدام الدقة (accuracy) ومصفوفة
الالتباس (confusion matrix).

يعمل هذا الكلاس بعد مرحلة استخراج الميزات (CSP)، ويُعتبر آخر
مكوّن في مرحلة التعلم الآلي ضمن نظام الـ BCI. يتم حفظ النموذج
المدرَّب وإعادة استخدامه لاحقًا أثناء التشغيل بالوقت الحقيقي
(real-time inference) بدون أي إعادة تدريب.
"""

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, confusion_matrix


class LDAClassifier:
    """
    Multi-class LDA classifier for EEG CSP features.
    """

    def __init__(self):
        self.model = LinearDiscriminantAnalysis()

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X):
        return self.model.predict(X)

    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        return acc, cm

    def get_model(self):
        return self.model
