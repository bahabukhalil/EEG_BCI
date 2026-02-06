"""
This class is responsible for applying signal-level preprocessing
to raw EEG recordings. It handles frequency filtering, artifact
removal, and signal conditioning to prepare raw EEG data for epoch
building and feature extraction. 

The EEGPreprocessor operates after raw data loading (PhysioNetLoader)
and before epoching. It applies standard motor imagery preprocessing:
- Bandpass filtering (8-30 Hz for motor imagery)
- Notch filtering (50 Hz to remove power line noise)
- High-pass filtering (0.5 Hz to remove DC drift)

All preprocessing is applied subject-to-subject without cross-subject
contamination, ensuring data independence.

-------------------------
Arabic Explanation:
-------------------------
هذا الكلاس مسؤول عن تطبيق المعالجة المسبقة على مستوى الإشارة
للبيانات الخام من الـ EEG. يقوم بفلترة التردد، إزالة التشويهات،
وتنظيف الإشارة لتحضيرها للخطوات اللاحقة (بناء الـ epochs واستخراج
الميزات).

يعمل هذا الكلاس بعد تحميل البيانات الخام مباشرة، وقبل مرحلة بناء
الـ epochs. يطبق معالجة معيارية لـ Motor Imagery:
- فلترة bandpass (8-30 Hz للـ motor imagery)
- فلترة notch (50 Hz لإزالة التشويش الكهربائي)
- فلترة high-pass (0.5 Hz لإزالة الانجراف DC)

يتم تطبيق كل المعالجة على كل مستخدم بشكل مستقل، مما يضمن
عدم تلوث البيانات بين المستخدمين المختلفين.
"""

import mne


class EEGPreprocessor:
    """
    Applies standard EEG preprocessing to raw recordings.
    Handles bandpass, notch, and high-pass filtering.
    """

    def __init__(
        self,
        l_freq=0.5,      # High-pass cutoff (Hz)
        h_freq=30.0,     # Low-pass cutoff (Hz)
        notch_freq=50.0  # Notch filter frequency (Hz)
    ):
        """
        Parameters
        ----------
        l_freq : float
            High-pass filter cutoff frequency (Hz).
            Default: 0.5 Hz to remove DC drift.

        h_freq : float
            Low-pass filter cutoff frequency (Hz).
            Default: 30 Hz for motor imagery.

        notch_freq : float
            Notch filter frequency to remove power line noise (Hz).
            Default: 50 Hz (EU/Asia standard).
        """
        self.l_freq = l_freq
        self.h_freq = h_freq
        self.notch_freq = notch_freq

    def process(self, raws):
        """
        Apply preprocessing to a list of raw EEG recordings.

        Parameters
        ----------
        raws : list of mne.io.Raw
            List of raw EEG objects to be preprocessed.

        Returns
        -------
        processed_raws : list of mne.io.Raw
            List of preprocessed raw EEG objects.
        """
        processed_raws = []

        for i, raw in enumerate(raws):
            print(f"🔧 Preprocessing recording {i+1}/{len(raws)}")

            # Apply high-pass filter to remove DC drift
            raw.filter(
                l_freq=self.l_freq,
                h_freq=None,
                verbose=False,
                picks='eeg'
            )

            # Apply low-pass filter for motor imagery band
            raw.filter(
                l_freq=None,
                h_freq=self.h_freq,
                verbose=False,
                picks='eeg'
            )

            # Apply notch filter to remove power line noise (50 Hz or 60 Hz)
            raw.notch_filter(
                freqs=self.notch_freq,
                verbose=False,
                picks='eeg'
            )

            processed_raws.append(raw)

        print(f"✅ Preprocessing complete: {len(processed_raws)} recordings processed")
        return processed_raws

    def __repr__(self):
        return (
            f"EEGPreprocessor("
            f"l_freq={self.l_freq}, "
            f"h_freq={self.h_freq}, "
            f"notch_freq={self.notch_freq})"
        )
