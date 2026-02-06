# preprocessing/physionet_loader.py

"""
This class handles loading raw EEG recordings from the PhysioNet
EEG Motor Movement/Imagery dataset. It is responsible only for
reading EDF files and returning MNE Raw objects, without applying
any preprocessing or signal modification. This class represents
the first step in the BCI pipeline, where raw EEG data is accessed
before any filtering, epoching, or feature extraction.
هذا الكلاس مسؤول عن تحميل إشارات الـ EEG الخام فقط من قاعدة بيانات
PhysioNet الخاصة بالـ Motor Imagery.

وظيفته:

قراءة ملفات الـ EDF

تحميل الإشارة كاملة كما هي

إرجاعها على شكل Raw objects من مكتبة MNE

هذا الكلاس لا يعمل أي preprocessing (لا فلترة، لا تقسيم، لا تنظيف)،
وهو يمثل أول خطوة في الـ BCI pipeline، حيث يتم جلب البيانات الخام قبل
أي معالجة أو تحليل لاحق.
"""

import os
import mne


class PhysioNetLoader:
    """
    Loads raw EEG data from the PhysioNet EEG Motor Movement/Imagery dataset.
    This class is responsible ONLY for loading data, without any preprocessing.
    """

    def __init__(self, data_path, subjects=None, runs=None):
        """
        Parameters
        ----------
        data_path : str
            Path to PhysioNet dataset directory.
        subjects : list or None
            List of subject IDs (e.g., [1, 2, 3]).
            If None, load all available subjects.
        runs : list or None
            List of run numbers corresponding to motor imagery tasks.
            If None, default motor imagery runs will be used.
        """
        self.data_path = data_path
        self.subjects = subjects
        self.runs = runs or [3, 4, 6, 8, 10, 12]  # Standard MI runs

    def load_all(self):
        """
        Loads all specified subjects and runs.

        Returns
        -------
        raws : list of mne.io.Raw
            List of loaded Raw EEG objects.
        """
        raws = []

        if self.subjects is None:
            self.subjects = self._discover_subjects()

        for subject in self.subjects:
            for run in self.runs:
                try:
                    raw = self._load_single_run(subject, run)
                    raws.append(raw)
                except Exception as e:
                    print(f"⚠️ Skipping Subject {subject}, Run {run}: {e}")

        print(f"✅ Loaded {len(raws)} raw EEG recordings")
        return raws

    def _discover_subjects(self):
        """
        Automatically discover available subjects in dataset directory.
        """
        subjects = []
        for name in os.listdir(self.data_path):
            if name.startswith("S") and name[1:].isdigit():
                subjects.append(int(name[1:]))
        subjects.sort()
        return subjects

    def _load_single_run(self, subject, run):
        """
        Loads a single EDF file for a given subject and run.
        """
        subject_str = f"S{subject:03d}"
        file_name = f"{subject_str}R{run:02d}.edf"
        file_path = os.path.join(self.data_path, subject_str, file_name)

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        raw = mne.io.read_raw_edf(file_path, preload=True, verbose=False)
        return raw
