#!/usr/bin/env python
"""
سكريبت شامل لتشغيل المشروع بالكامل بشكل تسلسلي:
1. بناء البيانات (Build Dataset)
2. تدريب النموذج (Training)
3. تقييم النموذج (Evaluation)
4. محاكاة الاستدلال بالوقت الحقيقي (Real-time Simulation)
"""

import sys
import os
import subprocess
import time
from datetime import datetime

os.chdir('C:\\Users\\port\\.vscode\\EEG_BCI')

STEPS = [
    ("بناء البيانات", "python preprocessing/build_dataset.py"),
    ("تدريب النموذج", "python main_train.py"),
    ("تقييم النموذج", "python realtime/evaluate_full_dataset.py"),
    ("محاكاة الاستدلال بالوقت الحقيقي", "python realtime/realtime_simulation.py"),
]

print("=" * 80)
print("🚀 تشغيل Pipeline المشروع الكامل")
print("=" * 80)
print()

results = []

for i, (step_name, command) in enumerate(STEPS, 1):
    print(f"\n{'='*80}")
    print(f"⏳ الخطوة {i}/{len(STEPS)}: {step_name}")
    print(f"{'='*80}")
    print(f"🔧 الأمر: {command}")
    print(f"⏰ الوقت: {datetime.now().strftime('%H:%M:%S')}")
    print(f"{'='*80}\n")
    
    start_time = time.time()
    
    try:
        result = subprocess.run(command, shell=True, capture_output=False)
        elapsed = time.time() - start_time
        
        if result.returncode == 0:
            status = "✅ نجح"
            results.append((step_name, True, elapsed))
        else:
            status = "❌ فشل"
            results.append((step_name, False, elapsed))
        
        print(f"\n{status} - المدة الزمنية: {elapsed:.2f} ثانية")
    
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"❌ خطأ: {e}")
        print(f"المدة الزمنية: {elapsed:.2f} ثانية")
        results.append((step_name, False, elapsed))
    
    print()

# ملخص النتائج
print("\n" + "=" * 80)
print("📊 ملخص النتائج")
print("=" * 80)

total_time = sum(r[2] for r in results)

for step_name, success, elapsed in results:
    status_icon = "✅" if success else "❌"
    print(f"{status_icon} {step_name:30s} - {elapsed:7.2f} ثانية")

print(f"\n⏱️  الوقت الإجمالي: {total_time:.2f} ثانية ({total_time/60:.2f} دقيقة)")
print(f"{'='*80}\n")

all_success = all(r[1] for r in results)
if all_success:
    print("🎉 تم تشغيل جميع الخطوات بنجاح!")
else:
    print("⚠️  بعض الخطوات فشلت. انظر للأعلى للتفاصيل.")

print()
