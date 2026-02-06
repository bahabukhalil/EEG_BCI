#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
سكريبت شامل يشغل جميع الخطوات مع handling صحيح للـ UTF-8
"""

import os
import sys
import subprocess
import time
from datetime import datetime

# Fix encoding
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

os.chdir(r'C:\Users\port\.vscode\EEG_BCI')

STEPS = [
    ("Step 1/5: Building Dataset", "python preprocessing/build_dataset.py"),
    ("Step 2/5: Training Model", "python main_train.py"),
    ("Step 3/5: Evaluating Model", "python realtime/evaluate_full_dataset.py"),
    ("Step 4/5: Real-time Simulation", "python realtime/realtime_simulation.py"),
    ("Step 5/5: Creating Visualizations", "python create_visualizations.py"),
]

os.makedirs('logs', exist_ok=True)
os.makedirs('plots', exist_ok=True)

log_file = f'logs/pipeline_run_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'

def log_write(msg):
    print(msg)
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')

log_write("\n" + "="*100)
log_write("Running Complete EEG BCI Pipeline with Visualizations")
log_write("="*100 + "\n")

results = []

for step_name, command in STEPS:
    log_write(f"\n{step_name}")
    log_write(f"Command: {command}")
    log_write(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log_write("-" * 100 + "\n")
    
    start = time.time()
    try:
        result = subprocess.run(command, shell=True, capture_output=False, timeout=300)
        elapsed = time.time() - start
        success = result.returncode == 0
        results.append((step_name, success, elapsed))
        
        status = "OK" if success else "FAILED"
        log_write(f"\n{status} - Duration: {elapsed:.2f}s\n")
    except Exception as e:
        elapsed = time.time() - start
        log_write(f"\nERROR: {str(e)} - Duration: {elapsed:.2f}s\n")
        results.append((step_name, False, elapsed))

log_write("\n" + "="*100)
log_write("SUMMARY OF RESULTS")
log_write("="*100)

total = 0
for step_name, success, elapsed in results:
    status = "OK" if success else "FAILED"
    log_write(f"{status} {step_name:50s} - {elapsed:7.2f}s")
    if success:
        total += 1

log_write("\n" + "="*100)
log_write(f"Success Rate: {total}/{len(STEPS)} steps completed")
log_write(f"Log file: {log_file}")
log_write("Visualizations saved in: plots/")
log_write("="*100 + "\n")

print(f"\nLog saved to: {log_file}")
