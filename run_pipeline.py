"""Rebuild everything from the raw CSV files:  python run_pipeline.py

Each step runs in its own process, so its memory is freed before the next one starts.
"""
import subprocess
import sys

STEPS = [("Prepare data", "src.prepare_data"), ("Train and tune", "src.train"),
         ("Evaluate on the test set", "src.evaluate"), ("Robustness checks", "src.robustness"),
         ("Demo examples for the app", "src.demo_examples")]

if __name__ == "__main__":
    for i, (title, module) in enumerate(STEPS, 1):
        print(f"\n===== {i}/{len(STEPS)} {title} =====", flush=True)
        subprocess.run([sys.executable, "-m", module], check=True)
