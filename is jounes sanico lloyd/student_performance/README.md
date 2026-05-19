# Student Performance — Minimal Project

This small project downloads the UCI Student Performance dataset, runs a simple preprocessing pipeline, trains a Random Forest to predict final grade `G3`, and saves the model.

Files created:

- `data_download.py` — downloads and extracts the dataset into `data/`.
- `eda_and_train.py` — loads data, preprocesses, trains a RandomForest, prints metrics, and saves the model to `models/`.
- `requirements.txt` — Python dependencies.

Quick start (Windows PowerShell):

```powershell
python -m pip install -r "student_performance/requirements.txt"
python "student_performance/data_download.py"
python "student_performance/eda_and_train.py"
```

Notes:
- The downloader gets the files `student-mat.csv` and `student-por.csv` into `data/`.
- The training script uses `student-mat.csv` by default.
- If you want classification (pass/fail), convert `G3` to a binary label and use a classifier.
