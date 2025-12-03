# Heart Disease KNN (artifact-only)

This repository contains serialized inference artifacts for a KNN classifier predicting heart disease.

Contents
- `main34.py/` (data folder containing pickles):
  - `KNN_HEART.pkl` — trained KNN model (scikit-learn)
  - `scaler.pkl` — preprocessing scaler
  - `columns.pkl` — list of expected feature column names
- `app.py` — Streamlit UI (loads the pickles and serves a web form)
- `test_model.py` — small test that loads pickles and runs a zeroed prediction
- `requirements.txt` — runtime packages (recommended)
- `.github/copilot-instructions.md` — instructions for AI agents (added)

Quick local verification (no Streamlit required)
1. Use any Python that has `joblib` and `numpy` installed (Anaconda recommended):

```powershell
python test_model.py
```

Run the Streamlit app (if you have Streamlit installed in the Python environment you want to use):

```powershell
python -m streamlit run .\app.py
```

If activation of a virtual environment is needed (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r .\requirements.txt
python -m streamlit run .\app.py
```

Notes
- The `main34.py` path here is a folder that contains the pickle artifacts — do not treat it as a Python module.
- Pickles may be Python / scikit-learn version dependent. If you see errors loading pickles, ask for the original training environment details (Python and scikit-learn versions).
- If you plan to publish the repo and the pickle files are large, consider using Git LFS or removing large binary artifacts and hosting them as releases/artifacts.

If you want, I can (a) initialize a Git repo locally and show the exact push commands, (b) create a GitHub repo using the `gh` CLI, or (c) prepare a small release containing the pickles. Tell me which you prefer.
