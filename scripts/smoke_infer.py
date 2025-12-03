#!/usr/bin/env python3
"""
Simple smoke inference script — no Streamlit.
Run: python scripts\smoke_infer.py
"""
import joblib as jl
import numpy as np
import os

base = os.path.dirname(os.path.dirname(__file__)) if __file__.endswith('smoke_infer.py') else '.'
# the artifacts live in the same folder as this repo root

MODEL = os.path.join(base, 'KNN_HEART.pkl')
SCALER = os.path.join(base, 'scaler.pkl')
COLS = os.path.join(base, 'columns.pkl')

print('Artifacts:')
print(' MODEL ->', MODEL)
print(' SCALER ->', SCALER)
print(' COLS  ->', COLS)

try:
    model = jl.load(MODEL)
    scaler = jl.load(SCALER)
    columns = jl.load(COLS)
    print('\n✓ Loaded artifacts successfully')
    
    sample = np.zeros((1, len(columns)))
    scaled = scaler.transform(sample)
    pred = model.predict(scaled)
    print('Prediction (on zero sample):', pred[0])

except FileNotFoundError as e:
    print('ERROR: file not found:', e)
except Exception as e:
    print('ERROR:', type(e).__name__, e)
