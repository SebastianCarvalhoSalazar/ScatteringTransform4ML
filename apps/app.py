"""WST4ML front-end (multipage Streamlit app).

Run from the repository root:  streamlit run apps/app.py
"""

from wst4ml.ui import run_app

run_app(__file__, default="predict")
