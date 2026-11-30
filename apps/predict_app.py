"""Entry point that opens the multipage app on the *Clasificar imágenes* page.

Kept for backwards compatibility:  streamlit run apps/predict_app.py
"""

from wst4ml.ui import run_app

run_app(__file__, default="predict")
