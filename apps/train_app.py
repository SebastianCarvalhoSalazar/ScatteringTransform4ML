"""Entry point that opens the multipage app on the *Entrenar modelo* page.

Kept for backwards compatibility:  streamlit run apps/train_app.py
"""

from wst4ml.ui import run_app

run_app(__file__, default="train")
