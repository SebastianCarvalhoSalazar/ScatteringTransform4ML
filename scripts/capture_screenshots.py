"""Capture README screenshots of the running Streamlit apps with Playwright.

Usage (from the repo root, with both apps running):
    streamlit run apps/predict_app.py --server.port 8501 --server.headless true &
    streamlit run apps/train_app.py   --server.port 8502 --server.headless true &
    python scripts/capture_screenshots.py --upload-dir <dir with images to upload>
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path("docs/assets")


def wait_idle(page, marker: str | None = None, timeout=300_000):
    """Wait until the app rendered ``marker`` and Streamlit's "Running..." indicator is gone."""
    page.wait_for_selector('[data-testid="stApp"]', timeout=timeout)
    if marker:
        page.wait_for_selector(f"text={marker}", timeout=timeout)
    page.wait_for_timeout(1000)
    page.wait_for_function(
        "() => !document.body.innerText.includes('Running...') && !document.body.innerText.includes('RUNNING')",
        timeout=timeout,
    )
    page.wait_for_timeout(1500)


def full_shot(page, path, width=1440, max_height=7000):
    """Streamlit scrolls inside its own container, so ``full_page=True`` is not enough:
    grow the viewport to the content height, take the shot, restore the viewport."""
    h = page.evaluate(
        """() => { const el = document.querySelector('[data-testid="stMain"]')
                   || document.querySelector('section.main');
                   const inner = el && el.firstElementChild;
                   return Math.max(el ? el.scrollHeight : 0, inner ? inner.scrollHeight : 0,
                                   document.body.scrollHeight); }"""
    )
    page.set_viewport_size({"width": width, "height": min(int(h) + 40, max_height)})
    page.wait_for_timeout(1500)
    page.screenshot(path=path)
    page.set_viewport_size({"width": width, "height": 900})
    page.wait_for_timeout(500)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predict-url", default="http://localhost:8501")
    ap.add_argument("--train-url", default="http://localhost:8502")
    ap.add_argument("--upload-dir", type=Path, required=True)
    ap.add_argument("--train-name", default="screenshot-demo")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        # PLAYWRIGHT_CHROMIUM lets you point to a pre-installed browser binary
        exe = os.environ.get("PLAYWRIGHT_CHROMIUM")
        browser = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
        ctx = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=2)
        page = ctx.new_page()

        # 1. prediction app with held-out test samples
        page.goto(args.predict_url)
        wait_idle(page, "Mapa PCA")
        page.screenshot(path=OUT / "predict_app_overview.png")
        full_shot(page, OUT / "predict_app_full.png")

        # 2. uploads: an in-domain image and an image from another texture dataset
        page.get_by_text("Usar ejemplos del split de test").click()
        wait_idle(page, "Sube imágenes desde la barra lateral")
        files = sorted(args.upload_dir.glob("*"))
        page.locator('[data-testid="stFileUploaderDropzoneInput"]').set_input_files([str(f) for f in files])
        wait_idle(page, "Mapa PCA")
        full_shot(page, OUT / "predict_app_upload_ood.png")

        # 3. training app: train a small model and show the metrics
        page.goto(args.train_url)
        wait_idle(page, "Configuración efectiva")
        page.screenshot(path=OUT / "train_app_config.png")
        name_box = page.get_by_label("Nombre del modelo (models/<nombre>)")
        name_box.fill(args.train_name)
        name_box.press("Enter")
        wait_idle(page)
        page.get_by_role("button", name="🚀 Entrenar").click()
        page.wait_for_selector("text=Modelo guardado", timeout=900_000)
        wait_idle(page)
        full_shot(page, OUT / "train_app_results.png")
        browser.close()
    shutil.rmtree(Path("models") / args.train_name, ignore_errors=True)
    shutil.rmtree(Path("reports") / args.train_name, ignore_errors=True)


if __name__ == "__main__":
    main()
