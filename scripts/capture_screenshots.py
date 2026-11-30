"""Capture the README / docs screenshots of the running Streamlit app with Playwright.

Usage (from the repo root):
    streamlit run apps/app.py --server.port 8501 &
    python scripts/capture_screenshots.py --upload-dir <dir with images to upload>

Set PLAYWRIGHT_CHROMIUM to use a pre-installed Chromium binary. The script also walks the
main user flows (switching tabs, uploading files, training a model and activating it), so
it doubles as a visual end-to-end check; the temporary model it trains is deleted at the end.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path("docs/assets")


def wait_idle(page, marker: str | None = None, timeout=600_000):
    """Wait until ``marker`` is visible and Streamlit's "Running..." indicator is gone."""
    page.wait_for_selector('[data-testid="stApp"]', timeout=timeout)
    if marker:
        page.get_by_text(marker, exact=False).first.wait_for(state="visible", timeout=timeout)
    page.wait_for_timeout(800)
    page.wait_for_function(
        "() => !document.body.innerText.includes('Running...') && !document.body.innerText.includes('RUNNING')",
        timeout=timeout,
    )
    page.wait_for_timeout(1200)


def full_shot(page, path, width, max_height=7000):
    """Streamlit scrolls inside its own container, so ``full_page=True`` is not enough:
    grow the viewport to the content height, take the shot, restore the viewport."""
    h = page.evaluate(
        """() => { const el = document.querySelector('[data-testid="stMain"]');
                   const inner = el && el.firstElementChild;
                   return Math.max(el ? el.scrollHeight : 0, inner ? inner.scrollHeight : 0,
                                   document.body.scrollHeight); }"""
    )
    page.set_viewport_size({"width": width, "height": min(int(h) + 40, max_height)})
    page.wait_for_timeout(1200)
    page.screenshot(path=path)
    page.set_viewport_size({"width": width, "height": 900})
    page.wait_for_timeout(400)


def tab(page, name):
    page.get_by_role("tab", name=name).click(force=True)  # Streamlit's tab highlight overlays the button
    wait_idle(page)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--upload-dir", type=Path, required=True)
    ap.add_argument("--train-name", default="screenshot-demo")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    url = args.url.rstrip("/")
    exe = os.environ.get("PLAYWRIGHT_CHROMIUM")
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()

        # ── desktop ─────────────────────────────────────────────────────────
        page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=2)
        page.goto(url + "/")  # the default page is served at the root URL
        wait_idle(page, "Descargar resultados")
        page.screenshot(path=OUT / "ui_predict_summary.png")
        tab(page, "Espacio de características")
        full_shot(page, OUT / "ui_predict_map.png", 1440)

        page.get_by_text("Mis imágenes").click()
        wait_idle(page, "Imágenes a clasificar")
        page.locator('[data-testid="stFileUploaderDropzoneInput"]').set_input_files(
            [str(f) for f in sorted(args.upload_dir.glob("*"))]
        )
        wait_idle(page, "Descargar resultados")
        tab(page, "Detalle por imagen")
        full_shot(page, OUT / "ui_predict_ood_detail.png", 1440)

        page.goto(url + "/modelo")
        wait_idle(page, "Integridad verificada")
        full_shot(page, OUT / "ui_model.png", 1440)
        tab(page, "Robustez y experimentos")
        full_shot(page, OUT / "ui_model_experiments.png", 1440)

        page.goto(url + "/entrenar")
        wait_idle(page, "1 · Datos")
        box = page.get_by_label("Nombre del modelo")
        box.fill(args.train_name)
        box.press("Enter")
        wait_idle(page, "Destino:")
        page.get_by_role("button", name="Entrenar modelo").click()
        wait_idle(page, "Resultado del último entrenamiento")
        full_shot(page, OUT / "ui_train_results.png", 1440)
        page.get_by_role("button", name="Usar este modelo").click()  # flow check: activates and opens the predictor
        wait_idle(page, "Descargar resultados")
        page.close()

        # ── phone ───────────────────────────────────────────────────────────
        page = browser.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=2)
        page.goto(url + "/")
        wait_idle(page, "Descargar resultados")
        full_shot(page, OUT / "ui_mobile_predict.png", 390)
        browser.close()
    shutil.rmtree(Path("models") / args.train_name, ignore_errors=True)
    shutil.rmtree(Path("reports") / args.train_name, ignore_errors=True)


if __name__ == "__main__":
    main()
