"""
Task 5: Autonomous visual agent loop.
Launches the Streamlit app as a subprocess, navigates with Playwright,
captures screenshots before and after slider interaction, and asserts
the prediction metric element is present.
"""
import subprocess
import time

from playwright.sync_api import sync_playwright

APP_URL = "http://localhost:8501"
BOOT_WAIT_SECONDS = 8


def run_visual_test() -> None:
    # Start Streamlit in headless server mode
    app_process = subprocess.Popen(
        [".venv/bin/streamlit", "run", "app.py", "--server.headless", "true"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    # Give Streamlit time to boot before navigating
    time.sleep(BOOT_WAIT_SECONDS)

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1280, "height": 900})

            page.goto(APP_URL)
            page.wait_for_load_state("networkidle")

            # Streamlit renders widgets via WebSocket after networkidle — wait for the
            # slider component to appear before capturing the baseline
            page.wait_for_selector('[data-testid="stSlider"]', timeout=15000)

            # Baseline screenshot — captures initial app state
            page.screenshot(path="screenshot_initial.png", full_page=True)
            print("Saved: screenshot_initial.png")

            # Streamlit uses a div[role="slider"] (tabindex=0), not input[type="range"].
            # Focus it and send ArrowRight keypresses to move the value.
            slider_thumb = page.locator('div[role="slider"]').first
            slider_thumb.focus()
            for _ in range(10):
                slider_thumb.press("ArrowRight")

            # Wait for Streamlit to re-render the prediction metric
            page.wait_for_timeout(1500)
            page.screenshot(path="screenshot_after_interaction.png", full_page=True)
            print("Saved: screenshot_after_interaction.png")

            # Assert the metric element is present (data-testid in this Streamlit version)
            metric = page.locator('[data-testid="stMetric"]')
            assert metric.count() > 0, "Prediction metric not found — possible app crash"
            print("PASS: prediction metric present after slider interaction")

            browser.close()

    finally:
        # Always terminate the subprocess — no orphaned streamlit processes
        app_process.terminate()
        app_process.wait()
        print("App subprocess terminated cleanly.")


if __name__ == "__main__":
    run_visual_test()
