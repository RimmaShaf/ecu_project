import subprocess
import time
import sys
import os

from playwright.sync_api import sync_playwright


def run_visual_test() -> None:
    # Change to project root so app.py and model paths resolve correctly
    os.chdir("/workspaces/ecu_project")

    app_process = subprocess.Popen(
        ["/workspaces/ecu_project/.venv/bin/streamlit", "run", "app.py",
         "--server.headless", "true", "--server.port", "8501"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    # Give Streamlit time to boot
    time.sleep(6)

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.goto("http://localhost:8501", timeout=30000)
            page.wait_for_load_state("networkidle", timeout=30000)

            # Baseline screenshot
            page.screenshot(path="screenshot_initial.png", full_page=True)
            print("Baseline screenshot saved.")

            # Interact with first slider
            slider = page.locator('input[type="range"]').first
            slider.focus()
            for _ in range(10):
                slider.press("ArrowRight")

            page.wait_for_timeout(2000)
            page.screenshot(path="screenshot_after_interaction.png", full_page=True)
            print("Post-interaction screenshot saved.")

            # Assert prediction metric is present
            metric = page.locator('[data-testid="metric-container"]')
            assert metric.count() > 0, "Prediction metric not found — possible app crash"

            print("PASS: prediction metric present after slider interaction")
            browser.close()
    finally:
        app_process.terminate()
        app_process.wait(timeout=10)
        print("App subprocess terminated cleanly.")


if __name__ == "__main__":
    run_visual_test()
