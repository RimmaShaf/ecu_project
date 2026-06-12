"""
visual_agent_test.py — Task 5 Playwright visual QA for the Streamlit bushfire app.

Steps:
1. Launch the Streamlit app as a subprocess (port 8501)
2. Navigate to http://localhost:8501 headlessly
3. Wait for Streamlit to finish running the app script (data-test-script-state=notRunning)
4. Take a baseline screenshot -> screenshot_initial.png
5. Find the first Streamlit slider (role=slider div), focus it, press ArrowRight 10 times
6. Wait 1500ms for prediction to update
7. Take a post-interaction screenshot -> screenshot_after_interaction.png
8. Assert [data-testid="metric-container"] is present and count > 0
9. Print "PASS: prediction metric present after slider interaction"
10. Terminate the subprocess cleanly

Note on slider DOM: Streamlit >= 1.30 renders sliders as <div role="slider"> elements,
NOT as <input type="range"> inputs. The correct locator is [data-testid="stSlider"] [role="slider"].
"""

import os
import subprocess
import time
from playwright.sync_api import sync_playwright

# Build a clean environment for the Streamlit subprocess.
# Strip PYTHONPATH so the app process uses the system Python's Linux-native
# site-packages rather than any macOS-compiled packages from the transplanted venv.
clean_env = os.environ.copy()
clean_env.pop("PYTHONPATH", None)

app_process = subprocess.Popen(
    [
        "python3.11", "-m", "streamlit", "run", "app.py",
        "--server.headless", "true",
        "--server.port", "8501",
    ],
    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    cwd="/workspaces/ecu_project",
    env=clean_env,
)
time.sleep(8)  # wait for Streamlit server to bind the port

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    page.goto("http://localhost:8501")

    # Wait for Streamlit to finish running the app script.
    # data-test-script-state: initial -> running -> notRunning (fully rendered)
    page.wait_for_selector(
        '[data-testid="stApp"][data-test-script-state="notRunning"]',
        timeout=120000,
    )

    # Extra settle time for Plotly map tiles and lazy assets
    page.wait_for_timeout(2000)

    page.screenshot(path="screenshot_initial.png", full_page=True)
    print("Baseline screenshot captured: screenshot_initial.png")

    # Streamlit >= 1.30 renders sliders as <div role="slider">, NOT <input type="range">.
    # Target the first slider thumb inside the stSlider widget in the sidebar.
    slider = page.locator('[data-testid="stSlider"] [role="slider"]').first
    slider.wait_for(state="visible", timeout=30000)
    slider.focus()
    for _ in range(10):
        slider.press("ArrowRight")

    # Wait for Streamlit to rerun and settle after slider interaction
    page.wait_for_timeout(1500)

    page.screenshot(path="screenshot_after_interaction.png", full_page=True)
    print("Post-interaction screenshot captured: screenshot_after_interaction.png")

    # Streamlit 1.58 uses data-testid="stMetric"; older versions used "metric-container".
    # Try both selectors for maximum compatibility.
    metric = page.locator('[data-testid="stMetric"], [data-testid="metric-container"]')
    assert metric.count() > 0, "Prediction metric not found — possible app crash"
    print("PASS: prediction metric present after slider interaction")
    browser.close()

app_process.terminate()
stdout, stderr = app_process.communicate(timeout=5)
print("App subprocess terminated cleanly.")

# Print any warnings or errors from the app for diagnostic purposes
stderr_text = stderr.decode("utf-8", errors="replace")
if stderr_text.strip():
    print("\n=== App STDERR ===")
    print(stderr_text)
