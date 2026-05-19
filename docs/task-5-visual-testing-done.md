# Task 5: Autonomous Visual Agent Loop - done

**File:** `visual_agent_test.py`  
**Branch:** `feat/visual-testing`  
**Depends on:** Tasks 3 & 4 (app must be launchable via `streamlit run app.py`)

---

## Why This Matters

Unit tests verify logic. Visual regression tests verify **what the user actually sees**. This task builds a self-running "agent" that launches the app in a headless browser, interacts with it programmatically, and captures screenshots — the same approach used in industry-grade frontend QA pipelines. It demonstrates that automated testing is not optional infrastructure; it's part of the development loop.

---

## Deliverables

- [ ] Script launches the Streamlit app as a subprocess
- [ ] Playwright navigates to `localhost:8501` headlessly
- [ ] Baseline screenshot saved as tests/screenshots/`screenshot_initial.png`
- [ ] Script programmatically adjusts a slider
- [ ] Post-interaction screenshot saved as tests/screenshots/`screenshot_after_interaction.png`
- [ ] Script asserts the prediction metric element is present and visible in both screenshots
- [ ] No Streamlit crash trace visible in either screenshot

---

## Setup (one-time)

```bash
source .venv/bin/activate
playwright install chromium
```

---

## Implementation Steps

### 1. Launch the App as a Subprocess

```python
import subprocess
import time

app_process = subprocess.Popen(
    ["streamlit", "run", "app.py", "--server.headless", "true"],
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
)
# Give Streamlit time to boot before navigating
time.sleep(4)
```

### 2. Navigate and Capture Baseline

```python
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    page.goto("http://localhost:8501")
    page.wait_for_load_state("networkidle")

    # Baseline screenshot
    page.screenshot(path="screenshot_initial.png", full_page=True)
```

### 3. Interact with a Slider

Playwright locates Streamlit sliders by their aria role. The slider thumb is draggable via keyboard events:

```python
    # Locate the first range slider (Elevation)
    slider = page.locator('input[type="range"]').first
    slider.focus()

    # Move slider to a new position using keyboard
    for _ in range(10):
        slider.press("ArrowRight")

    page.wait_for_timeout(1500)   # wait for prediction to update
    page.screenshot(path="screenshot_after_interaction.png", full_page=True)
```

### 4. Assert Prediction Element Exists

```python
    # Confirm the prediction metric is visible (no crash screen)
    metric = page.locator('[data-testid="metric-container"]')
    assert metric.count() > 0, "Prediction metric not found — possible app crash"

    print("PASS: prediction metric present after slider interaction")
    browser.close()
```

### 5. Teardown

```python
app_process.terminate()
app_process.wait()
print("App subprocess terminated cleanly.")
```

---

## Running the Test

```bash
source .venv/bin/activate
python visual_agent_test.py
```

Expected terminal output:
```
PASS: prediction metric present after slider interaction
App subprocess terminated cleanly.
```

Two PNG files appear in the project root for visual inspection.

---

## What Counts as a Failure

- `screenshot_initial.png` shows a Streamlit error traceback (red screen)
- `assertion error` — metric container not found after interaction
- `subprocess.TimeoutExpired` — app failed to start within the wait window
- `TimeoutError` from Playwright — page never reached `networkidle` state

---

## Acceptance Criteria

- [ ] Both screenshot files are generated and show the app UI (not an error page).
- [ ] The assertion passes — metric container is found in the post-interaction state.
- [ ] The subprocess is terminated cleanly at the end (no orphaned `streamlit` processes).
- [ ] Script is re-runnable — screenshots are overwritten, no leftover state.

---

## Streamlit + Playwright Gotchas (discovered during implementation)

- **No `input[type="range"]`** — this Streamlit version renders sliders as `div[role="slider"]` (focusable via `tabindex=0`). Interact with it directly using `.focus()` + `ArrowRight` keypresses.
- **`networkidle` isn't enough** — widgets arrive over WebSocket after the page shell loads. You must `wait_for_selector('[data-testid="stSlider"]')` before touching anything.
- **Metric testid is `stMetric`**, not `metric-container` — that's an older Streamlit API.

---

## Commit Message

```
feat(test): add playwright visual agent loop for E2E regression testing
```
