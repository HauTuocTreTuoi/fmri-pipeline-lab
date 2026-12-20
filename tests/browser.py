"""Exercise the ZIP preview and the real loopback interface with Chrome in CI."""
from pathlib import Path
import shutil
import threading
import sys
import time
import urllib.request
import urllib.error

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import LocalLab


def assert_fit(page):
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"), page.url


with sync_playwright() as pw, LocalLab() as server:
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    errors = []
    browser = pw.chromium.launch(executable_path=shutil.which("google-chrome"), headless=True)
    page = browser.new_page()
    page.set_default_timeout(8000)
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto((ROOT / "index.html").as_uri())
    page.get_by_text("Study overview").wait_for()
    for width in (375, 1366):
        page.set_viewport_size({"width":width, "height":850})
        page.locator('[data-v="226"]').first.click()
        page.get_by_text("8,236", exact=True).wait_for()
        assert_fit(page)
        for tab in ("guide", "experiment", "results", "compare", "overview"):
            page.locator(f'nav a[href="#{tab}"]').click()
            page.locator(f'nav a[href="#{tab}"][aria-current]').wait_for()
            assert_fit(page)
            if tab == "guide":
                page.get_by_text("Next step", exact=False).click()
            if tab == "experiment":
                assert page.locator("button[type=submit]").is_disabled()
    bad = urllib.request.Request(server.url + "/api/run", data=b"{}")
    try:
        urllib.request.urlopen(bad)
        raise AssertionError("missing origin accepted")
    except urllib.error.HTTPError as error:
        assert error.code == 403
    page.goto(server.url + "/#experiment")
    page.locator("select[name=mode]").select_option("demo")
    page.locator("select[name=selection]").select_option("off")
    page.locator("input[name=shuffle]").check()
    page.locator("input[name=repeats]").fill("2")
    page.locator("button[type=submit]").click()
    page.locator('#progress [data-act=load]').wait_for(timeout=180000)
    page.locator('#progress [data-act=load]').click()
    page.locator("#subject").select_option("1")
    page.locator("#repeat").select_option("1")
    page.locator("#branch").select_option("all")
    page.get_by_text("PDE coefficients", exact=True).wait_for()
    assert page.locator("svg.heat").count() == 2
    for width in (375, 1366):
        page.set_viewport_size({"width":width,"height":850})
        assert_fit(page)
    with page.expect_download() as download:
        page.locator('a[href$="/results.zip"]').click()
    assert not download.value.failure()
    import zipfile
    with zipfile.ZipFile(download.value.path()) as z:
        data = z.read("report.json")
    page.goto((ROOT / "index.html").as_uri() + "#compare")
    for letter in "AB":
        page.locator("#file"+letter).set_input_files(
            {"name": "report.json", "mimeType": "application/json", "buffer": data})
    page.locator('[data-act="files"]').click()
    page.get_by_text("Matching input and test-fold fingerprints.", exact=False).wait_for()
    page.get_by_text("0 / 80", exact=True).first.wait_for()
    assert not errors, errors
    print("Preview, navigation, local run, subject charts and export passed.")
    browser.close()
    server.stop()
    server.shutdown()
