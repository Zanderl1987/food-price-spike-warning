import json
import urllib.request

from spikewarn.dashboard.serve import serve
from spikewarn.progress import Progress


def test_server_serves_page_pointer_and_progress(tmp_path):
    Progress(tmp_path / "run7", {"x": 1})
    httpd = serve(tmp_path, port=0)
    try:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        page = urllib.request.urlopen(f"{base}/index.html").read().decode("utf-8")
        assert "Training monitor" in page and "chart.js@4.4.4" in page
        assert urllib.request.urlopen(f"{base}/latest.txt").read().decode().strip() == "run7"
        resp = urllib.request.urlopen(f"{base}/run7/progress.json")
        assert resp.headers["Cache-Control"] == "no-store"
        assert json.loads(resp.read())["config"] == {"x": 1}
    finally:
        httpd.shutdown()


def test_page_hides_test_results_until_done():
    from pathlib import Path
    import spikewarn.dashboard as d
    html = (Path(d.__file__).parent / "live.html").read_text(encoding="utf-8")
    assert 's.status === "done" && s.test' in html
