import json
import urllib.error
import urllib.request

from spikewarn.dashboard.serve import serve
from spikewarn.progress import Progress


def test_server_serves_page_pointer_and_progress(tmp_path):
    Progress(tmp_path / "run7", {"x": 1})
    httpd = serve(tmp_path, port=0)
    try:
        assert httpd.server_address[0] == "127.0.0.1"
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        page = urllib.request.urlopen(f"{base}/index.html").read().decode("utf-8")
        assert "Training monitor" in page and "chart.js@4.4.4" in page
        assert urllib.request.urlopen(f"{base}/latest.txt").read().decode().strip() == "run7"
        resp = urllib.request.urlopen(f"{base}/run7/progress.json")
        assert resp.headers["Cache-Control"] == "no-store"
        assert json.loads(resp.read())["config"] == {"x": 1}
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_page_hides_test_results_until_done():
    from pathlib import Path
    import spikewarn.dashboard as d
    html = (Path(d.__file__).parent / "live.html").read_text(encoding="utf-8")
    assert 's.status === "done" && s.test' in html


def test_path_traversal_blocked(tmp_path):
    """Verify that path traversal attacks don't expose files above runs_dir."""
    (tmp_path / "secret.txt").write_text("SECRET_DATA", encoding="utf-8")
    runs_dir = tmp_path / "runs"
    Progress(runs_dir / "run1", {"x": 1})
    httpd = serve(runs_dir, port=0)
    try:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        # Try direct path traversal: /../secret.txt
        try:
            resp = urllib.request.urlopen(f"{base}/../secret.txt")
            # If we got a 200, the body must not contain the secret
            body = resp.read().decode("utf-8", errors="ignore")
            assert "SECRET_DATA" not in body, "Path traversal leaked secret.txt"
        except urllib.error.HTTPError:
            # Expected: 404 or other error
            pass

        # Try URL-encoded path traversal: /%2e%2e/secret.txt
        try:
            resp = urllib.request.urlopen(f"{base}/%2e%2e/secret.txt")
            # If we got a 200, the body must not contain the secret
            body = resp.read().decode("utf-8", errors="ignore")
            assert "SECRET_DATA" not in body, "URL-encoded path traversal leaked secret.txt"
        except urllib.error.HTTPError:
            # Expected: 404 or other error
            pass
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_phone_width_responsive(tmp_path):
    """Verify page contains responsive grid CSS for phone widths."""
    from pathlib import Path
    import spikewarn.dashboard as d
    html = (Path(d.__file__).parent / "live.html").read_text(encoding="utf-8")
    assert "min(340px, 100%)" in html, "Missing responsive grid CSS"
    assert ".tablewrap" in html, "Missing tablewrap CSS"
    assert "overflow-x:auto" in html, "Missing horizontal scroll CSS"


def test_live_page_renders_paired_row():
    from pathlib import Path
    import spikewarn.dashboard as d
    html = (Path(d.__file__).parent / "live.html").read_text(encoding="utf-8")
    assert "s.test.paired" in html
