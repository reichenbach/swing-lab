"""Validate the web routes/templates without running the pose model.

We seed the library with two swings (so progress renders), drop dummy media
files in the swing's out_dir, and exercise every route via Flask's test client.

    PYTHONPATH=. .venv/bin/python tests/test_web.py
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

from swing_lab import library
from swing_lab.web import create_app


def _report(player):
    return {
        "video": "x.mp4", "player": player,
        "view": "side", "detected_frac": 0.934, "smoothing": True,
        "metrics": {"contact_frame": 80, "contact_method": "hand-speed peak",
                    "attack_angle_deg": 6.0, "max_separation": -15.0,
                    "sequence_ok": 1, "bat_tracked": 0, "on_plane_ratio": None,
                    "bat_angle_at_contact_deg": None,
                    "hand_speed_peak_norm": 12.34, "head_drift_ratio": 0.071},
        "findings": [{"flaw": "Steep uppercut", "severity": "flag",
                      "confidence": "medium", "evidence": "attack 30deg",
                      "drill": "high tee"}],
        "coaching": "# Swing Report — Alex\n\nNice extension. Work the hips.",
    }


def test_web_routes():
    tmp = Path(tempfile.mkdtemp())
    db = str(tmp / "swings.db")
    out_dir = tmp / "swings" / "abc"
    out_dir.mkdir(parents=True)
    (out_dir / "metrics.png").write_bytes(b"\x89PNG\r\n\x1a\n")     # dummy
    (out_dir / "annotated.mp4").write_bytes(b"\x00\x00\x00\x18ftyp")  # dummy

    base = {"attack_angle_deg": 6.0, "max_separation": -10.0, "on_plane_ratio": 0.6,
            "head_drift_ratio": 0.7, "shoulder_tilt_deg": 20.0, "sequence_ok": 0}
    later = {"attack_angle_deg": 8.0, "max_separation": -18.0, "on_plane_ratio": 0.8,
             "head_drift_ratio": 0.4, "shoulder_tilt_deg": 10.0, "sequence_ok": 1}
    library.record("Alex", "a.mp4", base, db=db, created_at=1000)
    sid = library.record("Alex", "b.mp4", later, db=db, created_at=2000,
                         report=_report("Alex"), out_dir=str(out_dir))

    app = create_app(db=db, output_root=str(tmp))
    app.testing = True
    c = app.test_client()

    r = c.get("/")
    assert r.status_code == 200 and b"Alex" in r.data

    r = c.get(f"/swing/{sid}")
    assert r.status_code == 200
    assert b"Steep uppercut" in r.data and b"Coaching report" in r.data
    page = r.data.decode()
    assert "<td>smoothing</td><td>on</td>" in page
    assert "<td>athlete detected</td><td>93% of frames</td>" in page
    assert "<td>peak hand speed</td><td>12.3 sw/s</td>" in page
    assert "<td>head drift</td><td>0.07× shoulder width</td>" in page

    r = c.get("/player/Alex")
    assert r.status_code == 200 and b"Progress" in r.data

    r = c.get(f"/media/{sid}/metrics.png")
    assert r.status_code == 200 and r.data.startswith(b"\x89PNG")

    assert c.get("/swing/99999").status_code == 404
    assert c.get("/player/Nobody").status_code == 404

    # Upload validation (no real processing): missing fields -> redirect back.
    assert c.post("/upload", data={}).status_code == 302

    print("Web OK — index, swing, player, media, 404s, upload validation.")


def test_media_and_notes_with_relative_out_dir():
    # Real uploads store a relative out_dir, which used to 404 the video and plot.
    tmp = Path(tempfile.mkdtemp())
    (tmp / "output" / "swings" / "abc").mkdir(parents=True)
    (tmp / "output" / "swings" / "abc" / "metrics.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    report = _report("Alex")
    report["metrics"]["notes"] = ["Camera angle is not detected."]

    previous = os.getcwd()
    os.chdir(tmp)
    try:
        db = "swings.db"
        sid = library.record("Alex", "a.mp4", {"attack_angle_deg": 6.0}, db=db,
                             created_at=1000, report=report,
                             out_dir="output/swings/abc")
        c = create_app(db=db, output_root="output").test_client()
        assert c.get(f"/media/{sid}/metrics.png").status_code == 200
        assert b"Camera angle is not detected." in c.get(f"/swing/{sid}").data
    finally:
        os.chdir(previous)


def test_report_fields_smoothing_off_and_legacy_report():
    tmp = Path(tempfile.mkdtemp())
    db = str(tmp / "swings.db")
    out_dir = tmp / "swings" / "abc"
    out_dir.mkdir(parents=True)

    raw = _report("Alex")
    raw["smoothing"] = False
    raw["detected_frac"] = 0.5
    raw["metrics"]["head_drift_ratio"] = 0.0
    raw_id = library.record("Alex", "a.mp4", {"attack_angle_deg": 6.0}, db=db,
                            created_at=1000, report=raw, out_dir=str(out_dir))

    # Reports written before overlay v2 lack these keys entirely.
    legacy = _report("Alex")
    for key in ("smoothing", "detected_frac"):
        del legacy[key]
    for key in ("hand_speed_peak_norm", "head_drift_ratio"):
        del legacy["metrics"][key]
    legacy_id = library.record("Alex", "b.mp4", {"attack_angle_deg": 6.0}, db=db,
                               created_at=2000, report=legacy, out_dir=str(out_dir))

    c = create_app(db=db, output_root=str(tmp)).test_client()

    page = c.get(f"/swing/{raw_id}").data.decode()
    assert "<td>smoothing</td><td>off</td>" in page
    assert "<td>athlete detected</td><td>50% of frames</td>" in page
    assert "<td>head drift</td><td>0.00× shoulder width</td>" in page

    r = c.get(f"/swing/{legacy_id}")
    assert r.status_code == 200
    page = r.data.decode()
    for label in ("smoothing", "athlete detected", "peak hand speed", "head drift"):
        assert f"<td>{label}</td><td>not recorded</td>" in page, label


def _wait_for(c, url, timeout=10):
    import time
    end = time.time() + timeout
    while time.time() < end:
        r = c.get(url)
        if r.status_code != 200 or b'http-equiv="refresh"' not in r.data:
            return r
        time.sleep(0.05)
    raise AssertionError(f"{url} still processing after {timeout}s")


def test_upload_processes_in_background(monkeypatch=None):
    import io
    import threading
    import types
    from swing_lab.web import app as webapp

    tmp = Path(tempfile.mkdtemp())
    release = threading.Event()
    seen = {}

    def fake_analyze(video, out_dir, **kw):
        seen.update(kw)
        release.wait(5)
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        rep = _report("Sam")
        metrics = types.SimpleNamespace(**{k: None for k in library.SCALARS})
        metrics.attack_angle_deg = 5.0
        return types.SimpleNamespace(metrics=metrics, report=rep)

    real = webapp.analyze_video
    webapp.analyze_video = fake_analyze
    try:
        app = create_app(db=str(tmp / "s.db"), output_root=str(tmp / "out"),
                         pose_model="custom_openvino_model/")
        c = app.test_client()
        r = c.post("/upload", data={"player": "Sam", "view": "side",
                                    "video": (io.BytesIO(b"fake"), "clip.mov")},
                   content_type="multipart/form-data")
        assert r.status_code == 302 and "/job/" in r.headers["Location"]
        job_url = r.headers["Location"]

        # The upload answered before analysis finished: the job page says so
        # and refreshes itself.
        page = c.get(job_url)
        assert page.status_code == 200
        assert b"Processing Sam" in page.data and b'http-equiv="refresh"' in page.data

        release.set()
        r = _wait_for(c, job_url)
        assert r.status_code == 302 and "/swing/" in r.headers["Location"]
        assert seen["pose_model"] == "custom_openvino_model/"
        assert seen["view"] == "side"
        swing = c.get(r.headers["Location"])
        assert swing.status_code == 200 and b"Sam" in swing.data
        assert c.get("/job/nope").status_code == 404
    finally:
        webapp.analyze_video = real


def test_failed_processing_shows_error():
    import io
    from swing_lab.web import app as webapp

    def broken(video, out_dir, **kw):
        raise RuntimeError("no person found")

    real = webapp.analyze_video
    webapp.analyze_video = broken
    try:
        tmp = Path(tempfile.mkdtemp())
        c = create_app(db=str(tmp / "s.db"), output_root=str(tmp / "out")).test_client()
        r = c.post("/upload", data={"player": "Sam",
                                    "video": (io.BytesIO(b"fake"), "clip.mp4")},
                   content_type="multipart/form-data")
        page = _wait_for(c, r.headers["Location"])
        assert page.status_code == 200
        assert b"couldn't be processed" in page.data and b"no person found" in page.data
        assert b'http-equiv="refresh"' not in page.data
    finally:
        webapp.analyze_video = real


def test_site_name_setting():
    tmp = Path(tempfile.mkdtemp())
    for k in ("SWING_LAB_SITE_NAME", "SWING_LAB_SITE_TAG"):
        os.environ.pop(k, None)
    page = create_app(db=str(tmp / "s.db"), output_root=str(tmp)).test_client().get("/").data
    assert b"DugoutCam" in page and b"team hitting lab" in page
    os.environ["SWING_LAB_SITE_NAME"] = "DugoutCam Pitch"
    os.environ["SWING_LAB_SITE_TAG"] = "pitching video"
    try:
        page = create_app(db=str(tmp / "p.db"), output_root=str(tmp)).test_client().get("/").data
        assert b"DugoutCam Pitch" in page and b"pitching video" in page
    finally:
        del os.environ["SWING_LAB_SITE_NAME"], os.environ["SWING_LAB_SITE_TAG"]


def test_email_notice_on_finish():
    import http.server
    import io
    import json as _json
    import threading
    import types
    from swing_lab.web import app as webapp

    got = []

    class Hook(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            n = int(self.headers["Content-Length"])
            assert self.headers["User-Agent"] == "swing-lab-notify/1"
            got.append((self.headers.get("Authorization"), _json.loads(self.rfile.read(n))))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Hook)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def fake_analyze(video, out_dir, **kw):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        metrics = types.SimpleNamespace(**{k: None for k in library.SCALARS})
        return types.SimpleNamespace(metrics=metrics, report=_report("Sam"))

    env = {"SWING_LAB_NOTIFY_URL": f"http://127.0.0.1:{srv.server_port}/",
           "SWING_LAB_NOTIFY_TOKEN": "t0k", "SWING_LAB_PUBLIC_URL": "https://pitch.example/",
           "SWING_LAB_SITE_NAME": "DugoutCam Pitch"}
    real = webapp.analyze_video
    webapp.analyze_video = fake_analyze
    os.environ.update(env)
    try:
        tmp = Path(tempfile.mkdtemp())
        c = create_app(db=str(tmp / "s.db"), output_root=str(tmp / "out")).test_client()
        r = c.post("/upload", data={"player": "Sam", "video": (io.BytesIO(b"origbytes"), "clip.mov")},
                   content_type="multipart/form-data",
                   headers={"Cf-Access-Authenticated-User-Email": "coach@example.com"})
        r = _wait_for(c, r.headers["Location"])
        sid = r.headers["Location"].rsplit("/", 1)[1]
        for _ in range(100):
            if got:
                break
            time.sleep(0.05)
        auth, notice = got[0]
        assert auth == "Bearer t0k"
        assert notice["event"] == "done" and notice["uploader"] == "coach@example.com"
        assert notice["subject"] == "DugoutCam Pitch: new clip for Sam is ready"
        text = notice["text"]
        assert "coach@example.com uploaded a clip for Sam" in text
        assert "Steep uppercut (flag, medium): attack 30deg" in text
        assert f"https://pitch.example/swing/{sid}" in text
        assert f"https://pitch.example/original/{sid}" in text
        assert c.get(f"/original/{sid}").data == b"origbytes"
        assert b"Original clip" in c.get(f"/swing/{sid}").data
        assert c.get("/original/999").status_code == 404
    finally:
        webapp.analyze_video = real
        for k in env:
            del os.environ[k]
        srv.shutdown()


def test_failure_notice_text():
    from swing_lab.web.app import compose_notice
    n = compose_notice("DugoutCam", {"status": "error", "player": "Lee",
                                     "error": "RuntimeError: no person found"}, None, "")
    assert n["subject"] == "DugoutCam: clip for Lee couldn't be processed"
    assert "someone uploaded a clip for Lee" in n["text"] and "no person found" in n["text"]


def test_pose_model_setting():
    tmp = Path(tempfile.mkdtemp())
    os.environ.pop("SWING_LAB_POSE_MODEL", None)
    assert create_app(db=str(tmp / "a.db")).config["POSE_MODEL"] == "yolo11n-pose.pt"
    os.environ["SWING_LAB_POSE_MODEL"] = "m_openvino_model/"
    try:
        assert create_app(db=str(tmp / "a.db")).config["POSE_MODEL"] == "m_openvino_model/"
        assert create_app(db=str(tmp / "a.db"), pose_model="x.pt").config["POSE_MODEL"] == "x.pt"
    finally:
        del os.environ["SWING_LAB_POSE_MODEL"]


if __name__ == "__main__":
    test_upload_processes_in_background()
    test_failed_processing_shows_error()
    test_pose_model_setting()
    test_site_name_setting()
    test_email_notice_on_finish()
    test_failure_notice_text()
    test_web_routes()
    test_media_and_notes_with_relative_out_dir()
    test_report_fields_smoothing_off_and_legacy_report()
    print("\nAll web checks passed.")
