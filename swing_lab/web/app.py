"""Flask app: upload → analyze → report, plus per-player dashboards.

An upload returns at once and the clip is analyzed in a background thread, one
clip at a time, so a slow machine (or a proxy with a request time limit) never
holds the browser open while the pose model runs. The job page refreshes itself
until the swing is ready. Jobs live in memory: a restart forgets clips that were
still waiting, but finished swings are already in the library.
"""

from __future__ import annotations

import os
import secrets
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from flask import (
    Flask, abort, flash, redirect, render_template,
    request, send_from_directory, url_for,
)

from .. import compare, library
from ..diagnose import VIEWS
from ..pipeline import analyze_video

ALLOWED = {".mp4", ".mov", ".m4v", ".avi"}


def create_app(db: str | None = None, output_root: str = "output",
               upload_root: str | None = None, pose_model: str | None = None) -> Flask:
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=secrets.token_hex(32),      # only signs flash messages; local app
        DB=db or library.DEFAULT_DB,
        OUTPUT_ROOT=output_root,
        UPLOAD_ROOT=upload_root or str(Path(output_root) / "uploads"),
        MAX_CONTENT_LENGTH=512 * 1024 * 1024,  # 512 MB
        # An exported model (e.g. an OpenVINO folder) runs far faster on CPUs
        # without AVX2; SWING_LAB_POSE_MODEL lets a deployment pick one.
        POSE_MODEL=pose_model or os.environ.get("SWING_LAB_POSE_MODEL") or "yolo11n-pose.pt",
        # Shown in the header and page titles; a hosted site can set its own.
        SITE_NAME=os.environ.get("SWING_LAB_SITE_NAME") or "DugoutCam",
        SITE_TAG=os.environ.get("SWING_LAB_SITE_TAG") or "team hitting lab",
    )

    @app.context_processor
    def _site():
        return {"site_name": app.config["SITE_NAME"], "site_tag": app.config["SITE_TAG"]}
    jobs: dict[str, dict] = {}
    jobs_lock = threading.Lock()
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="swing")
    app.extensions["swing_jobs"] = jobs

    def _set(job_id: str, **fields) -> None:
        with jobs_lock:
            jobs[job_id].update(fields)

    def _process(job_id, upath, out_dir, player, capture_fps, view):
        _set(job_id, status="running", started=time.time())
        try:
            result = analyze_video(str(upath), str(out_dir), player=player,
                                   capture_fps=capture_fps, view=view,
                                   pose_model=app.config["POSE_MODEL"])
            prior = library.baseline(player, app.config["DB"])
            scalars = library.scalars_from_metrics(result.metrics)
            row_id = library.record(player, str(upath), scalars,
                                    db=app.config["DB"], report=result.report,
                                    out_dir=str(out_dir))
            _set(job_id, status="done", swing_id=row_id, first=prior is None)
        except Exception as exc:  # shown on the job page instead of a dead thread
            app.logger.exception("processing %s failed", job_id)
            _set(job_id, status="error", error=f"{type(exc).__name__}: {exc}")

    @app.route("/")
    def index():
        return render_template(
            "index.html",
            players=library.players(app.config["DB"]),
            swings=library.recent(20, app.config["DB"]),
        )

    @app.route("/upload", methods=["POST"])
    def upload():
        file = request.files.get("video")
        player = (request.form.get("player") or "").strip()
        if not file or file.filename == "":
            flash("Choose a video file.")
            return redirect(url_for("index"))
        if not player:
            flash("Enter a player name.")
            return redirect(url_for("index"))
        if Path(file.filename).suffix.lower() not in ALLOWED:
            flash(f"Unsupported file type. Use {', '.join(sorted(ALLOWED))}.")
            return redirect(url_for("index"))

        Path(app.config["UPLOAD_ROOT"]).mkdir(parents=True, exist_ok=True)
        sid = uuid.uuid4().hex[:8]
        upath = Path(app.config["UPLOAD_ROOT"]) / f"{sid}_{Path(file.filename).name}"
        file.save(str(upath))

        # iPhone slow-mo lies about its frame rate; let the uploader declare the
        # true capture fps so time-based metrics aren't silently wrong.
        try:
            capture_fps = float(request.form.get("capture_fps") or 0) or None
        except ValueError:
            capture_fps = None

        view = request.form.get("view")
        view = view if view in VIEWS else None

        out_dir = Path(app.config["OUTPUT_ROOT"]) / "swings" / sid
        with jobs_lock:
            jobs[sid] = {"status": "queued", "player": player, "created": time.time()}
        worker.submit(_process, sid, upath, out_dir, player, capture_fps, view)
        return redirect(url_for("job", job_id=sid))

    @app.route("/job/<job_id>")
    def job(job_id: str):
        with jobs_lock:
            info = dict(jobs.get(job_id) or {})
            ahead = sum(1 for j in jobs.values()
                        if j["status"] == "queued" and j["created"] < info.get("created", 0))
        if not info:
            abort(404)
        if info["status"] == "done":
            if info.get("first"):
                flash(f"Saved first baseline for {info['player']}.")
            return redirect(url_for("swing", swing_id=info["swing_id"]))
        return render_template("job.html", job=info, ahead=ahead)

    @app.route("/swing/<int:swing_id>")
    def swing(swing_id: int):
        row = library.get(swing_id, app.config["DB"])
        if not row:
            abort(404)
        return render_template("swing.html", row=row, report=row.get("report") or {})

    @app.route("/player/<name>")
    def player(name: str):
        hist = library.history(name, app.config["DB"])
        if not hist:
            abort(404)
        progress = None
        if len(hist) >= 2:
            progress = compare.diff(hist[0]["metrics"], hist[-1]["metrics"])
        return render_template("player.html", name=name, history=hist, progress=progress)

    @app.route("/media/<int:swing_id>/<path:filename>")
    def media(swing_id: int, filename: str):
        row = library.get(swing_id, app.config["DB"])
        if not row or not row.get("out_dir"):
            abort(404)
        # Flask resolves relative paths against the package, not the working
        # directory, and uploads store a relative out_dir.
        return send_from_directory(Path(row["out_dir"]).resolve(), filename)

    @app.template_filter("ts")
    def _ts(value):
        try:
            return time.strftime("%Y-%m-%d %H:%M", time.localtime(float(value)))
        except (TypeError, ValueError):
            return value

    return app
