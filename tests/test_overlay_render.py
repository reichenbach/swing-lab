"""Pixel-level regression tests for overlay v2.

Renders `render_video` on small synthetic frames with hand-built keypoints and
metrics, then checks what was drawn where: head box, plumb line, hand tracer,
the view-aware readout panel, missing keypoints, and smoothing on/off.

OpenCV's video reader and writer are swapped for in-memory fakes, so frames go
in and come out exactly (no codec loss, no files, no model, no network). Checks
are on colors and regions rather than golden hashes, because OpenCV's
anti-aliased text and lines can shift by a pixel between versions.

    PYTHONPATH=. .venv/bin/python tests/test_overlay_render.py
"""

from __future__ import annotations

import contextlib
import hashlib

import numpy as np

from swing_lab import overlay
from swing_lab.diagnose import THRESHOLDS
from swing_lab.metrics import SwingMetrics
from swing_lab.overlay import (
    BAD_COLOR, HAND_PATH_COLOR, NEUTRAL_COLOR, OK_COLOR, WARN_COLOR, render_video,
)
from swing_lab.pose import (
    L_ANKLE, L_EAR, L_HIP, L_SHOULDER, L_WRIST, NOSE, R_ANKLE, R_EAR, R_HIP,
    R_SHOULDER, R_WRIST, PoseSequence,
)
from swing_lab.smoothing import smooth_sequence

W, H, FPS, N, CONTACT = 320, 240, 30.0, 30, 20
BG = 60
# swing_window_s=0.4 at 30 fps: swing starts 12 frames before contact; the head
# trace runs 0.25 s (8 frames) past it.
START, TRACE_END = CONTACT - 12, CONTACT + 8
HEAD = np.array([200.0, 100.0])
SHOULDER_W = 60.0
HALF = 0.5 * THRESHOLDS["head_drift_max"] * SHOULDER_W      # head box half-size
PLUMB_X = 200


# --- fake video IO ------------------------------------------------------------

class _FakeCapture:
    def __init__(self, frames):
        self._frames = list(frames)

    def read(self):
        if not self._frames:
            return False, None
        return True, self._frames.pop(0).copy()

    def release(self):
        pass


class _FakeWriter:
    def __init__(self, sink):
        self._sink = sink

    def write(self, frame):
        self._sink.append(frame.copy())

    def release(self):
        pass


@contextlib.contextmanager
def _fake_io(frames, sink):
    import cv2

    real_cap, real_writer = cv2.VideoCapture, cv2.VideoWriter
    cv2.VideoCapture = lambda *a, **k: _FakeCapture(frames)
    cv2.VideoWriter = lambda *a, **k: _FakeWriter(sink)
    try:
        yield
    finally:
        cv2.VideoCapture, cv2.VideoWriter = real_cap, real_writer


def _render(seq, m, n_video=None, **kw):
    n_video = seq.n_frames if n_video is None else n_video
    frames = [np.full((H, W, 3), BG, np.uint8) for _ in range(n_video)]
    out = []
    with _fake_io(frames, out):
        render_video(seq, m, "in.mp4", "out.mp4", web_safe=False, **kw)
    assert len(out) == n_video, (len(out), n_video)
    return out


# --- synthetic swing ----------------------------------------------------------

def _hand_pos(i):
    """Hands sweep left to right across the lower-left of the frame."""
    p = np.clip((i - START) / (CONTACT - START), 0, 1)
    return np.array([90.0 + 110.0 * p, 190.0 - 40.0 * p])


def _seq(head_dx=None, jitter=0.0):
    """Still stance, moving hands. head_dx[i] shifts the head on frame i."""
    kp = np.zeros((N, 17, 3), np.float32)
    kp[:, :, 2] = 0.9
    for i in range(N):
        hx = 0.0 if head_dx is None else head_dx[i]
        hx += jitter * (1 if i % 2 else -1)
        kp[i, NOSE] = [HEAD[0] + hx, HEAD[1], 0.9]
        kp[i, L_EAR] = [HEAD[0] + hx - 6, HEAD[1], 0.9]
        kp[i, R_EAR] = [HEAD[0] + hx + 6, HEAD[1], 0.9]
        kp[i, L_SHOULDER] = [HEAD[0] - SHOULDER_W / 2, 130, 0.9]
        kp[i, R_SHOULDER] = [HEAD[0] + SHOULDER_W / 2, 130, 0.9]
        kp[i, L_HIP] = [HEAD[0] - 20, 175, 0.9]
        kp[i, R_HIP] = [HEAD[0] + 20, 175, 0.9]
        kp[i, L_ANKLE] = [PLUMB_X - 25, 225, 0.9]
        kp[i, R_ANKLE] = [PLUMB_X + 25, 225, 0.9]
        hp = _hand_pos(i)
        kp[i, L_WRIST] = [hp[0], hp[1], 0.9]
        kp[i, R_WRIST] = [hp[0], hp[1], 0.9]
    # Elbows, eyes and knees stay at conf 0 so they are not drawn.
    for j in (1, 2, 7, 8, 13, 14):
        kp[:, j, 2] = 0.0
    return PoseSequence(kp, FPS, W, H)


def _metrics(sep=12.0, hand_speed=7.0, contact=CONTACT):
    z = np.zeros(N)
    return SwingMetrics(
        fps=FPS, n_frames=N, contact_frame=contact,
        hip_angle=z.copy(), shoulder_angle=z + sep, separation=z + sep,
        hand_speed=z + 1.0, hand_speed_norm=z + hand_speed,
        body_scale_px=SHOULDER_W, max_separation=sep, max_separation_frame=contact - 3,
        pelvis_peak_frame=contact - 4, torso_peak_frame=contact - 2,
        hands_peak_frame=contact, sequence_ok=True, attack_angle_deg=5.0,
        head_drift_ratio=0.1, shoulder_tilt_deg=0.0, hand_speed_peak_norm=hand_speed,
    )


# --- pixel helpers ------------------------------------------------------------

def _near(img, color, tol=40):
    return (np.abs(img.astype(int) - np.array(color)) <= tol).all(axis=2)


def _region(img, x0, y0, x1, y1):
    return img[y0:y1, x0:x1]


def _box_edges(img, pad=2):
    """Pixels on the head box outline (around the anchor at HEAD)."""
    x0, y0 = int(HEAD[0] - HALF), int(HEAD[1] - HALF)
    x1, y1 = int(HEAD[0] + HALF), int(HEAD[1] + HALF)
    top = img[y0 - pad : y0 + pad + 1, x0 + 4 : x1 - 4]
    bottom = img[y1 - pad : y1 + pad + 1, x0 + 4 : x1 - 4]
    return np.concatenate([top.reshape(-1, 3), bottom.reshape(-1, 3)])[None]


def _panel(img):
    """The readout panel, top-left."""
    return _region(img, 0, 0, 150, 80)


def _footer(img):
    return _region(img, 0, H - 20, 200, H)


def _green_text(img):
    """Pixels of OK_COLOR text. Small anti-aliased glyphs rarely hit the exact
    color, so match on green clearly dominating instead."""
    p = img.astype(int)
    return (p[:, :, 1] - np.maximum(p[:, :, 0], p[:, :, 2])) > 40


def _red_text(img):
    """Pixels of BAD_COLOR text (red dominating)."""
    p = img.astype(int)
    return (p[:, :, 2] - np.maximum(p[:, :, 0], p[:, :, 1])) > 60


def _magenta(img):
    return _near(img, HAND_PATH_COLOR, tol=60)


def _digest(img):
    return hashlib.sha256(np.ascontiguousarray(img).tobytes()).hexdigest()


# --- tests --------------------------------------------------------------------

def test_render_is_deterministic_and_frame_count_matches():
    a = _render(_seq(), _metrics(), view="side")
    b = _render(_seq(), _metrics(), view="side")
    assert [_digest(f) for f in a] == [_digest(f) for f in b]
    # Extra video frames past the pose sequence pass through untouched.
    extra = _render(_seq(), _metrics(), n_video=N + 3, view="side")
    for f in extra[N:]:
        assert (f == BG).all()


def test_far_background_untouched():
    out = _render(_seq(), _metrics(), view="side")
    for f in out:
        # Right-hand strip below the phase label and away from the figure.
        assert (_region(f, 270, 60, W, 200) == BG).all()


def test_plumb_line_through_stance_ankles():
    out = _render(_seq(), _metrics(), view="face")
    f = out[2]
    col = f[30:78, PLUMB_X].astype(int)      # above the head box
    lit = (col[:, 0] > BG + 30)
    # Dashed: some rows lit, some not, and lit rows are a blended light gray.
    assert 0.3 < lit.mean() < 0.85, lit.mean()
    assert (np.abs(col[lit, 0] - col[lit, 2]) < 10).all()      # gray, not colored
    assert (col[lit, 0] < 200).all()                          # semi-transparent
    # Nothing in the column well away from it.
    assert (f[30:78, PLUMB_X + 30] == BG).all()


def test_plumb_line_absent_without_ankles():
    seq = _seq()
    seq.keypoints[:, [L_ANKLE, R_ANKLE], 2] = 0.0
    f = _render(seq, _metrics(), view="face")[2]
    assert (f[30:78, PLUMB_X] == BG).all()


def test_head_box_neutral_before_swing_and_graded_side_on():
    # Head drifts 2.5 box half-widths toward the pitcher from contact onward.
    dx = np.zeros(N)
    dx[CONTACT - 2 :] = 2.5 * HALF
    seq = _seq(head_dx=dx)

    side = _render(seq, _metrics(), view="side")
    face = _render(seq, _metrics(), view="face")
    none = _render(seq, _metrics(), view=None)

    # Before the swing window the box is neutral in every view.
    for out in (side, face, none):
        edges = _box_edges(out[2])
        assert _near(edges, NEUTRAL_COLOR, 25).sum() > 20
        assert not _near(edges, OK_COLOR, 25).any()

    # Early in the swing, head still inside: green side-on, neutral otherwise.
    assert _near(_box_edges(side[START + 2]), OK_COLOR, 25).sum() > 20
    assert not _near(_box_edges(face[START + 2]), OK_COLOR, 25).any()

    # After the drift: red side-on; face-on and no-view stay neutral.
    assert _near(_box_edges(side[CONTACT]), BAD_COLOR, 25).sum() > 20
    for out in (face, none):
        edges = _box_edges(out[CONTACT])
        assert not _near(edges, BAD_COLOR, 25).any()
        assert _near(edges, NEUTRAL_COLOR, 25).sum() > 20

    # The box itself is fixed: it doesn't follow the head.
    assert _digest(_box_edges(face[2])) == _digest(_box_edges(face[CONTACT]))

    # Head trace: red head dot and trace outside the box on the side-on clip.
    outside = _region(side[CONTACT], int(HEAD[0] + HALF + 4), 90, W - 50, 110)
    assert _near(outside, BAD_COLOR, 30).sum() > 5


def test_head_box_amber_band():
    dx = np.zeros(N)
    dx[START + 3 :] = 1.25 * HALF       # between 1.0 and 1.5: amber
    out = _render(_seq(head_dx=dx), _metrics(), view="side")
    edges = _box_edges(out[START + 5])
    assert _near(edges, WARN_COLOR, 25).sum() > 20
    assert not _near(edges, BAD_COLOR, 25).any()


def test_head_box_absent_when_head_missing():
    seq = _seq()
    seq.keypoints[:, [NOSE, L_EAR, R_EAR], 2] = 0.0
    out = _render(seq, _metrics(), view="side")
    for f in (out[2], out[CONTACT]):
        assert not _near(_box_edges(f), NEUTRAL_COLOR, 25).any()
        assert not _near(_box_edges(f), OK_COLOR, 25).any()
    # Side-on readout falls back to "--" (muted), not a green "stable".
    assert not _green_text(_panel(out[CONTACT])).any()


def test_hand_tracer_draws_and_fades():
    out = _render(_seq(), _metrics(), view="side")
    # Hands still before the swing: only the current-hands dot, no trail.
    still = _magenta(out[START - 2])
    ys, xs = np.nonzero(still)
    hp = _hand_pos(START - 2)
    assert 0 < still.sum() < 40, still.sum()
    assert np.abs(xs - hp[0]).max() <= 5 and np.abs(ys - hp[1]).max() <= 5
    f = out[CONTACT - 1]
    mask = _magenta(f)
    assert mask.sum() > 60, mask.sum()
    ys, xs = np.nonzero(mask)
    # Trail stays on the hand path (lower-left) and ends at the current hands.
    hp = _hand_pos(CONTACT - 1)
    assert xs.max() <= hp[0] + 10 and ys.min() >= hp[1] - 10
    # Older trail is fainter than the newest segment: compare pixel saturation
    # (B - G) near the start and the end of the trail.
    lo = max(0, CONTACT - 1 - 9)              # hand_trail_s 0.3 s = 9 frames
    old_p, new_p = _hand_pos(lo + 1), _hand_pos(CONTACT - 2)

    def sat(p):
        x, y = int(p[0]), int(p[1])
        r = f[y - 3 : y + 4, x - 3 : x + 4].astype(int)
        return (r[:, :, 0] - r[:, :, 1]).max()

    assert sat(new_p) > sat(old_p) + 40, (sat(new_p), sat(old_p))
    # A longer trail draws more of the path.
    longer = _render(_seq(), _metrics(), view="side", hand_trail_s=0.6)
    assert _magenta(longer[CONTACT - 1]).sum() > mask.sum()


def test_hand_tracer_absent_without_wrists_and_skips_gaps():
    seq = _seq()
    seq.keypoints[:, [L_WRIST, R_WRIST], 2] = 0.0
    out = _render(seq, _metrics(), view="side")
    assert not any(_magenta(f).any() for f in out)

    # A 5-frame dropout mid-trail: no segment bridges it.
    seq = _seq()
    seq.keypoints[13:18, [L_WRIST, R_WRIST], :2] = np.nan
    f = _render(seq, _metrics(), view="side")[CONTACT - 1]
    mid = _hand_pos(15)
    x, y = int(mid[0]), int(mid[1])
    assert not _magenta(f[y - 4 : y + 5, x - 4 : x + 5]).any()
    assert _magenta(f).any()                  # the rest of the trail is still drawn


def test_readouts_follow_view():
    seq = _seq()
    side = _render(seq, _metrics(), view="side")
    face = _render(seq, _metrics(), view="face")
    none = _render(seq, _metrics(), view=None)
    f = START + 4
    # Panels differ by view.
    digests = {_digest(_panel(o[f])) for o in (side, face, none)}
    assert len(digests) == 3
    # Side-on shows a green "stable" during the swing; other views never do.
    assert _green_text(_panel(side[f])).sum() > 10
    for o in (face, none):
        assert not any(_green_text(_panel(fr)).any() for fr in o)
    # Before the swing the side-on head readout is "--", not graded.
    assert not _green_text(_panel(side[2])).any()
    # After the swing it summarizes the whole window ("head thru contact").
    assert _green_text(_panel(side[TRACE_END + 1])).sum() > 10

    # Face-on readout depends on separation, not hand speed; side-on the reverse.
    face_b = _render(seq, _metrics(sep=40.0), view="face")
    face_c = _render(seq, _metrics(hand_speed=30.0), view="face")
    side_b = _render(seq, _metrics(sep=40.0), view="side")
    side_c = _render(seq, _metrics(hand_speed=30.0), view="side")
    assert _digest(_panel(face_b[f])) != _digest(_panel(face[f]))
    assert _digest(_panel(face_c[f])) == _digest(_panel(face[f]))
    assert _digest(_panel(side_b[f])) == _digest(_panel(side[f]))
    assert _digest(_panel(side_c[f])) != _digest(_panel(side[f]))
    # With no view, neither number is shown.
    none_b = _render(seq, _metrics(sep=40.0, hand_speed=30.0), view=None)
    assert _digest(_panel(none_b[f])) == _digest(_panel(none[f]))

    # Face-on adds a "peak pre-contact" row once past the peak frame.
    m = _metrics()
    assert _digest(_panel(face[m.max_separation_frame - 1])) != \
        _digest(_panel(face[m.max_separation_frame]))


def test_side_readout_turns_red_when_head_drifts():
    dx = np.zeros(N)
    dx[CONTACT - 2 :] = 2.5 * HALF
    out = _render(_seq(head_dx=dx), _metrics(), view="side")
    assert _red_text(_panel(out[CONTACT])).sum() > 10
    assert not _green_text(_panel(out[CONTACT])).any()
    # And the post-swing summary says drifted (red).
    assert _red_text(_panel(out[TRACE_END + 1])).sum() > 10
    # Early in the swing, before the drift, it was still green.
    assert _green_text(_panel(out[START + 2])).sum() > 10


def test_contact_flash_only_near_contact():
    out = _render(_seq(), _metrics(), view=None)
    top = lambda f: _region(f, 60, 15, 260, 45)          # noqa: E731
    red = lambda f: _near(top(f), overlay.CONTACT_COLOR, 40).sum()  # noqa: E731
    assert red(out[CONTACT]) > 30
    assert red(out[CONTACT - 1]) > 30 and red(out[CONTACT + 1]) > 30
    assert red(out[CONTACT - 3]) == 0 and red(out[CONTACT + 3]) == 0


def test_fully_missing_frames_still_render_hud():
    seq = _seq()
    seq.keypoints[CONTACT - 3 : CONTACT + 2] = np.nan
    out = _render(seq, _metrics(), view="side")
    f = out[CONTACT]
    # No skeleton dots or hands drawn on the missing frame...
    assert not _near(_region(f, 150, 120, 260, 230), overlay.DOT_COLOR, 15).any()
    # ...but the HUD and the fixed head box are.
    assert (_panel(f) != BG).any() and (_footer(f) != BG).any()
    assert _near(_box_edges(f), NEUTRAL_COLOR, 25).sum() > 20


def test_all_keypoints_missing_does_not_crash():
    seq = _seq()
    seq.keypoints[:] = np.nan
    out = _render(seq, _metrics(), view="side")
    assert not any(_magenta(f).any() for f in out)
    assert not _near(_box_edges(out[CONTACT]), NEUTRAL_COLOR, 25).any()


def test_smoothing_on_off():
    seq = _seq()
    raw = _render(seq, _metrics(), view="side", smoothed=False)
    lab = _render(seq, _metrics(), view="side", smoothed=True)
    # The flag only changes the footer label.
    for a, b in zip(raw, lab):
        assert _digest(_footer(a)) != _digest(_footer(b))
        a, b = a.copy(), b.copy()
        a[H - 20 :], b[H - 20 :] = 0, 0
        assert _digest(a) == _digest(b)

    # Frame-to-frame head jitter of 1.2 box half-widths: raw keypoints push the
    # side-on box amber; smoothed keypoints keep it green.
    jit = _seq(jitter=1.2 * HALF)
    raw = _render(jit, _metrics(), view="side", smoothed=False)
    smooth = _render(smooth_sequence(jit), _metrics(), view="side", smoothed=True)
    swing = range(START + 1, TRACE_END + 1)
    assert any(_near(_box_edges(raw[i]), WARN_COLOR, 25).sum() > 20 for i in swing)
    assert all(_near(_box_edges(smooth[i]), OK_COLOR, 25).sum() > 20 for i in swing)
    assert not any(_near(_box_edges(smooth[i]), WARN_COLOR, 25).any() for i in swing)


def test_smoothing_fills_short_head_gap_for_box():
    # A 3-frame head dropout during the swing: raw has no head readout there,
    # the smoothed sequence fills it and keeps grading.
    seq = _seq()
    seq.keypoints[START + 3 : START + 6, [NOSE, L_EAR, R_EAR], 2] = 0.0
    f = START + 4
    raw = _render(seq, _metrics(), view="side")[f]
    sm = _render(smooth_sequence(seq), _metrics(), view="side", smoothed=True)[f]
    assert not _green_text(_panel(raw)).any()
    assert _green_text(_panel(sm)).sum() > 10


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print("ok", name)
    print(f"All {len(tests)} overlay render checks passed.")
