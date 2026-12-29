"""Whole-program tests on the simulated source: GUI, headless, and crash recovery.

These cover the original bug where GUI sessions were not saved: every way of
ending a session must leave a finalized session and a ledger row.
"""
import json
import os
import signal
import subprocess
import sys
import threading
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAST = ["--source", "sim", "--block-seconds", "1", "--gap-seconds", "0.3",
        "--blocks-per-label", "2", "--sim-rate", "50"]


def ledger_rows(base):
    import csv
    path = os.path.join(base, "ledger.csv")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def only_session(base):
    dirs = [d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]
    assert len(dirs) == 1, dirs
    return os.path.join(base, dirs[0])


def test_headless_complete_session(tmp_path):
    out = subprocess.run([sys.executable, os.path.join(ROOT, "app.py"), "--base-dir", str(tmp_path),
                          "run", "--type", "connection", *FAST],
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    d = only_session(tmp_path)
    for f in ("meta.json", "schedule.csv", "reads.bin", "results.json", "exploratory.json", "session.png"):
        assert os.path.exists(os.path.join(d, f)), f
    rows = ledger_rows(tmp_path)
    assert len(rows) == 1 and rows[0]["status"] == "complete" and rows[0]["condition"] == "real"
    assert rows[0]["secondary_name"] == "netvar_connect_minus_rest"
    # Exploratory output must never reach the ledger
    assert "p_scan" not in open(os.path.join(tmp_path, "ledger.csv")).read()


def test_injected_effect_lands_in_the_right_blocks(tmp_path):
    """Through the real recorder process: a strong HIGH/LOW effect must show up
    with the right sign. This only works if reads are assigned to the blocks
    they were recorded in."""
    out = subprocess.run([sys.executable, os.path.join(ROOT, "app.py"), "--base-dir", str(tmp_path),
                          "run", "--type", "intention", "--source", "sim", "--block-seconds", "1.5",
                          "--gap-seconds", "0.3", "--blocks-per-label", "3", "--sim-rate", "118",
                          "--sim-delta", "0.01"],
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    res = json.load(open(os.path.join(only_session(tmp_path), "results.json")))
    p = res["primary"]
    assert p["p_high"] - p["p_low"] > 0.015          # injected difference is 0.02
    assert p["p"] == pytest.approx(1 / 20)          # the most extreme of the 20 assignments
    for b in res["blocks"]:
        if b["label"] in ("HIGH", "LOW") and b["used"]:
            dev = (b["p1"] + b["p2"]) / 2 - p["lean"]["pooled"]
            assert dev > 0 if b["label"] == "HIGH" else dev < 0, b


def test_killed_session_is_recovered_on_next_start(tmp_path):
    proc = subprocess.Popen([sys.executable, os.path.join(ROOT, "app.py"), "--base-dir", str(tmp_path),
                             "run", "--type", "intention", "--block-seconds", "2", "--gap-seconds", "0.2",
                             "--blocks-per-label", "3", "--source", "sim"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(12)  # several blocks in
    os.kill(proc.pid, signal.SIGKILL)  # like a power cut: no cleanup at all
    proc.wait()
    d = only_session(tmp_path)
    # The orphaned recorder must notice and release the device by itself.
    log = os.path.join(d, "acq_log.csv")
    assert _wait(lambda: "parent_gone" in open(log).read(), timeout=10)
    assert not os.path.exists(os.path.join(d, "results.json"))
    assert ledger_rows(tmp_path) == []
    out = subprocess.run([sys.executable, os.path.join(ROOT, "app.py"), "--base-dir", str(tmp_path),
                          "analyze", "--pending"], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    rows = ledger_rows(tmp_path)
    assert len(rows) == 1 and rows[0]["status"] in ("interrupted", "interrupted-no-result")
    res = json.load(open(os.path.join(d, "results.json")))
    assert any(b["used"] for b in res["blocks"])


@pytest.fixture
def gui_env(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    sys.path.insert(0, ROOT)
    yield


def _run_gui(tmp_path, script, control_delay=("0", "0")):
    """Run the real GUI loop in this thread while `script(gui, click)` drives it from another."""
    import importlib

    import pygame
    app = importlib.import_module("app")
    from sine_gui import SineGUI

    parser_args = ["--base-dir", str(tmp_path), "gui", "--windowed", "--control-delay", *control_delay, *FAST]
    args = _parse(app, parser_args)
    gui = SineGUI(fullscreen=False)
    gui.controller = app.Controller(gui, args)
    errors = []

    def click(x, y):
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(int(x), int(y)), button=1))

    def driver():
        try:
            script(gui, click)
        except Exception as e:  # surface driver failures in the test
            errors.append(e)
            gui.running = False

    t = threading.Thread(target=driver, daemon=True)
    t.start()
    gui.run()
    t.join(5)
    assert not errors, errors
    assert gui._closed
    return gui


def _parse(app, argv):
    captured = {}

    def fake_gui(args):
        captured["args"] = args
    orig = app.cmd_gui
    app.cmd_gui = fake_gui
    try:
        app.main(argv)
    finally:
        app.cmd_gui = orig
    return captured["args"]


def _wait(cond, timeout=30):
    t = time.time()
    while time.time() - t < timeout:
        if cond():
            return True
        time.sleep(0.1)
    return False


def test_gui_stop_button_saves_session(tmp_path, gui_env):
    def script(gui, click):
        press(gui, click, "connection")
        press(gui, click, "start")
        press(gui, click, "okay")
        assert _wait(lambda: gui.mode == "session")
        time.sleep(3.0)
        assert gui.display == "wave"
        press(gui, click, "stop")                 # arms
        time.sleep(0.3)
        press(gui, click, "stop")                 # confirms
        back_to_idle(gui, click)
        assert "Connection" in gui.summary
        gui.running = False

    _run_gui(tmp_path, script)
    d = only_session(tmp_path)
    meta = json.load(open(os.path.join(d, "meta.json")))
    assert meta["status"] == "stopped" and meta["config"]["session_type"] == "connection"
    rows = ledger_rows(tmp_path)
    assert len(rows) == 1 and rows[0]["status"].startswith("stopped")


def test_gui_quit_mid_session_still_saves(tmp_path, gui_env):
    def script(gui, click):
        press(gui, click, "sham")
        press(gui, click, "start")
        press(gui, click, "okay")
        assert _wait(lambda: gui.mode == "session")
        time.sleep(2.5)
        import pygame
        pygame.event.post(pygame.event.Event(pygame.QUIT))  # window closed mid-session

    _run_gui(tmp_path, script)
    d = only_session(tmp_path)
    assert os.path.exists(os.path.join(d, "results.json"))
    rows = ledger_rows(tmp_path)
    assert len(rows) == 1 and rows[0]["condition"] == "sham"
    assert rows[0]["status"].startswith("stopped")


def test_gui_play_session_is_saved_but_never_counted(tmp_path, gui_env):
    base = tmp_path / "sessions"
    play = tmp_path / "sessions-play"

    def script(gui, click):
        press(gui, click, "connection")
        press(gui, click, "sham")
        assert _wait(lambda: gui.sham)
        press(gui, click, "play")               # play and control exclude each other
        assert _wait(lambda: gui.play and not gui.sham)
        press(gui, click, "real")               # back to a session that counts
        assert _wait(lambda: not gui.play and not gui.sham)
        press(gui, click, "play")
        assert _wait(lambda: gui.play)
        press(gui, click, "start")
        press(gui, click, "okay")
        assert _wait(lambda: gui.mode == "session")
        back_to_idle(gui, click, timeout=60)
        assert "play, not counted" in gui.summary and "sessions-play/" in gui.summary
        gui.running = False

    _run_gui(base, script)
    d = only_session(play)
    assert d.endswith("_play")
    for f in ("results.json", "reads.bin", "session.png", "exploratory.json"):
        assert os.path.exists(os.path.join(d, f)), f
    assert os.listdir(base) == []                # nothing at all in the real record
    assert os.path.exists(play / "play_ledger.csv")

    # Finalizing it again by hand, even from inside the real folder, must not count it.
    moved = base / os.path.basename(d)
    os.rename(d, moved)
    os.remove(moved / "results.json")
    app = [sys.executable, os.path.join(ROOT, "app.py"), "--base-dir", str(base)]
    subprocess.run(app + ["analyze", str(moved)], check=True, capture_output=True, timeout=120)
    assert (moved / "results.json").exists()
    assert ledger_rows(base) == []


def test_play_does_not_change_the_protocol(tmp_path):
    """Same blocks, statistic and config hash as a real session; reports stay apart."""
    base = tmp_path / "sessions"
    app = [sys.executable, os.path.join(ROOT, "app.py"), "--base-dir", str(base)]
    for extra in ([], ["--play"]):
        out = subprocess.run(app + ["run", "--type", "intention", *FAST, *extra],
                             capture_output=True, text=True, timeout=120)
        assert out.returncode == 0, out.stderr
    real = json.load(open(os.path.join(only_session(base), "meta.json")))
    play = json.load(open(os.path.join(only_session(tmp_path / "sessions-play"), "meta.json")))
    assert play["play"] and not real["play"]
    assert play["config"] == real["config"] and play["config_hash"] == real["config_hash"]
    assert len(ledger_rows(base)) == 1
    out = subprocess.run(app + ["report", "--play"], capture_output=True, text=True, timeout=60).stdout
    assert "PLAY" in out and "intention   play" in out


def test_gui_instructions_come_before_anything_is_recorded(tmp_path, gui_env):
    cues = []

    def script(gui, click):
        press(gui, click, "start")
        assert _wait(lambda: gui.mode == "instructions")
        time.sleep(1)
        assert os.listdir(tmp_path) == []        # no session exists yet
        press(gui, click, "back")
        back_to_idle(gui, click)
        press(gui, click, "start")
        press(gui, click, "okay")
        assert _wait(lambda: gui.mode == "session")
        while gui.mode == "session":
            seen = (gui.cue, gui.cue_dim, gui.cue_center)
            if gui.cue and (not cues or cues[-1] != seen):
                cues.append(seen)
            time.sleep(0.02)
        back_to_idle(gui, click)
        gui.running = False

    _run_gui(tmp_path, script)
    meta = json.load(open(os.path.join(only_session(tmp_path), "meta.json")))
    assert "use your intention to move the line up or down" in meta["instructions"]
    assert meta["instructions"].endswith("Takes about 1 minute.")
    # Whatever the first block is, the session opens with a countdown in the middle.
    first, _, where = cues[0]
    assert where == "countdown" and first.startswith(("STARTING in ", "AIM HIGH in ", "AIM LOW in "))
    for cue, dim, where in cues:
        if cue == "REST":                        # quiet, alone in the middle, no countdown
            assert dim and where == "rest"
        elif cue in ("AIM HIGH", "AIM LOW"):     # the block itself: cue in the corner, line showing
            assert not dim and where == ""
        else:
            assert dim and where == "countdown"
            assert cue.rsplit(" ", 1)[0] in ("STARTING in", "AIM HIGH in", "AIM LOW in")
            assert cue.rsplit(" ", 1)[1].isdigit()
    shown = {c for c, _, _ in cues}
    assert "REST" in shown and any(" in " in c for c in shown)
    starting = [i for i, (c, _, _) in enumerate(cues) if c.startswith("STARTING")]
    assert all(cues[i + 1][0].startswith(("STARTING", "REST")) for i in starting)


def test_gui_control_session_starts_by_itself_after_a_delay(tmp_path, gui_env):
    def script(gui, click):
        press(gui, click, "sham")
        press(gui, click, "start")
        press(gui, click, "okay")
        assert _wait(lambda: gui.mode == "waiting")
        press(gui, click, "cancel")              # changed my mind: nothing may be left behind
        back_to_idle(gui, click)
        assert os.listdir(tmp_path) == [] and "cancelled" in gui.summary
        press(gui, click, "start")
        press(gui, click, "okay")
        assert _wait(lambda: gui.mode == "waiting")
        time.sleep(1.5)
        assert gui.mode == "waiting" and os.listdir(tmp_path) == []   # not recording yet
        assert _wait(lambda: gui.mode == "session", timeout=10)        # starts with nobody touching it
        back_to_idle(gui, click, timeout=60)
        gui.running = False

    _run_gui(tmp_path, script, control_delay=("2", "3"))
    meta = json.load(open(os.path.join(only_session(tmp_path), "meta.json")))
    assert meta["status"] == "complete" and 2 <= meta["start_delay_s"] <= 3
    assert "It starts by itself" in meta["instructions"]
    rows = ledger_rows(tmp_path)
    assert len(rows) == 1 and rows[0]["condition"] == "sham" and rows[0]["status"] == "complete"


def test_gui_intention_trace_display(tmp_path, gui_env):
    seen = {}

    def script(gui, click):
        assert gui.session_type == "intention" and "display" not in gui.buttons
        press(gui, click, "start")
        press(gui, click, "okay")
        assert _wait(lambda: gui.mode == "session")
        assert gui.display == "trace"
        # Wait until an aimed block has drawn a trace
        assert _wait(lambda: gui.trace is not None and len(gui.trace) > 5 and gui.aim != 0, timeout=20)
        seen["aim"] = gui.aim
        seen["frac"] = gui.block_frac
        back_to_idle(gui, click, timeout=60)  # session runs to completion
        gui.running = False

    _run_gui(tmp_path, script)
    assert seen["aim"] in (1, -1) and 0 < seen["frac"] <= 1
    d = only_session(tmp_path)
    meta = json.load(open(os.path.join(d, "meta.json")))
    assert meta["config"]["feedback"] == "trace" and meta["status"] == "complete"
    rows = ledger_rows(tmp_path)
    assert len(rows) == 1 and rows[0]["feedback"] == "trace"


def back_to_idle(gui, click, timeout=30):
    """Wait for the start screen, tapping Okay on a session's summary screen on the way."""
    assert _wait(lambda: gui.mode in ("summary", "idle"), timeout=timeout)
    if gui.mode == "summary":
        assert gui.summary_info["title"] and gui.summary_info["note"]
        press(gui, click, "okay")
    assert _wait(lambda: gui.mode == "idle")


def press(gui, click, name, timeout=10):
    """Click the centre of a button the GUI drew in its latest frame."""
    assert _wait(lambda: name in gui.buttons, timeout=timeout), f"no {name} button"
    r = gui.buttons[name]
    click(r.centerx, r.centery)
    time.sleep(0.3)


def test_gui_close_display_is_idempotent(gui_env):
    from sine_gui import SineGUI
    g = SineGUI(fullscreen=False)
    g._close_display()
    g._close_display()  # the original bug: AttributeError on _closed


def test_summary_gives_odds_against_chance():
    from dualrng.summary import odds_text, session_summary
    assert odds_text(0.133) == "7:1" and odds_text(0.05) == "19:1" and odds_text(0.0005) == "1,999:1"
    base = {"session_type": "connection", "condition": "real", "status": "complete"}
    info = session_summary({**base, "primary": {"statistic": 0.02, "p": 0.133}}, hits=4, active_blocks=6)
    assert info["title"] == "Session complete"
    assert info["lines"] == ["Your generators moved together more during CONNECT than during REST.",
                             "Odds against chance: 7:1 (p = 0.13)"]
    assert info["tally"] == "Blocks together: 4, apart: 0, of 6"
    assert info["note"] == "This session counts toward your results."
    less = session_summary({**base, "primary": {"statistic": -0.02, "p": 0.8}})
    assert "less during CONNECT" in less["lines"][0] and "more often than not" in less["lines"][1]
    sham = session_summary({**base, "condition": "sham", "primary": {"statistic": 0.01, "p": 0.3}}, 0, 0)
    assert sham["lines"][0].startswith("The generators") and not sham["tally"]
    play = session_summary({**base, "play": True, "status": "stopped", "primary": None})
    assert play["title"].endswith("stopped early") and "not counted" in play["note"]
    assert play["lines"] == ["Not enough was recorded for a result."]
    assert session_summary({**base, "primary": None})["note"] == "Nothing is added to your results."


def test_connection_feedback_is_measured_from_the_usual_coupling(gui_env):
    """Independent generators are *more* together than this hardware usually is, so the live
    value must come out positive by the built-in coupling, and the colours must follow the sign."""
    import numpy as np
    from dualrng import live
    plan = [{"index": 0, "label": "REST", "start": 0.0, "end": 10.0},
            {"index": 1, "label": "CONNECT", "start": 10.0, "end": 40.0}]
    rng = np.random.default_rng(4)
    zs = []
    for _ in range(40):
        lf = live.LiveFeedback("/nonexistent", "connection", plan)
        assert lf.usual_coupling() == live.HARDWARE_COUPLING
        for k in range(4000):
            t = k * 0.01
            lf._add(t, t + 0.009, 1024, int(rng.binomial(1024, 0.486)), int(rng.binomial(1024, 0.503)))
        assert lf.block_z(0) is None                       # REST blocks show nothing
        zs.append(lf.block_z(1))
    expect = -live.HARDWARE_COUPLING * np.sqrt(3000)       # about +1.0
    assert abs(np.mean(zs) - expect) < 0.5 and 0.7 < np.std(zs) < 1.3

    from app import tally_color
    from sine_gui import SineGUI
    g = SineGUI(fullscreen=False)
    gray, white, violet = g.theme.color("gray"), g.theme.color("white"), g.theme.color("lightviolet")
    assert g.coherence_color(0.0) == gray
    assert g.coherence_color(1.0) == white and g.coherence_color(-1.0) == violet
    assert g.calculate_y(100, 1.0, 0.8) == g.calculate_y(100, 1.0, -0.8)   # same shape either way
    assert tally_color(g.theme, 1.2) == g.theme.color("orange")
    assert tally_color(g.theme, -1.2) == g.theme.color("blue")
    assert tally_color(g.theme, -2.5) == violet
