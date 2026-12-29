"""Plain-language summary shown on the GUI when a session ends.

Wording only. The numbers come from the session's pre-specified analysis; one
session rarely means much alone, so the text describes what happened and
leaves the verdict to the combined report.
"""
from __future__ import annotations

import math

DIRECTION = {
    ("connection", True): "moved together more during CONNECT than during REST.",
    ("connection", False): "moved together less during CONNECT than during REST.",
    ("intention", True): "produced more 1s in AIM HIGH blocks than in AIM LOW blocks.",
    ("intention", False): "produced fewer 1s in AIM HIGH blocks than in AIM LOW blocks.",
}

NOTES = {
    "real": "This session counts toward your results.",
    "sham": "Control session: no one took part.",
    "play": "Play session: saved, but not counted.",
}


def odds_text(p: float) -> str:
    """Odds against chance for a p-value, e.g. 0.13 -> "7:1"."""
    odds = (1.0 - p) / p
    return f"{max(1, math.floor(odds + 0.5)):,}:1"


def session_summary(result: dict, hits: int | None = None, active_blocks: int = 0, apart: int = 0) -> dict:
    """{"title", "lines", "tally", "note"} for one finished session."""
    stopped = str(result.get("status", "")).startswith("stopped")
    who = "play" if result.get("play") else ("sham" if result.get("condition") == "sham" else "real")
    info = {"title": "Session stopped early" if stopped else "Session complete",
            "lines": [], "tally": "", "note": NOTES[who]}
    p = result.get("primary")
    if not p or p.get("p") is None or p.get("statistic") is None:
        info["lines"] = ["Not enough was recorded for a result."]
        if who == "real":
            info["note"] = "Nothing is added to your results."
        return info
    subject = "The generators" if who == "sham" else "Your generators"
    stat, pv = float(p["statistic"]), float(p["p"])
    if stat == 0:
        info["lines"].append(f"{subject} behaved the same in both kinds of block.")
    else:
        info["lines"].append(f"{subject} {DIRECTION[(result.get('session_type'), stat > 0)]}")
    p_text = f"(p = {pv:.2f})" if pv >= 0.01 else f"(p = {pv:.4f})"
    if 0 < pv < 0.5:
        info["lines"].append(f"Odds against chance: {odds_text(pv)} {p_text}")
    else:
        info["lines"].append(f"Chance does this more often than not {p_text}")
    if who != "sham" and hits is not None and active_blocks:
        if result.get("session_type") == "connection":
            info["tally"] = f"Blocks together: {hits}, apart: {apart}, of {active_blocks}"
        else:
            info["tally"] = f"Blocks that went the intended way: {hits} of {active_blocks}"
    return info
