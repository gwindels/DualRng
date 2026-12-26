"""The short instructions shown before a GUI session starts.

The text is part of what a participant experiences, so each session's
meta.json records exactly what was shown.
"""
from __future__ import annotations

REST = "When you see REST, relax your mind."


def instructions(session_type: str, sham: bool, minutes: int = 0, delay_minutes: tuple = (0, 0)) -> dict:
    """{"title", "lines": [sentence, ...], "note", "duration"} for one kind of session."""
    if sham:
        lo, hi = delay_minutes
        if hi > 0:
            when = f"{lo:g} to {hi:g}" if lo != hi else f"{hi:g}"
            leave = f"Tap Okay, then leave. It starts by itself {when} minutes later."
        else:
            leave = "Tap Okay, then leave the room until it finishes."
        info = {"title": "Control session", "lines": ["No one takes part in this session.", leave], "note": ""}
    elif session_type == "connection":
        info = {"title": "Connection session",
                "lines": ["When prompted to connect, pay attention to the other person's presence "
                          "and how it feels.", REST],
                "note": "The calmer and flatter the wave, the better."}
    else:
        info = {"title": "Intention session",
                "lines": ["When prompted, use your intention to move the line up or down.", REST],
                "note": ""}
    info["duration"] = f"Takes about {minutes} minute{'' if minutes == 1 else 's'}." if minutes else ""
    if sham and delay_minutes[1] > 0 and minutes:
        info["duration"] = info["duration"][:-1] + " once it starts."
    return info


def as_text(info: dict) -> str:
    return "\n".join(part for part in [info["title"], *info["lines"], info["note"], info["duration"]] if part)
