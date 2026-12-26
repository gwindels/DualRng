"""The short instructions shown before a GUI session starts.

The text is part of what a participant experiences, so each session's
meta.json records exactly what was shown.
"""
from __future__ import annotations

REST = ("REST", "Let go and relax. There is nothing to do.")


def instructions(session_type: str, sham: bool, feedback: str, minutes: int = 0) -> dict:
    """{"title", "steps": [(cue, what to do)], "note", "duration"} for one kind of session.

    Each cue is the word the session screen shows while that step applies.
    """
    info = _instructions(session_type, sham, feedback)
    info["duration"] = f"Takes about {minutes} minute{'' if minutes == 1 else 's'}." if minutes else ""
    return info


def _instructions(session_type: str, sham: bool, feedback: str) -> dict:
    if sham:
        return {"title": "Control session",
                "steps": [("CONTROL", "Nobody takes part in this session.")],
                "note": "Tap Okay, then leave the room until it finishes."}
    if session_type == "connection":
        return {"title": "Connection session",
                "steps": [("CONNECT", "Feel your connection with each other."), REST],
                "note": "The calmer, flatter and brighter the wave, the better."}
    if feedback == "trace":
        return {"title": "Intention session",
                "steps": [("AIM HIGH", "Use your intention to move the line up."),
                          ("AIM LOW", "Use your intention to move the line down."), REST],
                "note": "The arrow shows which way to aim."}
    return {"title": "Intention session",
            "steps": [("AIM HIGH", "Intend for the numbers to run high."),
                      ("AIM LOW", "Intend for the numbers to run low."), REST],
            "note": "The calmer, flatter and brighter the wave, the better."}


def as_text(info: dict) -> str:
    return "\n".join([info["title"]] + [f"{cue}: {text}" for cue, text in info["steps"]]
                     + [info["note"]] + ([info["duration"]] if info.get("duration") else []))
