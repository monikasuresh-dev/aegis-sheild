"""Evidence fusion: a transparent weighted sum in log-odds units, gated by each cue's reliability.

No cue is allowed to speak without clean data (reliability 0 contributes nothing), no result is ever
"authentic" (only "no synthetic cues found"), and the verdict states how much usable evidence stood behind it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Log-odds weight at full suspicion and full reliability. Informed by the measured separability of each cue
# (see docs/EVALUATION.md); "strong" needs two independent cues; the pulse cue stays small because it fails on compressed or moving video.
WEIGHTS = {"neural": 1.8, "resolution": 0.8, "lipsync": 0.6, "blink": 0.6, "pulse": 0.5, "voice": 0.0}

LABELS = {
    "pulse": "Skin-colour pulse", "blink": "Blinking", "lipsync": "Lip-sync", "resolution": "Face vs. scene detail",
    "neural": "Neural face check", "voice": "Voice anti-spoofing (experimental)",
}


@dataclass
class CueReading:
    name: str
    suspicion: float = 0.0          # -1 (consistent with a live person) .. +1 (synthetic-looking)
    reliability: float = 0.0        # 0 (no usable data) .. 1
    note: str = ""
    value: dict | float | None = None

    def to_dict(self) -> dict:
        w = WEIGHTS.get(self.name, 0.0)
        return {"name": self.name, "label": LABELS.get(self.name, self.name),
                "suspicion": round(float(self.suspicion), 3), "reliability": round(float(self.reliability), 3),
                "weight": w, "counted": bool(w > 0 and self.reliability > 0.15),
                "contribution": round(float(w * self.reliability * self.suspicion), 3),
                "note": self.note, "value": self.value}


def _score(cues: dict) -> tuple[float, float]:
    total_w = sum(w for w in WEIGHTS.values())
    s = ev = 0.0
    for k, c in cues.items():
        if c is None:
            continue
        w = WEIGHTS.get(k, 0.0)
        s += w * c.reliability * c.suspicion
        ev += w * c.reliability
    return s, ev / total_w


def fuse(cues: dict, quick: bool = False, elapsed: float | None = None):
    """quick=True -> a single number in [-1, 1] for the timeline. Otherwise the verdict dictionary.

    ``elapsed`` is how many seconds of this clip/session have been seen so far. Early on, the bar for a
    call stays strict (a cue that briefly looks confident is not enough). The bar does NOT get easier to
    read "fake" with time -- a fake is a fake the moment the evidence is there, no patience required. It
    DOES get easier to read "clear" / fewer independent cues as time passes with nothing bad turning up,
    because "no cue has caught anything yet" becomes better evidence of absence the longer it holds, and a
    system that can run two minutes of clean video and still only say "inconclusive" is not useful. By
    ``settle_s`` seconds in, a single corroborated, reliable cue is enough to settle it either way.
    """
    s, evidence = _score(cues)
    if quick:
        return float(np.tanh(s / 2.0))
    settle_s = 30.0
    ramp = float(np.clip((elapsed - 10.0) / (settle_s - 10.0), 0.0, 1.0)) if elapsed is not None else 0.0
    evidence_floor = 0.15 - 0.08 * ramp           # 0.15 -> 0.07: easier to leave "no usable evidence yet"
    clear_evidence_req = 0.5 - 0.25 * ramp         # 0.5 -> 0.25
    clear_cues_req = 2 if ramp < 1.0 else 1        # after settle_s, one steady reliable cue is enough

    reliable = lambda c: c is not None and c.reliability > 0.15
    if evidence < evidence_floor:
        band, headline = "inconclusive", "Not enough clean evidence to say either way."
    elif s >= 1.3 and sum(1 for c in cues.values() if reliable(c) and WEIGHTS.get(c.name, 0) * c.reliability * c.suspicion >= 0.2) >= 2:
        band, headline = "strong", "Several independent cues point to synthetic or manipulated media."
    elif s >= 0.45:
        band, headline = "suspicious", "Some cues are consistent with synthetic or manipulated media."
    elif (s <= -0.6 and evidence >= clear_evidence_req
          and sum(1 for c in cues.values() if reliable(c) and c.suspicion < -0.15) >= clear_cues_req):
        band, headline = "clear", "No synthetic cues found."
    else:
        band, headline = "inconclusive", "The cues do not agree strongly enough to call it either way."

    items = [c for c in cues.values() if c is not None]
    counted = [c for c in items if WEIGHTS.get(c.name, 0) > 0 and c.reliability > 0.15]
    top = sorted(counted, key=lambda c: -abs(WEIGHTS[c.name] * c.reliability * c.suspicion))
    reasons = [f"{LABELS.get(c.name, c.name)}: {c.note}" for c in top[:3] if abs(c.suspicion) > 0.2]
    caveats = ["A clean result never proves a video is authentic. Verify through a second channel before acting on anything high-stakes."]
    if evidence < 0.5:
        caveats.append("Evidence quality is low: face too small, too short, too compressed, or turned away.")
    dead = [LABELS[c.name] for c in items if WEIGHTS.get(c.name, 0) > 0 and c.reliability <= 0.15]
    if dead:
        caveats.append("Not usable here: " + ", ".join(dead) + ".")
    if band in ("clear", "suspicious") and len(counted) == 1 and counted[0].name == "neural":
        caveats.append("This call rests on the neural classifier alone, which is trained on specific face-swap methods "
                        "and can be wrong — confidently — on a generation method it has not seen. Treat a solo neural "
                        "reading as a lead, not a verdict, until another cue corroborates it.")
    if band == "clear" and clear_cues_req == 1:
        caveats.append(f"Settled on one steady cue after {elapsed:.0f}s with nothing else contradicting it, rather than "
                        "waiting indefinitely for a second cue that this clip may never offer.")
    return {"band": band, "headline": headline, "score": round(float(s), 2), "evidence": round(float(evidence), 2),
            "reasons": reasons, "caveats": caveats}