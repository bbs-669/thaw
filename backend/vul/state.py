"""Understanding state: what the user said vs what the model guessed, with evidence and corrections."""
import re
from dataclasses import dataclass, field, asdict


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


@dataclass
class Claim:
    id: str
    text: str
    origin: str                    # user_reported | model_inferred
    evidence: list                 # verbatim quotes from the user's own turns
    alternatives: list = field(default_factory=list)
    depends_on: list = field(default_factory=list)
    status: str = "unverified"     # unverified | user_confirmed | superseded | historical | needs_revalidation | unsupported
    turn: int = 0


@dataclass
class State:
    turns: list = field(default_factory=list)      # [{"role": "user"|"assistant", "text": str, optional "action": str}]
    claims: dict = field(default_factory=dict)     # id -> Claim
    counter: int = 0
    last_asked: int = -9                           # user-turn number of the last intentional probe/safety question
    # questions counts structured questioning moves (explore, explore_event, confirm, clarify, camera_check, safety_check)
    metrics: dict = field(default_factory=lambda: {"inferred": 0, "unsupported": 0, "corrections": 0, "questions": 0})
    cue_asked: bool = False
    cue_rejected: bool = False
    last_camera_check_turn: int = 0
    explored_events: list = field(default_factory=list)

    def user_turns(self) -> int:
        return sum(1 for t in self.turns if t["role"] == "user")

    def supported(self, evidence) -> bool:
        """Evidence must be a non-empty list of non-empty strings, each occurring inside one individual user message."""
        if not isinstance(evidence, list) or not evidence:
            return False
        user_msgs = [
            norm(t["text"])
            for t in self.turns
            if isinstance(t, dict) and t.get("role") == "user" and isinstance(t.get("text"), str)
        ]
        if not user_msgs:
            return False
        for q in evidence:
            if not isinstance(q, str):
                return False
            nq = norm(q)
            if not nq or not any(nq in msg for msg in user_msgs):
                return False
        return True

    def add(self, text, origin, evidence, alternatives=(), depends_on=()):
        self.counter += 1
        ok = self.supported(evidence)
        if origin == "model_inferred":
            self.metrics["inferred"] += 1
            if not ok:
                self.metrics["unsupported"] += 1
        safe_ev = list(evidence) if isinstance(evidence, list) and all(isinstance(q, str) for q in evidence) else []
        safe_alt = [a for a in alternatives if isinstance(a, str)] if isinstance(alternatives, (list, tuple)) else []
        raw_deps = depends_on if isinstance(depends_on, (list, tuple)) else ()
        deps = [d for d in raw_deps if isinstance(d, str) and d in self.claims and self.claims[d].status != "superseded"]
        c = Claim(f"C{self.counter}", text, origin, safe_ev, safe_alt, deps,
                  "unverified" if ok else "unsupported", self.user_turns())
        self.claims[c.id] = c
        return c

    def dependents(self, cid):
        out, frontier = set(), {cid}
        while frontier:
            frontier = {c.id for c in self.claims.values()
                        if set(c.depends_on) & frontier and c.id not in out and c.id != cid}
            out |= frontier
        return out

    def correct(self, target_id):
        """User rejected an inferred claim: supersede it and flag active dependents. Returns affected ids or None."""
        if not isinstance(target_id, str):
            return None
        t = self.claims.get(target_id)
        if not t or t.origin != "model_inferred":
            return None
        if t.status not in ("unverified", "user_confirmed", "needs_revalidation"):
            return None
        t.status = "superseded"
        affected = []
        for d in self.dependents(target_id):
            dep = self.claims[d]
            if dep.status in ("unverified", "user_confirmed"):
                dep.status = "needs_revalidation"
                affected.append(d)
        self.metrics["corrections"] += 1
        return sorted(affected)

    def mark_historical(self, target_id) -> bool:
        """Mark an earlier inferred guess as a past state (temporal change) without counting it as a correction."""
        if not isinstance(target_id, str):
            return False
        t = self.claims.get(target_id)
        if not t or t.origin != "model_inferred":
            return False
        if t.status not in ("unverified", "user_confirmed"):
            return False
        t.status = "historical"
        return True

    def confirm(self, cid) -> bool:
        """Explicit user confirmation of a supported, unverified, model-inferred claim."""
        if not isinstance(cid, str):
            return False
        c = self.claims.get(cid)
        if not c or c.origin != "model_inferred" or c.status != "unverified":
            return False
        if not self.supported(c.evidence):
            return False
        c.status = "user_confirmed"
        return True

    def live(self):
        return [c for c in self.claims.values() if c.status in ("unverified", "user_confirmed")]

    def to_dict(self):
        d = asdict(self)
        return d

    def to_public(self):
        return {"claims": [asdict(c) for c in self.claims.values()], "metrics": self.metrics}

    @classmethod
    def from_dict(cls, d):
        turns = d["turns"]
        raw_last_cam = d.get("last_camera_check_turn")
        legacy_asked = bool(d.get("cue_asked", False))
        if isinstance(raw_last_cam, int) and not isinstance(raw_last_cam, bool) and raw_last_cam >= 0:
            last_cam_turn = raw_last_cam
        elif legacy_asked:
            # Backward-compatible inference for older sessions that only stored cue_asked=True
            inferred_turn = 0
            u_count = 0
            for t in turns:
                if isinstance(t, dict) and t.get("role") == "user":
                    u_count += 1
                elif isinstance(t, dict) and t.get("role") == "assistant" and t.get("action") == "camera_check":
                    inferred_turn = u_count
            last_cam_turn = inferred_turn if inferred_turn > 0 else sum(
                1 for t in turns if isinstance(t, dict) and t.get("role") == "user"
            )
        else:
            last_cam_turn = 0
        s = cls(
            turns=turns,
            counter=d["counter"],
            last_asked=d["last_asked"],
            metrics=d["metrics"],
            cue_asked=legacy_asked,
            cue_rejected=bool(d.get("cue_rejected", False)),
            last_camera_check_turn=last_cam_turn,
            explored_events=[e for e in (d.get("explored_events") or []) if isinstance(e, str)],
        )
        s.claims = {k: Claim(**v) for k, v in d["claims"].items()}
        return s
