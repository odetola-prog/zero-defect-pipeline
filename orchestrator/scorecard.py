"""Persistent accountability scorecards and automated post-mortem blind-spot injection."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from schemas.contracts import DefectReport


@dataclass
class RoleScorecard:
    role: str
    reviews_completed: int = 0
    clean_end_to_end_approvals: int = 0
    escaped_defects_major: int = 0
    escaped_defects_minor: int = 0
    valid_rejections: int = 0
    false_positive_rejections: int = 0
    execution_gate_violations: int = 0
    net_points: float = 0.0
    escaped_by_category: dict[str, int] = field(default_factory=dict)
    active_thinking_level: str = "high"

    @property
    def reliability_score(self) -> float:
        total_decisions = (
            self.clean_end_to_end_approvals
            + self.valid_rejections
            + self.escaped_defects_major
            + self.escaped_defects_minor
            + self.false_positive_rejections
            + self.execution_gate_violations
        )
        if total_decisions == 0:
            return 1.0
        good = self.clean_end_to_end_approvals + self.valid_rejections
        return round(good / total_decisions, 4)


@dataclass
class PostMortemLesson:
    lesson_id: str
    role: str
    created_at: float
    caught_by: str
    defect_id: str
    defect_category: str
    guideline_clause: str
    failure_pattern: str
    mandatory_check: str
    decay_remaining_clean_runs: int = 5


class AccountabilityEngine:
    """Manages persistent scorecards (`state/scorecards.json`) and per-role post-mortem checklists."""

    def __init__(self, state_dir: Path) -> None:
        self.state_dir = state_dir
        self.scorecards_path = state_dir / "scorecards.json"
        self.postmortems_dir = state_dir / "postmortems"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.postmortems_dir.mkdir(parents=True, exist_ok=True)
        self.scorecards: dict[str, RoleScorecard] = self._load_scorecards()

    def _load_scorecards(self) -> dict[str, RoleScorecard]:
        if not self.scorecards_path.exists():
            return {}
        raw = json.loads(self.scorecards_path.read_text(encoding="utf-8"))
        out: dict[str, RoleScorecard] = {}
        for role, data in raw.items():
            data.pop("reliability_score", None)
            out[role] = RoleScorecard(**data)
        return out

    def save(self) -> None:
        serialized = {
            role: {**asdict(card), "reliability_score": card.reliability_score}
            for role, card in sorted(self.scorecards.items())
        }
        self.scorecards_path.write_text(json.dumps(serialized, indent=2) + "\n", encoding="utf-8")

    def get_card(self, role: str, default_thinking: str = "high") -> RoleScorecard:
        if role not in self.scorecards:
            self.scorecards[role] = RoleScorecard(role=role, active_thinking_level=default_thinking)
        return self.scorecards[role]

    def _postmortem_path(self, role: str) -> Path:
        return self.postmortems_dir / f"{role}.json"

    def load_lessons(self, role: str) -> list[PostMortemLesson]:
        path = self._postmortem_path(role)
        if not path.exists():
            return []
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [PostMortemLesson(**item) for item in raw]

    def _save_lessons(self, role: str, lessons: list[PostMortemLesson]) -> None:
        path = self._postmortem_path(role)
        path.write_text(
            json.dumps([asdict(lesson) for lesson in lessons], indent=2) + "\n",
            encoding="utf-8",
        )

    def record_valid_rejection(self, catcher_role: str, defects: list[DefectReport]) -> None:
        card = self.get_card(catcher_role)
        card.reviews_completed += 1
        card.valid_rejections += len(defects)
        card.net_points = round(card.net_points + 0.5 * len(defects), 2)
        self.save()

    def record_false_positive_penalty(self, role: str, count: int = 1) -> None:
        card = self.get_card(role)
        card.false_positive_rejections += count
        card.net_points = round(card.net_points - 1.5 * count, 2)
        self.save()

    def record_execution_gate_violation(self, role: str) -> None:
        card = self.get_card(role)
        card.execution_gate_violations += 1
        card.net_points = round(card.net_points - 3.0, 2)
        self._recompute_adaptation(card)
        self.save()

    def record_escaped_defects(
        self,
        *,
        caught_by: str,
        missed_by: list[str],
        defects: list[DefectReport],
    ) -> None:
        """Applies weighted false-negative penalties and generates blind-spot lessons."""
        weight = 1.0
        if caught_by == "chief_judge":
            weight = 1.5
        elif caught_by == "litmus_test":
            weight = 2.0

        for role in missed_by:
            card = self.get_card(role)
            lessons = self.load_lessons(role)
            for defect in defects:
                if defect.severity == "major":
                    card.escaped_defects_major += 1
                    penalty = 2.0 * weight
                else:
                    card.escaped_defects_minor += 1
                    penalty = 1.0 * weight
                card.net_points = round(card.net_points - penalty, 2)
                card.escaped_by_category[defect.category] = (
                    card.escaped_by_category.get(defect.category, 0) + 1
                )

                # Never create post-mortem lessons for the blind Litmus tier
                if role != "litmus_test":
                    lessons.append(
                        PostMortemLesson(
                            lesson_id=f"PM-{uuid.uuid4().hex[:8]}",
                            role=role,
                            created_at=time.time(),
                            caught_by=caught_by,
                            defect_id=defect.defect_id,
                            defect_category=defect.category,
                            guideline_clause=defect.guideline_clause,
                            failure_pattern=(
                                f"Missed {defect.severity} {defect.category} under "
                                f"{defect.guideline_clause}: {defect.expected_behavior}"
                            ),
                            mandatory_check=(
                                f"Explicitly verify clause {defect.guideline_clause} via autonomous "
                                f"edge-case execution ({defect.required_fix})."
                            ),
                            decay_remaining_clean_runs=5,
                        )
                    )
            self._recompute_adaptation(card)
            if role != "litmus_test":
                # Retain the 10 most recent active lessons
                self._save_lessons(role, lessons[-10:])
        self.save()

    def record_clean_end_to_end_rewards(
        self, roles: list[str], first_pass_author: bool = False
    ) -> None:
        """Rewards roles whose approvals cleared every remaining gate through Litmus Test."""
        for role in roles:
            card = self.get_card(role)
            card.reviews_completed += 1
            card.clean_end_to_end_approvals += 1
            bonus = 2.0 if (role == "author" and first_pass_author) else 1.0
            card.net_points = round(card.net_points + bonus, 2)

            if role != "litmus_test":
                lessons = self.load_lessons(role)
                retained: list[PostMortemLesson] = []
                for lesson in lessons:
                    lesson.decay_remaining_clean_runs -= 1
                    if lesson.decay_remaining_clean_runs > 0:
                        retained.append(lesson)
                self._save_lessons(role, retained)
        self.save()

    def format_calibration_block(self, role: str, limit: int = 5) -> str:
        """Formats active blind-spot lessons for injection into a role's system prompt.

        Always returns empty string for `litmus_test` to guarantee zero anchoring.
        """
        if role == "litmus_test":
            return ""
        lessons = self.load_lessons(role)[-limit:]
        if not lessons:
            return "None active. Maintain maximum rigor across all 5 audit passes."
        lines = []
        for idx, lesson in enumerate(lessons, start=1):
            lines.append(
                f"{idx}. [{lesson.defect_category} | {lesson.guideline_clause}] "
                f"Prior miss: {lesson.failure_pattern} "
                f"Mandatory check: {lesson.mandatory_check}"
            )
        return "\n".join(lines)

    def _recompute_adaptation(self, card: RoleScorecard) -> None:
        """Escalates reasoning effort automatically if a role accumulates escaped defects."""
        total_escaped = card.escaped_defects_major + card.escaped_defects_minor
        if total_escaped >= 2 or card.reliability_score < 0.85 or card.execution_gate_violations > 0:
            card.active_thinking_level = "xhigh"
        elif total_escaped == 1:
            card.active_thinking_level = "high"
