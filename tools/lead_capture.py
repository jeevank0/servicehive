from __future__ import annotations

import re
from dataclasses import dataclass, field


EMAIL_PATTERN = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


def mock_lead_capture(name: str, email: str, platform: str) -> None:
    print(f"Lead captured... name={name}, email={email}, platform={platform}")


@dataclass
class LeadCaptureState:
    name: str | None = None
    email: str | None = None
    platform: str | None = None
    captured: bool = False
    missing_fields: list[str] = field(default_factory=list)


class LeadCaptureManager:
    """Collect lead fields over turns and trigger capture only when complete."""

    required_fields = ("name", "email", "platform")

    def __init__(self) -> None:
        self.state = LeadCaptureState()

    def update(self, *, name: str | None = None, email: str | None = None, platform: str | None = None) -> LeadCaptureState:
        if name:
            self.state.name = name.strip()

        if email:
            normalized_email = email.strip().lower()
            if not self._is_valid_email(normalized_email):
                raise ValueError("Invalid email format")
            self.state.email = normalized_email

        if platform:
            self.state.platform = platform.strip()

        self.state.missing_fields = self._get_missing_fields()

        # Only execute the lead capture side effect once all fields are collected.
        if not self.state.missing_fields and not self.state.captured:
            mock_lead_capture(
                name=self.state.name or "",
                email=self.state.email or "",
                platform=self.state.platform or "",
            )
            self.state.captured = True

        return self.state

    def _get_missing_fields(self) -> list[str]:
        missing: list[str] = []
        if not self.state.name:
            missing.append("name")
        if not self.state.email:
            missing.append("email")
        if not self.state.platform:
            missing.append("platform")
        return missing

    @staticmethod
    def _is_valid_email(email: str) -> bool:
        return bool(EMAIL_PATTERN.match(email))


if __name__ == "__main__":
    manager = LeadCaptureManager()
    manager.update(name="Jeevan")
    manager.update(email="jeevan@example.com")
    manager.update(platform="YouTube")
