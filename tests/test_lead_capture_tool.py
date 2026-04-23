from __future__ import annotations

import pytest

from tools.lead_capture import LeadCaptureManager


def test_lead_capture_collects_and_marks_complete() -> None:
    manager = LeadCaptureManager()

    manager.update(name="Jeevan")
    manager.update(email="jeevan@example.com")
    state = manager.update(platform="YouTube")

    assert state.name == "Jeevan"
    assert state.email == "jeevan@example.com"
    assert state.platform == "YouTube"
    assert state.captured is True
    assert state.missing_fields == []


def test_lead_capture_rejects_invalid_email() -> None:
    manager = LeadCaptureManager()

    with pytest.raises(ValueError, match="Invalid email format"):
        manager.update(email="invalid-email")
