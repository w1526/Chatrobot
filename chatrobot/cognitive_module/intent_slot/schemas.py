"""Legacy schema alias for the fixed intent contract."""
from __future__ import annotations

from ..intent_contract import IntentDetectionResult


IntentSlotResult = IntentDetectionResult

__all__ = ["IntentSlotResult", "IntentDetectionResult"]
