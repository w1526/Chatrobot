"""Compatibility wrapper for the fixed intent contract.

The legacy codebase imports from `cognitive_module.intent`, so this module
simply re-exports the new fixed-schema contract from `intent_contract`.
"""
from __future__ import annotations

from .intent_contract import *  # noqa: F401,F403
from .intent_contract import __all__ as _CONTRACT_ALL


IntentSlotResult = IntentDetectionResult


__all__ = list(_CONTRACT_ALL) + ["IntentSlotResult"]
