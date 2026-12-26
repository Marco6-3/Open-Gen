"""Dynamic model discovery and reference baseline wrappers for Exp015."""

from __future__ import annotations

from exp015.models.registry import (
    AGENT_MODULES,
    REFERENCE_SPECS,
    ReferenceModelWrapper,
    build_exp015_model,
    build_registered_model,
    discover_registry,
    get_model_spec,
    list_novel_candidates,
    list_reference_models,
    list_registered_models,
    validate_all_registered_models,
)

__all__ = [
    "AGENT_MODULES",
    "REFERENCE_SPECS",
    "ReferenceModelWrapper",
    "build_exp015_model",
    "build_registered_model",
    "discover_registry",
    "get_model_spec",
    "list_novel_candidates",
    "list_reference_models",
    "list_registered_models",
    "validate_all_registered_models",
]
