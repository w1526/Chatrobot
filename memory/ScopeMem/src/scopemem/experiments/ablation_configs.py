from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AblationVariant:
    name: str
    description: str
    profile: str
    config_overrides: dict[str, Any]
    group: str = "construction"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "profile": self.profile,
            "group": self.group,
            "config_overrides": dict(self.config_overrides),
        }


_NO_REFLECTION = {
    "enable_canonical_reflection": False,
    "enable_inferential_reflection": False,
    "enable_cross_session_reflection": False,
    "enable_entity_state_reflection": False,
    "enable_multidim_reflection": False,
    "enable_search_ready_reflection": False,
    "enable_answer_contract_reflection": False,
    "enable_contradiction_guard_reflection": False,
}

_ALL_REFLECTION = {
    "enable_canonical_reflection": True,
    "enable_inferential_reflection": True,
    "enable_cross_session_reflection": True,
    "enable_entity_state_reflection": True,
    "enable_multidim_reflection": True,
}

_NO_LOCAL_CONTRACTS = {
    "enable_temporal_event_contract": False,
    "enable_commonsense_alias_contract": False,
    "enable_entity_set_count_contract": False,
}

_LOCAL_CONTRACTS = {
    "enable_temporal_event_contract": True,
    "enable_commonsense_alias_contract": True,
    "enable_entity_set_count_contract": True,
}

CONSTRUCTION_ABLATIONS: tuple[AblationVariant, ...] = (
    AblationVariant(
        name="joint_session_only",
        description="Session-level extraction only; no episodic chunks, reflection, or local contracts.",
        profile="balanced",
        config_overrides={
            "store_episodic_chunks": False,
            **_NO_REFLECTION,
            **_NO_LOCAL_CONTRACTS,
            "enable_light_aggregation": False,
        },
    ),
    AblationVariant(
        name="episodic_only",
        description="Session extraction plus raw episodic chunks; no reflection or local contracts.",
        profile="balanced",
        config_overrides={
            "store_episodic_chunks": True,
            **_NO_REFLECTION,
            **_NO_LOCAL_CONTRACTS,
            "enable_light_aggregation": False,
        },
    ),
    AblationVariant(
        name="reflection_only",
        description="Session extraction, episodic chunks, and core reflection; no local contracts.",
        profile="balanced",
        config_overrides={
            "store_episodic_chunks": True,
            **_ALL_REFLECTION,
            "enable_search_ready_reflection": False,
            "enable_answer_contract_reflection": False,
            "enable_contradiction_guard_reflection": False,
            **_NO_LOCAL_CONTRACTS,
            "enable_light_aggregation": False,
        },
    ),
    AblationVariant(
        name="reflection_contracts",
        description="Core reflection plus temporal, alias, and entity-set-count local contracts.",
        profile="balanced",
        config_overrides={
            "store_episodic_chunks": True,
            **_ALL_REFLECTION,
            "enable_search_ready_reflection": False,
            "enable_answer_contract_reflection": False,
            "enable_contradiction_guard_reflection": False,
            **_LOCAL_CONTRACTS,
            "enable_light_aggregation": False,
        },
    ),
    AblationVariant(
        name="full_reflection_contracts",
        description="All reflection stages, search-ready memories, guard contracts, and local contracts.",
        profile="full",
        config_overrides={
            "store_episodic_chunks": True,
            **_ALL_REFLECTION,
            "enable_search_ready_reflection": True,
            "enable_answer_contract_reflection": True,
            "enable_contradiction_guard_reflection": True,
            **_LOCAL_CONTRACTS,
            "enable_light_aggregation": True,
        },
    ),
)

RETRIEVAL_ABLATIONS: tuple[AblationVariant, ...] = (
    AblationVariant(
        name="retrieval_plain",
        description="Balanced construction with direct vector retrieval only.",
        profile="balanced",
        group="retrieval",
        config_overrides={
            "enable_query_variants": False,
            "enable_contract_injection": False,
            "enable_hybrid_rerank": False,
            "enable_evidence_selection": False,
            "enable_local_answer_refine": False,
            "enable_answer_review": False,
        },
    ),
    AblationVariant(
        name="retrieval_variants",
        description="Direct retrieval plus query variants; no contract injection or hybrid rerank.",
        profile="balanced",
        group="retrieval",
        config_overrides={
            "enable_query_variants": True,
            "enable_contract_injection": False,
            "enable_hybrid_rerank": False,
            "enable_evidence_selection": False,
            "enable_local_answer_refine": False,
            "enable_answer_review": False,
        },
    ),
    AblationVariant(
        name="retrieval_contracts",
        description="Query variants plus contract injection; no hybrid rerank or answer review.",
        profile="balanced",
        group="retrieval",
        config_overrides={
            "enable_query_variants": True,
            "enable_contract_injection": True,
            "enable_hybrid_rerank": False,
            "enable_evidence_selection": False,
            "enable_local_answer_refine": False,
            "enable_answer_review": False,
        },
    ),
    AblationVariant(
        name="retrieval_full",
        description="Balanced construction with the full retrieval and answering policy.",
        profile="balanced",
        group="retrieval",
        config_overrides={
            "enable_query_variants": True,
            "enable_contract_injection": True,
            "enable_hybrid_rerank": True,
            "enable_evidence_selection": True,
            "enable_local_answer_refine": True,
            "enable_answer_review": True,
        },
    ),
)

ABLATION_GROUPS: dict[str, tuple[AblationVariant, ...]] = {
    "construction": CONSTRUCTION_ABLATIONS,
    "retrieval": RETRIEVAL_ABLATIONS,
    "all": CONSTRUCTION_ABLATIONS + RETRIEVAL_ABLATIONS,
}


def available_ablation_groups() -> tuple[str, ...]:
    return tuple(sorted(ABLATION_GROUPS))


def available_ablation_variants(group: str = "construction") -> tuple[AblationVariant, ...]:
    try:
        return ABLATION_GROUPS[group]
    except KeyError as exc:
        known = ", ".join(available_ablation_groups())
        raise ValueError(f"Unknown ablation group: {group}. Available groups: {known}") from exc


def select_ablation_variants(names: str | None = None, *, group: str = "construction") -> list[AblationVariant]:
    variants = list(available_ablation_variants(group))
    if not names:
        return variants

    by_name = {variant.name: variant for variant in available_ablation_variants("all")}
    selected = []
    unknown = []
    seen = set()
    for raw_name in names.split(","):
        name = raw_name.strip()
        if not name:
            continue
        variant = by_name.get(name)
        if variant is None:
            unknown.append(name)
            continue
        if variant.name not in seen:
            selected.append(variant)
            seen.add(variant.name)

    if unknown:
        known = ", ".join(sorted(by_name))
        raise ValueError(f"Unknown ablation variant(s): {', '.join(unknown)}. Available variants: {known}")
    if not selected:
        raise ValueError("At least one ablation variant must be selected")
    return selected
