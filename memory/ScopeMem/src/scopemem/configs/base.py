import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scopemem.profiles import normalize_profile_name, profile_defaults


def safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "").strip())
    cleaned = cleaned.replace("-", "_")
    return cleaned[:96] or "sample"


def default_llm_provider() -> str:
    return os.getenv("SCOPEMEM_LLM_PROVIDER", "ollama").strip().lower()


def default_llm_model() -> str | None:
    return os.getenv("SCOPEMEM_MODEL")


def default_answer_timeout_s() -> float:
    return float(os.getenv("SCOPEMEM_TIMEOUT", "180"))


def default_embedding_provider() -> str:
    return os.getenv("SCOPEMEM_EMBEDDING_PROVIDER", "ollama").strip().replace("-", "_").lower()


def default_embedding_model() -> str:
    configured = os.getenv("SCOPEMEM_EMBEDDING_MODEL")
    if configured:
        return configured
    if default_embedding_provider() == "ollama":
        return "nomic-embed-text"
    return "sentence-transformers/all-mpnet-base-v2"


def default_embedding_dims() -> int:
    return int(os.getenv("SCOPEMEM_EMBEDDING_DIMS", "768"))


@dataclass(frozen=True)
class ScopeMemConfig:
    sample_id: str
    run_dir: Path
    store_dir: Path
    jsonl_path: Path
    qdrant_path: Path
    collection_name: str
    sample_index: int = 0
    profile: str = "balanced"
    top_k: int = 30
    search_candidate_k: int = 64
    answer_top_k: int = 18
    answer_review_mode: str = "gate"
    session_workers: int = 8
    add_batch_size: int = 16
    embedding_provider: str = field(default_factory=default_embedding_provider)
    embedding_model: str = field(default_factory=default_embedding_model)
    embedding_dims: int = field(default_factory=default_embedding_dims)
    llm_provider: str = field(default_factory=default_llm_provider)
    llm_model: str | None = field(default_factory=default_llm_model)
    answer_memory_max_chars: int = 3000
    answer_timeout_s: float = field(default_factory=default_answer_timeout_s)
    answer_review_timeout_s: float = 25.0
    llm_max_concurrency: int = 2
    chat_max_retries: int = 1
    strategy_name: str = "hybrid_epic_temporal_v1"
    store_episodic_chunks: bool = True
    enable_canonical_reflection: bool = True
    enable_inferential_reflection: bool = True
    enable_cross_session_reflection: bool = True
    enable_entity_state_reflection: bool = True
    enable_multidim_reflection: bool = True
    enable_search_ready_reflection: bool = False
    enable_answer_contract_reflection: bool = False
    enable_contradiction_guard_reflection: bool = False
    enable_temporal_event_contract: bool = True
    enable_commonsense_alias_contract: bool = True
    enable_entity_set_count_contract: bool = True
    enable_light_aggregation: bool = False
    enable_query_variants: bool = True
    enable_contract_injection: bool = True
    enable_hybrid_rerank: bool = True
    enable_evidence_selection: bool = True
    enable_answer_review: bool = True
    enable_local_answer_refine: bool = True
    replace_similar_on_add: bool = False
    replace_similarity_threshold: float = 0.95
    answer_context_top_k: int = 16
    review_context_top_k: int = 8
    review_memory_max_chars: int = 450
    other_speaker_answer_context_top_k: int = 8
    answer_episodic_max_items: int = 2
    review_episodic_max_items: int = 1
    answer_contract_evidence_max_chars: int = 360
    review_contract_evidence_max_chars: int = 180
    cross_session_source_limit: int = 120
    search_ready_source_limit: int = 120
    reflection_source_text_limit: int = 240

    @classmethod
    def for_sample(
        cls,
        sample_id: str,
        *,
        run_dir: str | Path,
        sample_index: int = 0,
        top_k: int = 30,
        session_workers: int = 8,
        collection_prefix: str = "scopemem",
        profile: str = "balanced",
        **overrides: Any,
    ) -> "ScopeMemConfig":
        run_dir = Path(run_dir)
        store_dir = Path(overrides.pop("store_dir", run_dir / "stores" / str(sample_id)))
        safe_sample_id = safe_name(sample_id)
        collection_name = overrides.pop("collection_name", f"{collection_prefix}_{safe_sample_id}")
        jsonl_path = Path(overrides.pop("jsonl_path", store_dir / "memories.jsonl"))
        qdrant_path = Path(overrides.pop("qdrant_path", store_dir / "qdrant"))
        profile_name = normalize_profile_name(profile)
        resolved = profile_defaults(profile_name)
        resolved.update(overrides)
        return cls(
            sample_id=str(sample_id),
            run_dir=run_dir,
            store_dir=store_dir,
            jsonl_path=jsonl_path,
            qdrant_path=qdrant_path,
            collection_name=collection_name,
            sample_index=sample_index,
            profile=profile_name,
            top_k=top_k,
            session_workers=session_workers,
            **resolved,
        )

    def public_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "profile": self.profile,
            "collection_name": self.collection_name,
            "jsonl_path": str(self.jsonl_path),
            "qdrant_path": str(self.qdrant_path),
            "top_k": self.top_k,
            "search_candidate_k": self.search_candidate_k,
            "answer_top_k": self.answer_top_k,
            "embedding_provider": self.embedding_provider,
            "embedding_model": self.embedding_model,
            "embedding_dims": self.embedding_dims,
            "replace_similar_on_add": self.replace_similar_on_add,
            "replace_similarity_threshold": self.replace_similarity_threshold,
        }
