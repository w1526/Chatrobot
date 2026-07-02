"""Redis-backed persistent vector store for long-term memory."""
from __future__ import annotations

import json
import logging
from array import array
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

try:
    from redis.commands.search.field import NumericField, TagField, TextField, VectorField
    from redis.commands.search.index_definition import IndexDefinition, IndexType
    from redis.commands.search.query import Query

    REDIS_SEARCH_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - exercised in fallback/runtime health only
    NumericField = TagField = TextField = VectorField = None  # type: ignore
    IndexDefinition = IndexType = Query = None  # type: ignore
    REDIS_SEARCH_IMPORT_ERROR = str(exc)

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _decode_scalar(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore")
    return value


class RedisVectorStore:
    def __init__(
        self,
        redis_url: str,
        index_name: str,
        vector_dim: int,
        distance_metric: str = "COSINE",
    ) -> None:
        self.redis_url = (redis_url or "").strip()
        self.index_name = (index_name or "chatrobot_memories").strip() or "chatrobot_memories"
        self.vector_dim = int(vector_dim)
        self.distance_metric = (distance_metric or "COSINE").strip().upper() or "COSINE"
        self.prefix = f"{self.index_name}:"
        self.client = None
        self.index = None
        self.error = ""
        self._connected = False

    def connect(self) -> bool:
        if REDIS_SEARCH_IMPORT_ERROR:
            self.error = f"redis search import failed: {REDIS_SEARCH_IMPORT_ERROR}"
            self._connected = False
            logger.error(self.error)
            return False
        try:
            import redis  # type: ignore

            self.client = redis.Redis.from_url(self.redis_url, decode_responses=False)
            self.client.ping()
            self._connected = True
            self.error = ""
            return True
        except Exception as exc:
            self.client = None
            self.index = None
            self._connected = False
            self.error = str(exc)
            logger.exception("redis connect failed: %s", exc)
            return False

    def ensure_index(self) -> bool:
        if REDIS_SEARCH_IMPORT_ERROR:
            self.error = f"redis search import failed: {REDIS_SEARCH_IMPORT_ERROR}"
            return False
        if not self._connected and not self.connect():
            return False
        try:
            assert self.client is not None
            self.index = self.client.ft(self.index_name)
            try:
                self.index.info()
                return True
            except Exception:
                pass
            fields = [
                TagField("user_id"),
                TagField("memory_id"),
                TagField("memory_type"),
                TagField("fact_key"),
                TextField("id"),
                TextField("content"),
                NumericField("importance"),
                TextField("created_at"),
                TextField("updated_at"),
                TextField("metadata_json"),
                VectorField(
                    "embedding",
                    "FLAT",
                    {
                        "TYPE": "FLOAT32",
                        "DIM": self.vector_dim,
                        "DISTANCE_METRIC": self.distance_metric,
                    },
                ),
            ]
            definition = IndexDefinition(prefix=[self.prefix], index_type=IndexType.HASH)
            self.index.create_index(fields, definition=definition)
            return True
        except Exception as exc:
            self.error = str(exc)
            self.index = None
            logger.exception("ensure_index failed: %s", exc)
            return False

    def health_check(self) -> Dict[str, Any]:
        connected = self._connected or self.connect()
        index_exists = bool(connected and self.ensure_index())
        count = 0
        if index_exists:
            try:
                count = len(self.listall())
            except Exception as exc:
                self.error = str(exc)
                logger.exception("health_check listall failed: %s", exc)
        return {
            "ok": bool(connected and index_exists),
            "redis_connected": bool(connected),
            "index_exists": index_exists,
            "index_name": self.index_name,
            "memory_count": count,
            "redis_url": self.redis_url,
            "distance_metric": self.distance_metric,
            "vector_dim": self.vector_dim,
            "error": self.error,
        }

    def upsert_memory(self, memory_record: Dict[str, Any]) -> Dict[str, Any]:
        if not self.ensure_index():
            raise RuntimeError(self.error or "redis index unavailable")
        record = dict(memory_record or {})
        memory_id = str(record.get("id") or record.get("memory_id") or "")
        if not memory_id:
            raise ValueError("memory_record.id is required")
        metadata = dict(record.get("metadata") or {})
        payload = {
            "id": memory_id,
            "user_id": str(record.get("user_id") or "default"),
            "memory_id": memory_id,
            "content": str(record.get("content") or ""),
            "memory_type": str(record.get("memory_type") or "other"),
            "importance": float(record.get("importance") or 0.0),
            "fact_key": str(metadata.get("fact_key") or record.get("fact_key") or ""),
            "metadata_json": json.dumps(metadata, ensure_ascii=False),
            "created_at": str(record.get("created_at") or _utc_now_iso()),
            "updated_at": str(record.get("updated_at") or _utc_now_iso()),
            "embedding": self._embedding_to_bytes(record.get("embedding") or []),
        }
        assert self.client is not None
        self.client.hset(self._redis_key(memory_id), mapping=payload)
        return {
            "id": payload["id"],
            "user_id": payload["user_id"],
            "memory_id": payload["memory_id"],
            "content": payload["content"],
            "memory_type": payload["memory_type"],
            "importance": payload["importance"],
            "metadata": metadata,
            "created_at": payload["created_at"],
            "updated_at": payload["updated_at"],
            "fact_key": payload["fact_key"],
        }

    def search(
        self,
        query_embedding: Sequence[float],
        user_id: str,
        top_k: int = 5,
        min_score: float = 0.3,
    ) -> List[Dict[str, Any]]:
        if not self.ensure_index():
            return []
        if not query_embedding:
            return []
        assert self.index is not None
        knn = max(1, int(top_k))
        vector = self._embedding_to_bytes(query_embedding)
        query_string = (
            f"(@user_id:{{{self._escape_tag_value(user_id)}}})=>"
            f"[KNN {knn} @embedding $vec AS vector_score]"
        )
        query = (
            Query(query_string)
            .return_fields(
                "id",
                "memory_id",
                "user_id",
                "content",
                "memory_type",
                "importance",
                "metadata_json",
                "created_at",
                "updated_at",
                "fact_key",
                "vector_score",
            )
            .paging(0, knn)
            .dialect(2)
        )
        rows = self.index.search(query, query_params={"vec": vector})
        results: List[Dict[str, Any]] = []
        for row in getattr(rows, "docs", []) or []:
            metadata_json = _decode_scalar(getattr(row, "metadata_json", "") or "") or "{}"
            try:
                metadata = json.loads(str(metadata_json))
            except Exception:
                metadata = {}
            raw_score = _decode_scalar(getattr(row, "vector_score", None))
            try:
                distance = float(raw_score or 0.0)
            except Exception:
                distance = 0.0
            score = 1.0 - max(0.0, min(distance, 2.0))
            score = max(0.0, min(1.0, score))
            if score < min_score:
                continue
            results.append(
                {
                    "id": str(_decode_scalar(getattr(row, "id", "") or getattr(row, "memory_id", "") or "")),
                    "content": str(_decode_scalar(getattr(row, "content", "") or "")),
                    "memory_type": str(_decode_scalar(getattr(row, "memory_type", "other") or "other")),
                    "score": round(score, 4),
                    "metadata": metadata,
                    "created_at": str(_decode_scalar(getattr(row, "created_at", "") or "")),
                    "updated_at": str(_decode_scalar(getattr(row, "updated_at", "") or "")),
                }
            )
        results.sort(key=lambda item: item["score"], reverse=True)
        return results[:knn]

    def list_user_memories(self, user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        rows = [row for row in self.listall() if str(row.get("user_id") or "") == str(user_id)]
        rows.sort(key=lambda item: str(item.get("updated_at") or item.get("created_at") or ""), reverse=True)
        return rows[: max(1, int(limit))]

    def delete_memory(self, user_id: str, memory_id: str) -> bool:
        if not self.ensure_index():
            return False
        assert self.client is not None
        key = self._redis_key(memory_id)
        try:
            raw = self.client.hgetall(key)
            if raw:
                owner = str(_decode_scalar(raw.get(b"user_id") if b"user_id" in raw else raw.get("user_id")) or "")
                if owner and owner != str(user_id):
                    return False
            return bool(self.client.delete(key))
        except Exception as exc:
            self.error = str(exc)
            logger.exception("delete_memory failed: %s", exc)
            return False

    def clear_user_memories(self, user_id: str) -> Dict[str, Any]:
        deleted = 0
        for row in list(self.list_user_memories(user_id, limit=5000)):
            memory_id = str(row.get("id") or row.get("memory_id") or "")
            if memory_id and self.delete_memory(user_id, memory_id):
                deleted += 1
        return {"ok": True, "deleted": deleted}

    def listall(self) -> List[Dict[str, Any]]:
        if not self.ensure_index():
            return []
        assert self.client is not None
        rows: List[Dict[str, Any]] = []
        for key in self.client.scan_iter(match=f"{self.prefix}*"):
            raw = self.client.hgetall(key)
            if not raw:
                continue
            rows.append(self._decode_row(raw))
        return rows

    def _decode_row(self, raw: Dict[Any, Any]) -> Dict[str, Any]:
        decoded = {str(_decode_scalar(k)): _decode_scalar(v) for k, v in dict(raw or {}).items()}
        try:
            metadata = json.loads(str(decoded.get("metadata_json") or "{}"))
        except Exception:
            metadata = {}
        return {
            "id": str(decoded.get("id") or decoded.get("memory_id") or ""),
            "user_id": str(decoded.get("user_id") or ""),
            "memory_id": str(decoded.get("memory_id") or decoded.get("id") or ""),
            "content": str(decoded.get("content") or ""),
            "memory_type": str(decoded.get("memory_type") or "other"),
            "importance": float(decoded.get("importance") or 0.0),
            "metadata": metadata,
            "created_at": str(decoded.get("created_at") or ""),
            "updated_at": str(decoded.get("updated_at") or ""),
            "fact_key": str(decoded.get("fact_key") or ""),
        }

    def _redis_key(self, memory_id: str) -> str:
        return f"{self.prefix}{memory_id}"

    def _embedding_to_bytes(self, embedding: Sequence[float]) -> bytes:
        values = [float(v) for v in embedding or []]
        if len(values) != self.vector_dim:
            raise ValueError(
                f"embedding dimension mismatch: expected {self.vector_dim}, got {len(values)}"
            )
        return array("f", values).tobytes()

    @staticmethod
    def _escape_tag_value(value: str) -> str:
        raw = str(value or "")
        return raw.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}").replace(" ", "\\ ")
