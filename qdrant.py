import os
import logging
import re
import urllib.parse
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

import requests
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv(".env")

logger = logging.getLogger("acmeqa-qdrant")

GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL", "http://203.0.113.10:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "acmeqa-2")

MONGO_USER = os.getenv("MONGO_USER", "admin")
MONGO_PASS = os.getenv("MONGO_PASS", "AcmeaiPharma@123")
MONGO_HOST = os.getenv("MONGO_HOST", "203.0.113.10")
MONGO_PORT = int(os.getenv("MONGO_PORT", "27017"))
MONGO_AUTHDB = os.getenv("MONGO_AUTHDB", "admin")
MONGO_DB = os.getenv("MONGO_ACMEQA_DB", "acmeqaDB")
MONGO_COLLECTION = os.getenv("MONGO_ACMEQA_COLLECTION", "acmeqa_records")

_user = urllib.parse.quote_plus(MONGO_USER)
_pw = urllib.parse.quote_plus(MONGO_PASS)
MONGO_URI = os.getenv(
    "MONGO_URI",
    f"mongodb://{_user}:{_pw}@{MONGO_HOST}:{MONGO_PORT}/?authSource={MONGO_AUTHDB}",
)

_genai_client = None


def _get_genai_client():
    global _genai_client
    if _genai_client:
        return _genai_client
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is required for embeddings")
    import google.genai as genai

    _genai_client = genai.Client(
        api_key=GEMINI_API_KEY,
        http_options={"api_version": "v1"},
    )
    return _genai_client


def _get_embedding(text: str) -> List[float]:
    client = _get_genai_client()
    result = client.models.embed_content(
        model="text-embedding-004",
        contents=text,
    )
    if isinstance(result, dict) and result.get("embedding"):
        return result["embedding"]
    embedding = getattr(result, "embedding", None)
    if embedding is not None:
        return embedding
    embeddings = getattr(result, "embeddings", None) or []
    if embeddings:
        first = embeddings[0]
        if isinstance(first, dict) and first.get("values"):
            return first["values"]
        if hasattr(first, "values"):
            return first.values
    raise RuntimeError("Gemini embed_content response missing embedding.")


def _join_values(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return ", ".join([str(v) for v in value if v])
    return str(value)


def _normalize_dt(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_datetime(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return _normalize_dt(value)
    if isinstance(value, (int, float)):
        ts = float(value)
        if ts > 1e12:
            ts = ts / 1000.0
        return datetime.fromtimestamp(ts, tz=timezone.utc)
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(s)
            return _normalize_dt(dt)
        except ValueError:
            pass
        for fmt in (
            "%Y-%m-%d %H:%M:%S",
            "%Y/%m/%d %H:%M:%S",
            "%Y-%m-%d",
            "%Y/%m/%d",
            "%d-%m-%Y",
            "%d/%m/%Y",
        ):
            try:
                dt = datetime.strptime(s, fmt)
                return _normalize_dt(dt)
            except ValueError:
                continue
    return None


def _to_point_id(raw_id: Any) -> Any:
    if raw_id is None:
        return str(uuid.uuid4())
    if isinstance(raw_id, uuid.UUID):
        return str(raw_id)
    if isinstance(raw_id, int) and raw_id >= 0:
        return raw_id

    raw_str = str(raw_id)
    try:
        return str(uuid.UUID(raw_str))
    except ValueError:
        pass

    if raw_str.startswith("ObjectId("):
        inner = raw_str.split("ObjectId(", 1)[1].rstrip(")")
        raw_str = inner.strip("'\"")

    if re.fullmatch(r"[0-9a-fA-F]{24}", raw_str):
        return str(uuid.uuid5(uuid.NAMESPACE_URL, raw_str.lower()))

    return str(uuid.uuid5(uuid.NAMESPACE_URL, raw_str))


def _get_latest_summary_content(record: Dict[str, Any]) -> Any:
    """
    Identifies the most recent summary version.
    Logic: summary -> summary_v2 -> summary_v3 ...
    Returns the value of the highest version key that exists.
    """
    # Start with base summary
    latest_val = record.get("summary")
    
    # Check for v2, v3, etc.
    version = 2
    while True:
        key = f"summary_v{version}"
        # We check if the key exists. 
        # Optional: add 'and record[key]' if you only want to accept non-empty updates
        if key in record and record[key]: 
            latest_val = record[key]
            version += 1
        else:
            # If v(i) is missing, stop looking.
            break
            
    return latest_val


def _build_embedding_text(record: Dict[str, Any], latest_summary_val: Any) -> str:
    product_name = _join_values(record.get("product_name"))
    region = _join_values(record.get("region"))
    mr_name = _join_values(record.get("mr_name"))
    doctor_name = _join_values(record.get("doctor_name"))
    created_at = _join_values(record.get("created_at"))
    
    # Use the pre-calculated latest summary
    summary = _join_values(latest_summary_val)
    
    email = _join_values(record.get("email") or record.get("created_by"))

    parts = [
        f"Product: {product_name}",
        f"Region: {region}",
        f"MR: {mr_name}",
        f"Doctor: {doctor_name}",
        f"Date: {created_at}",
        f"Summary: {summary}",
        f"Email: {email}",
    ]
    return "\n".join([p for p in parts if p.split(": ", 1)[1]])


def _ensure_collection(vector_size: int) -> None:
    collection_url = f"{QDRANT_URL}/collections/{QDRANT_COLLECTION}"
    resp = requests.get(collection_url, timeout=10)
    if resp.status_code == 200:
        return
    if resp.status_code != 404:
        raise RuntimeError(f"Qdrant collection check failed: {resp.status_code} {resp.text}")
    create_payload = {"vectors": {"size": vector_size, "distance": "Cosine"}}
    create_resp = requests.put(collection_url, json=create_payload, timeout=10)
    if create_resp.status_code not in (200, 201):
        raise RuntimeError(
            f"Qdrant collection create failed: {create_resp.status_code} {create_resp.text}"
        )


def _iter_completed_records() -> Iterable[Dict[str, Any]]:
    cutoff = datetime(2025, 1, 26, tzinfo=timezone.utc)
    with MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000) as client:
        collection = client[MONGO_DB][MONGO_COLLECTION]
        cursor = collection.find(
            {"status": "Completed", "created_at": {"$exists": True}}
        )
        for record in cursor:
            created_at = record.get("created_at")
            dt = _parse_datetime(created_at)
            if not dt:
                continue
            if dt < cutoff:
                continue
            yield record


def upsert_records(batch_size: int = 64) -> int:
    total = 0
    points: List[Dict[str, Any]] = []

    for record in _iter_completed_records():
        # 1. Determine the latest summary content
        latest_summary_val = _get_latest_summary_content(record)
        
        # 2. Build text using that specific summary
        text = _build_embedding_text(record, latest_summary_val)
        
        if not text.strip():
            continue
            
        embedding = _get_embedding(text)
        if total == 0:
            _ensure_collection(len(embedding))

        point_id = _to_point_id(record.get("_id"))
        
        # 3. Construct payload using the latest summary
        payload = {
            "product_name": record.get("product_name"),
            "region": record.get("region"),
            "mr_name": record.get("mr_name"),
            "doctor_name": record.get("doctor_name"),
            "created_at": record.get("created_at"),
            "summary": _join_values(latest_summary_val), # Storing latest summary in Qdrant
            "email": record.get("email") or record.get("created_by"),
        }
        points.append({"id": point_id, "vector": embedding, "payload": payload})

        if len(points) >= batch_size:
            _upsert_points(points)
            total += len(points)
            points = []

    if points:
        _upsert_points(points)
        total += len(points)

    return total


def _upsert_points(points: List[Dict[str, Any]]) -> None:
    upsert_url = f"{QDRANT_URL}/collections/{QDRANT_COLLECTION}/points?wait=true"
    resp = requests.put(upsert_url, json={"points": points}, timeout=30)
    if resp.status_code not in (200, 201):
        raise RuntimeError(f"Qdrant upsert failed: {resp.status_code} {resp.text}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    count = upsert_records()
    logger.info("Upserted %s records into Qdrant", count)
