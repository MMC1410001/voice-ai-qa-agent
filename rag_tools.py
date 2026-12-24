import asyncio
import logging
import os
import re
from typing import Iterable
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

import requests
from dotenv import load_dotenv
from livekit.agents.llm import function_tool

load_dotenv(".env")

logger = logging.getLogger("acmevoice-acmeqa")

GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL", "http://203.0.113.10:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "acmeqa-2")

_genai_client = None


def _get_genai_client():
    global _genai_client
    if _genai_client:
        return _genai_client
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is required for KB")
    import google.genai as genai

    _genai_client = genai.Client(
        api_key=GEMINI_API_KEY,
        # Gemini embedding uses the embedContent endpoint on v1beta.
        http_options={"api_version": "v1beta"},
    )
    return _genai_client


def _get_query_embedding(text: str) -> List[float]:
    client = _get_genai_client()
    result = client.models.embed_content(
        # model="text-embedding-004",
        model="gemini-embedding-001",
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


def _extract_date_key(value: str) -> str:
    if not value:
        return ""
    match = re.search(r"\d{4}-\d{2}-\d{2}", value)
    if match:
        return match.group(0)
    return value.strip()


def _contains_devanagari(text: str) -> bool:
    return any("\u0900" <= ch <= "\u097F" for ch in text)


def _transliterate_hi_to_en(text: str) -> str:
    try:
        from indic_transliteration import sanscript
        from indic_transliteration.sanscript import transliterate
    except Exception:
        return ""
    try:
        return transliterate(text, sanscript.DEVANAGARI, sanscript.ITRANS)
    except Exception:
        return ""


def _normalize_name(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9\\s]", " ", text or "")
    cleaned = re.sub(r"\\s+", " ", cleaned)
    return cleaned.strip().lower()


def _doctor_name_variants(doctor_name: str) -> List[str]:
    variants: List[str] = []
    if doctor_name:
        variants.append(doctor_name)
    if doctor_name and _contains_devanagari(doctor_name):
        translit = _transliterate_hi_to_en(doctor_name)
        if translit:
            variants.append(translit)
    normalized = _normalize_name(doctor_name)
    if normalized:
        variants.append(normalized)
    # de-duplicate while preserving order
    seen = set()
    unique: List[str] = []
    for item in variants:
        if item and item not in seen:
            unique.append(item)
            seen.add(item)
    return unique


def _build_query_text(
    user_text: str,
    doctor_name: str = "",
    product_name: str = "",
    visit_date: str = "",
    region: str = "",
) -> str:
    parts = [user_text, doctor_name, product_name, visit_date, region]
    return " ".join([p for p in parts if p]).strip()


def _email_filter(email: str) -> Optional[Dict[str, Any]]:
    if not email:
        return None
    return {"must": [{"key": "email", "match": {"value": email}}]}


def _format_payload(payload: Dict[str, Any]) -> str:
    doctor = (payload.get("doctor_name") or "").strip()
    region = (payload.get("region") or "").strip()
    mr_name = (payload.get("mr_name") or "").strip()
    created_at = (payload.get("created_at") or "").strip()
    summary = (payload.get("summary") or "").strip()
    product = payload.get("product_name")
    if isinstance(product, list):
        product = ", ".join([str(p) for p in product if p])
    product = (product or "").strip()

    lines: List[str] = []
    if doctor:
        lines.append(f"Doctor: {doctor}")
    if product:
        lines.append(f"Product: {product}")
    if created_at:
        lines.append(f"Date: {created_at}")
    if region:
        lines.append(f"Region: {region}")
    if mr_name:
        lines.append(f"MR: {mr_name}")
    if summary:
        lines.append(f"Summary: {summary}")

    return "\n".join(lines)


def _name_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()


async def _fallback_doctor_search(
    doctor_names: Iterable[str],
    email: str,
    top_k: int,
    threshold: float = 0.6,
) -> List[Dict[str, Any]]:
    matched: List[Tuple[float, Dict[str, Any]]] = []
    name_list = [name for name in doctor_names if name]
    offset = None
    for _ in range(10):
        points, offset = await _qdrant_scroll(email=email, offset=offset)
        if not points:
            break
        for point in points:
            payload = point.get("payload", {}) or {}
            candidate = (payload.get("doctor_name") or "").strip()
            best_score = 0.0
            for name in name_list:
                score = _name_similarity(name, candidate)
                if score > best_score:
                    best_score = score
            if best_score >= threshold:
                matched.append((best_score, payload))
        if offset is None:
            break

    matched.sort(key=lambda item: item[0], reverse=True)
    return [payload for _, payload in matched[:top_k]]


async def _qdrant_search(
    query_vec: List[float],
    top_k: int,
    email: str,
) -> List[Dict[str, Any]]:
    search_url = f"{QDRANT_URL}/collections/{QDRANT_COLLECTION}/points/search"
    email_filter = _email_filter(email)
    logger.info(
        "[KB] Qdrant search request: collection=%s url=%s top_k=%s email_filter=%s vector_dim=%s",
        QDRANT_COLLECTION,
        search_url,
        top_k,
        bool(email_filter),
        len(query_vec),
    )
    payload: Dict[str, Any] = {
        "vector": query_vec,
        "limit": top_k,
        "with_payload": True,
        "with_vector": False,
    }
    if email_filter:
        payload["filter"] = email_filter

    try:
        response = await asyncio.to_thread(
            requests.post,
            search_url,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=15,
        )
    except Exception as exc:
        logger.warning("[KB] Qdrant request failed: %s", exc)
        return []

    if response.status_code != 200:
        logger.warning("[KB] Qdrant error: %s", response.status_code)
        return []
    try:
        response_json = response.json()
    except Exception as exc:
        logger.warning("[KB] Qdrant response JSON parse failed: %s", exc)
        return []
    logger.info("[KB] Qdrant search response: %s", response_json)
    return response_json.get("result", [])


async def _qdrant_scroll(
    email: str,
    limit: int = 200,
    offset: Optional[Any] = None,
) -> Tuple[List[Dict[str, Any]], Optional[Any]]:
    scroll_url = f"{QDRANT_URL}/collections/{QDRANT_COLLECTION}/points/scroll"
    payload: Dict[str, Any] = {
        "limit": limit,
        "with_payload": True,
        "with_vector": False,
    }
    email_filter = _email_filter(email)
    if email_filter:
        payload["filter"] = email_filter
    if offset is not None:
        payload["offset"] = offset

    try:
        response = await asyncio.to_thread(
            requests.post,
            scroll_url,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=15,
        )
    except Exception as exc:
        logger.warning("[KB] Qdrant scroll failed: %s", exc)
        return [], None

    if response.status_code != 200:
        logger.warning("[KB] Qdrant scroll error: %s", response.status_code)
        return [], None

    result = response.json().get("result", {}) or {}
    points = result.get("points", []) or []
    next_offset = result.get("next_page_offset")
    return points, next_offset


async def kb_enrich(
    user_text: str,
    top_k: int = 5,
    min_tokens: int = 1,
    score_threshold: float = 0.2,
    email: str = "",
    doctor_name: str = "",
    product_name: str = "",
    visit_date: str = "",
    region: str = "",
) -> str:
    logger.info(
        "[KB] Request: query=%s email=%s doctor_name=%s product_name=%s visit_date=%s region=%s",
        user_text,
        email,
        doctor_name,
        product_name,
        visit_date,
        region,
    )
    if not email:
        logger.warning("[KB] Missing email; refusing to search.")
        return ""

    doctor_variants = _doctor_name_variants(doctor_name)
    if doctor_variants:
        logger.info("[KB] Doctor name variants: %s", doctor_variants)

    date_key = _extract_date_key(visit_date)
    if date_key:
        logger.info("[KB] Date mode enabled for date_key=%s", date_key)
        matched: List[Dict[str, Any]] = []
        offset = None
        for _ in range(10):
            points, offset = await _qdrant_scroll(email=email, offset=offset)
            if not points:
                break
            for point in points:
                payload = point.get("payload", {}) or {}
                created_at = (payload.get("created_at") or "").strip()
                if created_at.startswith(date_key):
                    matched.append(payload)
            if len(matched) >= top_k or offset is None:
                break

        if not matched:
            logger.info("[KB] No records matched date_key=%s for email=%s", date_key, email)
            return ""

        matched.sort(
            key=lambda payload: (payload.get("created_at") or ""),
            reverse=True,
        )
        snippets = [_format_payload(payload) for payload in matched[:top_k]]
        snippets = [s for s in snippets if s]
        logger.info("[KB] Date mode results: matched=%s returned=%s", len(matched), len(snippets))
        return "\n---\n".join(snippets) if snippets else ""

    doctor_query = " ".join(doctor_variants) if doctor_variants else doctor_name
    query_text = _build_query_text(user_text, doctor_query, product_name, visit_date, region)
    if not query_text or len(query_text.split()) < min_tokens:
        logger.info("[KB] Query too short after build. query_text=%s", query_text)
        return ""
    logger.info(
        "[KB] Similarity search query_text=%s collection=%s",
        query_text,
        QDRANT_COLLECTION,
    )
    try:
        query_vec = await asyncio.to_thread(_get_query_embedding, query_text)
    except Exception as exc:
        logger.warning("[KB] Embedding failed: %s", exc)
        return ""

    results = await _qdrant_search(query_vec=query_vec, top_k=top_k, email=email)
    if not results:
        logger.info("[KB] No search results returned by Qdrant.")
        if doctor_variants:
            fallback = await _fallback_doctor_search(
                doctor_names=doctor_variants,
                email=email,
                top_k=top_k,
            )
            snippets = [_format_payload(payload) for payload in fallback]
            snippets = [s for s in snippets if s]
            if snippets:
                logger.info("[KB] Fallback doctor match results: returned=%s", len(snippets))
                return "\n---\n".join(snippets)
        return ""
    top_score = results[0].get("score")
    if top_score is None or top_score < score_threshold:
        logger.info("[KB] Top score below threshold: score=%s threshold=%s", top_score, score_threshold)
        if doctor_variants:
            fallback = await _fallback_doctor_search(
                doctor_names=doctor_variants,
                email=email,
                top_k=top_k,
            )
            snippets = [_format_payload(payload) for payload in fallback]
            snippets = [s for s in snippets if s]
            if snippets:
                logger.info("[KB] Fallback doctor match results: returned=%s", len(snippets))
                return "\n---\n".join(snippets)
        return ""

    snippets: List[str] = []
    for item in results:
        payload = item.get("payload", {}) or {}
        formatted = _format_payload(payload)
        if formatted:
            snippets.append(formatted)

    logger.info("[KB] Vector mode results: total=%s returned=%s", len(results), len(snippets))
    return "\n---\n".join(snippets[:top_k]) if snippets else ""


@function_tool()
async def search_knowledge_base(
    query: str,
    email: str = "",
    doctor_name: str = "",
    product_name: str = "",
    visit_date: str = "",
    region: str = "",
) -> str:
    if not GEMINI_API_KEY:
        return "Knowledge base is not configured."
    logger.info(
        "[KB TOOL] search_knowledge_base called. query=%s email=%s doctor_name=%s product_name=%s visit_date=%s region=%s",
        query,
        email,
        doctor_name,
        product_name,
        visit_date,
        region,
    )
    result = await kb_enrich(
        query,
        email=email,
        doctor_name=doctor_name,
        product_name=product_name,
        visit_date=visit_date,
        region=region,
    )
    if not result:
        logger.info("[KB TOOL] No relevant information found.")
        return "No relevant information found. Please try rephrasing your question."
    return result
