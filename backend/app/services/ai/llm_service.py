"""
AgriSarthi AI — LLM Advisory Service (Layer 1)
Calls Groq (or fallback LLM) with dynamic RAG context.
Zero hardcoded agri-domain values. All data flows from RAGContext.
"""
from __future__ import annotations
import json
from typing import Optional

from app.core.config import settings
from app.core.logger import get_logger
from app.core.exceptions import LLMError
from app.schemas.schemas import (
    AdvisoryResponse,
    RAGContext,
    ImageAnalysisResult,
    DiagnoseRequest,
)
from app.services.ai.prompts import build_system_prompt, build_user_message

logger = get_logger(__name__)


class LLMAdvisoryService:
    """
    Layer 1 — Advisory Engine.
    Uses Groq (primary) with OpenAI fallback.
    System prompt enforces dynamic-only output — no hallucinated agri data.
    """

    async def generate_advisory(
        self,
        request: DiagnoseRequest,
        rag_context: RAGContext,
        image_result: ImageAnalysisResult,
        detected_language: str,
        query_symptom_hint: Optional[dict] = None,
    ) -> AdvisoryResponse:

        llm_context = rag_context.to_llm_context()
        llm_context["severity"] = image_result.severity
        llm_context["affected_area_percent"] = image_result.affected_area_percent
        # Inject symptom hint so LLM can cross-validate product types
        if query_symptom_hint and query_symptom_hint.get("problem_type_hint"):
            llm_context["query_symptom_hint"] = {
                "problem_type_from_query": query_symptom_hint.get("problem_type_hint"),
                "symptom_confidence": query_symptom_hint.get("confidence", 0.0),
                "lesion_types_detected": query_symptom_hint.get("lesion_types", []),
                "raw_symptoms": query_symptom_hint.get("raw_symptoms", []),
            }

        system_prompt = build_system_prompt()
        user_message = build_user_message(
            query=request.query,
            language=detected_language,
            request_id=request.request_id,
            rag_context=llm_context,
            identification_confidence=image_result.aggregated_confidence,
        )

        raw_response = await self._call_llm(system_prompt, user_message)
        return self._parse_response(raw_response, request.request_id)

    async def _call_llm(self, system_prompt: str, user_message: str) -> str:
        """Try Groq first, fall back to OpenAI only if OPENAI_API_KEY is set and different from GROQ_API_KEY."""
        try:
            return await self._call_groq(system_prompt, user_message)
        except Exception as e:
            logger.warning(f"Groq failed: {e} — trying fallback")
            # Only use OpenAI fallback if key is set AND is not a Groq key (gsk_ prefix)
            openai_key = settings.OPENAI_API_KEY or ""
            if openai_key and not openai_key.startswith("gsk_"):
                return await self._call_openai(system_prompt, user_message)
            raise LLMError(f"Groq LLM call failed: {e}")

    async def _call_groq(self, system_prompt: str, user_message: str) -> str:
        import httpx
        from groq import AsyncGroq

        # Use explicit httpx client to avoid proxies kwarg issue with older groq versions
        try:
            http_client = httpx.AsyncClient()
            client = AsyncGroq(api_key=settings.GROQ_API_KEY, http_client=http_client)
        except TypeError:
            # Fallback: older groq versions don't accept http_client
            client = AsyncGroq(api_key=settings.GROQ_API_KEY)

        response = await client.chat.completions.create(
            model=settings.GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            max_tokens=settings.GROQ_MAX_TOKENS,
            temperature=settings.GROQ_TEMPERATURE,
            response_format={"type": "json_object"},
        )
        return response.choices[0].message.content

    async def _call_openai(self, system_prompt: str, user_message: str) -> str:
        from openai import AsyncOpenAI
        client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
        response = await client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            max_tokens=settings.GROQ_MAX_TOKENS,
            temperature=settings.GROQ_TEMPERATURE,
            response_format={"type": "json_object"},
        )
        return response.choices[0].message.content

    def _parse_response(self, raw: str, request_id: str) -> AdvisoryResponse:
        try:
            data = json.loads(raw)
            data["request_id"] = request_id
            return AdvisoryResponse(**data)
        except (json.JSONDecodeError, Exception) as e:
            logger.error(f"LLM response parse error: {e}\nRaw: {raw[:500]}")
            raise LLMError(f"Failed to parse LLM response: {e}")