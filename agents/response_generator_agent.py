"""
ContextForge RAG — Response Generator Agent

Responsibilities:
- Take the assembled prompt string
- Call the Gemini LLM with the full MCP context
- Return the generated answer
"""

from __future__ import annotations

import logging
from typing import Optional

from agents.base import BaseAgent, AgentInput, AgentOutput

logger = logging.getLogger(__name__)


# ── I/O Types ─────────────────────────────────────────────────────────────────

class ResponseGeneratorInput(AgentInput):
    prompt_string: str
    query: str
    session_id: str = ""


class ResponseGeneratorOutput(AgentOutput):
    answer: str = ""
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0


# ── LLM caller (module-level so ContextCompressor can import it) ──────────────

async def _call_llm(prompt: str) -> str:
    """
    Call the configured LLM and return the response text.

    Currently uses Google Gemini.  To swap providers, only this function
    needs to change — all agents use it via this single interface.
    """
    from backend.config import get_settings
    settings = get_settings()

    if not settings.gemini_api_key:
        raise ValueError(
            "GEMINI_API_KEY is not set. Please add it to your .env file."
        )

    try:
        import google.generativeai as genai
        genai.configure(api_key=settings.gemini_api_key)

        model = genai.GenerativeModel(
            model_name=settings.llm_model,
            generation_config=genai.types.GenerationConfig(
                temperature=settings.llm_temperature,
                max_output_tokens=settings.llm_max_output_tokens,
            ),
        )

        response = await model.generate_content_async(prompt)

        # Extract text safely
        if response.parts:
            return response.text
        else:
            logger.warning("LLM returned empty response")
            return "I was unable to generate a response. Please try again."

    except Exception as exc:
        logger.error("LLM call failed: %s", exc, exc_info=True)
        raise


# ── Agent ─────────────────────────────────────────────────────────────────────

class ResponseGeneratorAgent(BaseAgent):
    """
    Calls the LLM with the assembled MCP context prompt and returns the answer.
    """

    name = "response_generator_agent"

    async def _execute(self, input_data: ResponseGeneratorInput) -> ResponseGeneratorOutput:
        from backend.config import get_settings
        settings = get_settings()

        answer = await _call_llm(input_data.prompt_string)

        # Rough token estimates
        prompt_tokens = max(1, len(input_data.prompt_string) // 4)
        completion_tokens = max(1, len(answer) // 4)

        logger.info(
            "[ResponseGeneratorAgent] Generated %d char answer (~%d tokens)",
            len(answer),
            completion_tokens,
        )

        return ResponseGeneratorOutput(
            request_id=input_data.request_id,
            answer=answer,
            model=settings.llm_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            success=True,
        )
