"""
llm_router.py — Unified LLM Abstraction Layer
Supports Gemini and Groq only (Ollama removed).
Keys are loaded from .env — no UI input required.
"""

import os
from typing import Optional

from src.config import (
    GEMINI_MODEL, GROQ_MODEL,
    RAG_SYSTEM_PROMPT,
)


def generate_answer(
    provider:    str,
    user_query:  str,
    context:     str,
    api_key:     Optional[str] = None,
) -> str:
    """
    Generate a grounded answer using the selected LLM provider.
    API keys are read from environment variables set by .env.
    """
    prompt = _build_rag_prompt(user_query=user_query, context=context)

    if provider == "Gemini":
        return _call_gemini(prompt=prompt, api_key=api_key)
    elif provider == "Groq":
        return _call_groq(prompt=prompt, api_key=api_key)
    else:
        return f"[LLM Router Error] Unknown provider: '{provider}'. Use 'Gemini' or 'Groq'."


def _build_rag_prompt(user_query: str, context: str) -> str:
    """Construct the full RAG prompt with system rules and retrieved context."""
    return (
        f"{RAG_SYSTEM_PROMPT}\n\n"
        f"<retrieved_context>\n{context}\n</retrieved_context>\n\n"
        f"User Question: {user_query}\n\n"
        f"Answer (cite your source and include confidence):"
    )


def _call_gemini(prompt: str, api_key: Optional[str]) -> str:
    """Call Google Gemini API. Key from argument or GEMINI_API_KEY env var."""
    try:
        import google.generativeai as genai

        resolved_key = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved_key:
            return (
                "[Gemini Error] No API key found. "
                "Add GEMINI_API_KEY=your_key to your .env file."
            )

        genai.configure(api_key=resolved_key)
        model    = genai.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(prompt)
        return response.text.strip()

    except ImportError:
        return "[Gemini Error] google-generativeai not installed. Run: pip install google-generativeai"
    except Exception as exc:
        return f"[Gemini Error] {exc}"


def _call_groq(prompt: str, api_key: Optional[str]) -> str:
    """Call Groq API. Key from argument or GROQ_API_KEY env var."""
    try:
        from groq import Groq

        resolved_key = api_key or os.getenv("GROQ_API_KEY")
        if not resolved_key:
            return (
                "[Groq Error] No API key found. "
                "Add GROQ_API_KEY=your_key to your .env file."
            )

        client   = Groq(api_key=resolved_key)
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=512,
        )
        return response.choices[0].message.content.strip()

    except ImportError:
        return "[Groq Error] groq not installed. Run: pip install groq"
    except Exception as exc:
        return f"[Groq Error] {exc}"
