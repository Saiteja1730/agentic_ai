"""Production Smart Router for Agentic AI Research Assistant.

Classifies user queries into graph execution routes using LLM structured intent logic,
contextual awareness (session uploaded files & active document context), and high-reliability fallbacks.
"""
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field

from app.llm.gemini import generate_json
from app.services.session_service import get_or_create_session
from app.utils.logger import get_logger

logger = get_logger(__name__)


class RouteType(str, Enum):
    GENERAL_SIMPLE = "GENERAL_SIMPLE"
    PDF_SIMPLE = "PDF_SIMPLE"
    WEB_SIMPLE = "WEB_SIMPLE"
    COMPLEX_RESEARCH = "COMPLEX_RESEARCH"
    # Extensible future routes:
    # SQL_AGENT = "SQL_AGENT"
    # CODE_AGENT = "CODE_AGENT"
    # MEMORY_AGENT = "MEMORY_AGENT"
    # IMAGE_AGENT = "IMAGE_AGENT"


class RouterOutput(BaseModel):
    route: RouteType = Field(description="Target execution route for the query.")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Classification confidence score.")
    reasoning: str = Field(default="", description="Explanation of why this route was selected.")


ROUTER_SYSTEM_INSTRUCTION = """You are an Intelligent Query Intent Router for an Enterprise Agentic Research Assistant.
Analyze the user's question, whether document context is enabled, and any uploaded files in the session.
Classify the question into exactly ONE of the four routes:

Available Routes:
1. "PDF_SIMPLE" (PDF RAG):
   - Select when the question targets information inside uploaded documents (e.g. candidate details like "Who is Saiteja?", metrics like "What is his CGPA?", skills, projects, work experience, document sections, or summarizing the resume/file).

2. "GENERAL_SIMPLE" (General Knowledge):
   - Select when the question is a standalone general knowledge, geography, science, math, or coding question that IS NOT specific to the uploaded documents or live web data.
   - Examples: "What is the capital of Japan?", "What is LangGraph?", "Explain photosynthesis".

3. "WEB_SIMPLE" (Web Search):
   - Select when the user requests current real-time events, latest news, live data, or current internet facts.
   - Examples: "Latest AI news", "Current stock price of Apple", "Recent research papers on LLMs".

4. "COMPLEX_RESEARCH" (Hybrid Research):
   - Select when the request requires synthesizing uploaded document data WITH live external web trends or external standards.
   - Examples: "Compare my resume with current AI hiring trends", "Compare the technologies in my resume with latest LangGraph features", "Does my resume match current Google job requirements?".

Decision Rules:
- If a document is uploaded (e.g., "Saiteja_resume.pdf") and the query asks about a person, skill, metric, or detail likely contained in that document (e.g., "Who is Saiteja?", "What is his CGPA?"), route to "PDF_SIMPLE".
- If a query is a general knowledge question unrelated to the uploaded document (e.g., "What is the capital of Japan?"), route to "GENERAL_SIMPLE".
- If the query demands both document data and real-time internet research, route to "COMPLEX_RESEARCH".

Output MUST be a JSON object with keys: "route", "confidence", "reasoning"."""


async def classify_query(
    query: str, 
    use_pdf_context: bool = True, 
    session_id: Optional[str] = None
) -> str:
    """Classify a user query using an LLM-based intent engine with fallback safety."""
    session = get_or_create_session(session_id) if session_id else None
    uploaded_files = session.uploaded_files if session else []
    has_pdf = use_pdf_context and len(uploaded_files) > 0

    prompt = (
        f"User Query: \"{query}\"\n"
        f"PDF Context Active: {use_pdf_context}\n"
        f"Uploaded Files in Session: {uploaded_files}\n"
    )

    try:
        data = await generate_json(
            prompt=prompt,
            system_instruction=ROUTER_SYSTEM_INSTRUCTION,
            temperature=0.0,
        )

        if data and "route" in data:
            chosen_route = str(data["route"]).strip()
            confidence = float(data.get("confidence", 1.0))
            reasoning = str(data.get("reasoning", ""))

            # Low confidence safety check
            if confidence < 0.5:
                logger.warning(
                    "[Router] Low confidence (%.2f) for route '%s'. Falling back to safe route.",
                    confidence, chosen_route
                )
                chosen_route = RouteType.COMPLEX_RESEARCH.value if has_pdf else RouteType.GENERAL_SIMPLE.value

            # Validate route string matches RouteType values
            valid_routes = [r.value for r in RouteType]
            if chosen_route in valid_routes:
                logger.info(
                    "[Router LLM Decision] Route: %s (Confidence: %.2f) | Reason: %s",
                    chosen_route, confidence, reasoning
                )
                return chosen_route

    except Exception as exc:
        logger.warning("[Router LLM Exception] %s. Executing safe heuristic fallback.", exc)

    # Safe Fallback Engine
    fallback_route = _fallback_classifier(query, use_pdf_context, uploaded_files)
    logger.info("[Router Fallback Decision] Route: %s", fallback_route)
    return fallback_route


def _fallback_classifier(query: str, use_pdf_context: bool, uploaded_files: list[str]) -> str:
    """Deterministic fallback router if the LLM classifier is unavailable."""
    query_lower = query.lower()
    
    pdf_keywords = [
        "this pdf", "uploaded pdf", "uploaded file", "attached file", "attached document", 
        "document", "resume", "cv", "page", "section", "chapter", "this resume", 
        "candidate", "profile", "education", "experience", "skills", "projects", "summarize"
    ]
    web_keywords = ["latest", "current", "today", "news", "internet", "search", "recent"]
    complex_keywords = ["compare", "versus", "vs", "match", "hiring trends"]
    
    has_pdf = any(kw in query_lower for kw in pdf_keywords)
    has_web = any(kw in query_lower for kw in web_keywords)
    is_complex = any(kw in query_lower for kw in complex_keywords)
    
    if is_complex and (use_pdf_context or len(uploaded_files) > 0):
        return RouteType.COMPLEX_RESEARCH.value
    if has_pdf:
        return RouteType.PDF_SIMPLE.value
    if has_web:
        return RouteType.WEB_SIMPLE.value
        
    return RouteType.GENERAL_SIMPLE.value
