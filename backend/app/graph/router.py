"""Production Smart Router for Agentic AI Research Assistant.

Classifies user queries into graph execution routes using LLM structured intent logic,
contextual awareness (session uploaded files & active document context), and high-reliability fallbacks.
"""
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import ValidationError

from app.config.settings import get_settings
from app.llm.gemini import generate_json
from app.services.session_service import get_or_create_session
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

# Which path produced the last decision: "llm" or "fallback". The evaluation
# harness uses this to exclude quota-failed rows instead of scoring them as misses.
LAST_ROUTE_SOURCE = "unknown"


class RouteType(str, Enum):
    GENERAL_SIMPLE = "GENERAL_SIMPLE"
    PDF_SIMPLE = "PDF_SIMPLE"
    WEB_SIMPLE = "WEB_SIMPLE"
    COMPLEX_RESEARCH = "COMPLEX_RESEARCH"


class RouterOutput(BaseModel):
    route: RouteType = Field(description="Target execution route for the query.")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Classification confidence score.")
    reasoning: str = Field(default="", description="Explanation of why this route was selected.")


ROUTER_SYSTEM_INSTRUCTION = """You are an Intelligent Query Intent Router for an Enterprise Agentic Research Assistant.
Analyze the user's question, whether document context is enabled, and any uploaded files in the session.
Classify the question into exactly ONE of the four routes:

CRITICAL MANDATE FOR UPLOADED DOCUMENTS:
- If ANY file is present in "Uploaded Files in Session" (e.g. "Saiteja_resume.pdf"):
  1. If the question asks about a person, candidate, name, skill, CGPA, education, work experience, or document summary (e.g. "Who is Saiteja?", "What is his CGPA?", "Tell me about Saiteja", "Summarize this PDF", "Explain this resume"), you MUST route to "PDF_SIMPLE".
  2. If the query contains any word or name present in the uploaded filenames (e.g., "Saiteja"), you MUST route to "PDF_SIMPLE".
  3. Only route to "GENERAL_SIMPLE" if the query is a generic question completely unrelated to the uploaded files (e.g., "What is the capital of Japan?", "Explain photosynthesis").

Available Routes:
1. "PDF_SIMPLE" (PDF RAG):
   - Targets information inside uploaded documents (candidate names, resume details, CGPA, experience, skills, projects, summarizing uploaded PDF).

2. "GENERAL_SIMPLE" (General Knowledge):
   - Standalone general knowledge, geography, science, math, or coding question UNRELATED to uploaded files.
   - Examples: "What is the capital of Japan?", "What is LangGraph?", "Explain photosynthesis".

3. "WEB_SIMPLE" (Web Search):
   - Requests real-time internet events, current news, live stock prices, or recent online data.

4. "COMPLEX_RESEARCH" (Hybrid Research):
   - Synthesizes uploaded document data WITH live external web trends or job market requirements.

Output MUST be a JSON object with keys: "route", "confidence", "reasoning"."""


_router_parser = PydanticOutputParser(pydantic_object=RouterOutput)

# LangChain owns the prompt template and the output contract here: the format
# instructions and the validation both come from RouterOutput, so the prompt and
# the parser cannot drift apart.
_router_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", ROUTER_SYSTEM_INSTRUCTION + "\n\n{format_instructions}"),
        (
            "human",
            'User Query: "{query}"\nPDF Context Active: {use_pdf}\nUploaded Files in Session: {files}',
        ),
    ]
)


def _render_router_prompt(query: str, use_pdf_context: bool, uploaded_files: list[str]) -> str:
    messages = _router_prompt.format_messages(
        format_instructions=_router_parser.get_format_instructions(),
        query=query,
        use_pdf=use_pdf_context,
        files=uploaded_files,
    )
    return "\n\n".join(message.content for message in messages)


async def classify_query(
    query: str, 
    use_pdf_context: bool = True, 
    session_id: Optional[str] = None
) -> str:
    """Classify a user query using an LLM-based intent engine with fallback safety."""
    global LAST_ROUTE_SOURCE
    LAST_ROUTE_SOURCE = "llm"
    session = get_or_create_session(session_id) if session_id else None
    uploaded_files = session.uploaded_files if session else []
    has_pdf = use_pdf_context and len(uploaded_files) > 0

    prompt = _render_router_prompt(query, use_pdf_context, uploaded_files)

    try:
        data = await generate_json(
            prompt=prompt,
            system_instruction=ROUTER_SYSTEM_INSTRUCTION,
            temperature=0.0,
            model=settings.GEMINI_FAST_MODEL,
        )

        if data and "route" in data:
            try:
                parsed = RouterOutput.model_validate(data)
            except ValidationError as exc:
                logger.warning("[Router] Output did not match the schema: %s", exc)
                raise
            chosen_route = parsed.route.value
            confidence = parsed.confidence
            reasoning = parsed.reasoning

            # Low confidence safety check
            if confidence < 0.5:
                logger.warning(
                    "[Router] Low confidence (%.2f) for route '%s'. Falling back to safe route.",
                    confidence, chosen_route
                )
                chosen_route = RouteType.PDF_SIMPLE.value if has_pdf else RouteType.GENERAL_SIMPLE.value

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
    LAST_ROUTE_SOURCE = "fallback"
    fallback_route = _fallback_classifier(query, use_pdf_context, uploaded_files)
    logger.info("[Router Fallback Decision] Route: %s", fallback_route)
    return fallback_route


def _fallback_classifier(query: str, use_pdf_context: bool, uploaded_files: list[str]) -> str:
    """Deterministic fallback router if the LLM classifier is unavailable."""
    query_lower = query.lower()
    
    # Extract filename token stems
    file_words = set()
    for f in uploaded_files:
        name_part = f.rsplit(".", 1)[0].replace("_", " ").replace("-", " ").replace("(", " ").replace(")", " ")
        for w in name_part.split():
            if len(w) > 2 and not w.isdigit():
                file_words.add(w.lower())

    has_filename_match = any(w in query_lower for w in file_words)

    pdf_keywords = [
        "this pdf", "uploaded pdf", "uploaded file", "attached file", "attached document", 
        "document", "resume", "cv", "page", "section", "chapter", "this resume", 
        "candidate", "profile", "education", "experience", "skills", "projects", "summarize",
        "who is", "what is his", "what is her", "tell me about", "explain about", "cgpa", "who's"
    ]
    web_keywords = ["latest", "current", "today", "news", "internet", "search", "recent"]
    complex_keywords = ["compare", "versus", "vs", "match", "hiring trends"]
    
    has_pdf_kw = any(kw in query_lower for kw in pdf_keywords)
    has_web = any(kw in query_lower for kw in web_keywords)
    is_complex = any(kw in query_lower for kw in complex_keywords)

    if (has_filename_match or has_pdf_kw) and use_pdf_context:
        if is_complex:
            return RouteType.COMPLEX_RESEARCH.value
        return RouteType.PDF_SIMPLE.value

    if is_complex and use_pdf_context:
        return RouteType.COMPLEX_RESEARCH.value
        
    if has_web:
        return RouteType.WEB_SIMPLE.value

    if len(uploaded_files) > 0 and use_pdf_context:
        # Default to PDF search if session has uploaded files unless query is explicit general knowledge
        general_indicators = ["capital of", "photosynthesis", "speed of light", "distance from"]
        if not any(gi in query_lower for gi in general_indicators):
            return RouteType.PDF_SIMPLE.value

    return RouteType.GENERAL_SIMPLE.value
