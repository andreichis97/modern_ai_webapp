"""
Agent orchestration layer.

This file intentionally has a different name from the OpenAI package `agents`.
That avoids a common import conflict:

- OpenAI package: agents
- Our local service file: app/agent_service.py

The Flask routes receive HTTP requests and return JSON.
This file decides whether to call a real OpenAI agent or a safe local fallback.
"""

from pathlib import Path
import importlib.util
from types import ModuleType
from typing import Any, Callable, Dict, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CREDENTIALS_PATH = PROJECT_ROOT / "credentials.py"


def _load_credentials_module() -> Optional[ModuleType]:
    """
    Loads credentials.py explicitly from the project root.

    Why not just `import credentials`?

    When running:
        python app/main.py

    Python may prioritize the app/ directory while resolving imports. Loading
    the file by absolute path makes the behavior predictable both for:

        python app/main.py

    and:

        flask --app app.main run
    """
    if not CREDENTIALS_PATH.exists():
        return None

    spec = importlib.util.spec_from_file_location("credentials", CREDENTIALS_PATH)
    if spec is None or spec.loader is None:
        return None

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


credentials = _load_credentials_module()


try:
    from agents import (
        Agent as OpenAIAgent,
        Runner as OpenAIRunner,
        set_default_openai_key,
        set_tracing_disabled,
    )

    OPENAI_AGENTS_SDK_AVAILABLE = True
except ImportError:
    OpenAIAgent = None
    OpenAIRunner = None
    set_default_openai_key = None
    set_tracing_disabled = None
    OPENAI_AGENTS_SDK_AVAILABLE = False


try:
    # Works when imported as part of the app package.
    from .tools import (
        bullet_summary,
        bullet_summary_impl,
        classify_request,
        classify_request_impl,
        compare_concepts,
        compare_concepts_impl,
        explain_course_topic,
        explain_course_topic_impl,
        extract_keywords,
        extract_keywords_impl,
        mock_web_search,
        mock_web_search_impl,
        search_course_notes,
        search_course_notes_impl,
        short_summary,
        short_summary_impl,
    )
except ImportError:
    # Works when running python app/main.py directly.
    from tools import (
        bullet_summary,
        bullet_summary_impl,
        classify_request,
        classify_request_impl,
        compare_concepts,
        compare_concepts_impl,
        explain_course_topic,
        explain_course_topic_impl,
        extract_keywords,
        extract_keywords_impl,
        mock_web_search,
        mock_web_search_impl,
        search_course_notes,
        search_course_notes_impl,
        short_summary,
        short_summary_impl,
    )


def _load_openai_credentials() -> Tuple[str, str]:
    """
    Reads OpenAI configuration from credentials.py.

    The API key is intentionally not read from environment variables here.
    For this teaching example, credentials.py is the single visible source of
    configuration.

    Expected credentials.py:

        OPENAI_API_KEY = "sk-..."
        OPENAI_MODEL = "gpt-4.1-mini"  # optional
    """
    if credentials is None:
        return "", "gpt-4.1-mini"

    api_key = getattr(credentials, "OPENAI_API_KEY", "")
    model = getattr(credentials, "OPENAI_MODEL", "gpt-4.1-mini")
    return api_key, model


OPENAI_API_KEY, OPENAI_MODEL = _load_openai_credentials()


def _configure_openai_agents_sdk() -> Tuple[bool, str]:
    """
    Configures the OpenAI Agents SDK once, before any agent call.

    set_default_openai_key(...) tells the SDK to use the key loaded from
    credentials.py.

    Tracing is disabled in this teaching demo to avoid sending trace data while
    students experiment with prompts and tools.
    """
    if not OPENAI_AGENTS_SDK_AVAILABLE:
        return False, "The openai-agents package is not installed."

    if not OPENAI_API_KEY or OPENAI_API_KEY.startswith("replace"):
        return False, "OPENAI_API_KEY is missing in credentials.py."

    if set_default_openai_key is None or set_tracing_disabled is None:
        return False, "The OpenAI Agents SDK configuration functions are unavailable."

    set_default_openai_key(OPENAI_API_KEY)
    set_tracing_disabled(True)

    return True, ""


SDK_READY, SDK_ERROR = _configure_openai_agents_sdk()

# The cache stores OpenAI Agent objects, but we keep the annotation generic.
# This avoids errors such as "Variable not allowed in type expression" when the
# SDK is not installed and OpenAIAgent is set to None.
_AGENTS_CACHE: Optional[Dict[str, Any]] = None


def _build_agents() -> Dict[str, Any]:
    """
    Creates the four demo agents.

    Each agent receives only two tools. This is intentional: students can clearly
    see that the LLM chooses between a small set of available actions.
    """
    if OpenAIAgent is None:
        raise RuntimeError("Cannot build agents because the OpenAI Agents SDK is unavailable.")

    return {
        "document": OpenAIAgent(
            name="Document Course Assistant",
            model=OPENAI_MODEL,
            instructions=(
                "You answer questions about course material. "
                "Use search_course_notes when the user asks about content from the notes. "
                "Use explain_course_topic when the user asks for a general explanation. "
                "Keep the answer short and useful for a student."
            ),
            tools=[search_course_notes, explain_course_topic],
        ),
        "research": OpenAIAgent(
            name="Mock Research Assistant",
            model=OPENAI_MODEL,
            instructions=(
                "You help students explore modern application development concepts. "
                "Use mock_web_search when the user asks to find information. "
                "Use compare_concepts when the user asks for differences or comparisons. "
                "Tell the user when the result is based on the local mock search data."
            ),
            tools=[mock_web_search, compare_concepts],
        ),
        "classifier": OpenAIAgent(
            name="Request Classifier",
            model=OPENAI_MODEL,
            instructions=(
                "Classify the user's request into one of these categories: "
                "document, research, summarize, troubleshooting, greeting, or unknown. "
                "Use classify_request for the category and extract_keywords for relevant terms. "
                "Return a concise JSON-like answer."
            ),
            tools=[classify_request, extract_keywords],
        ),
        "summarizer": OpenAIAgent(
            name="Text Summarizer",
            model=OPENAI_MODEL,
            instructions=(
                "Summarize the user's text. "
                "Use short_summary when the user wants a compact paragraph. "
                "Use bullet_summary when the user asks for bullets, steps or key points."
            ),
            tools=[short_summary, bullet_summary],
        ),
    }


def _get_agents() -> Dict[str, Any]:
    """
    Lazily creates agents only when they are first needed.

    This avoids constructing Agent objects during app startup if the SDK is not
    installed or the credentials are missing. The normal REST endpoints and the
    fallback logic remain usable.
    """
    global _AGENTS_CACHE

    if _AGENTS_CACHE is None:
        _AGENTS_CACHE = _build_agents()

    return _AGENTS_CACHE


def _run_real_agent(agent_name: str, user_input: str) -> str:
    """
    Runs an OpenAI Agent synchronously.

    Flask route functions are synchronous by default, so run_sync(...) is simple
    and appropriate for this teaching demo.
    """
    if OpenAIRunner is None:
        raise RuntimeError("Cannot run agent because the OpenAI Agents SDK is unavailable.")

    agent = _get_agents()[agent_name]
    result = OpenAIRunner.run_sync(agent, user_input, max_turns=4)
    return str(result.final_output)


def _agent_response(
    agent_name: str,
    user_input: str,
    fallback: Callable[[str], str],
) -> Dict[str, str]:
    """
    Shared wrapper for all agent endpoints.

    If the SDK/key is available, it calls the real agent.
    If not, it calls a deterministic local fallback.

    This makes the app reliable for Docker and CI/CD demonstrations, where you
    may not want to provide real API credentials.
    """
    if not SDK_READY:
        return {
            "mode": "fallback",
            "agent": agent_name,
            "answer": fallback(user_input),
            "fallback_reason": SDK_ERROR,
        }

    try:
        return {
            "mode": "openai-agent",
            "agent": agent_name,
            "model": OPENAI_MODEL,
            "answer": _run_real_agent(agent_name, user_input),
        }
    except Exception as exc:
        # Do not expose full stack traces through API responses.
        # Detailed diagnostics should be checked in the server logs.
        return {
            "mode": "fallback-after-agent-error",
            "agent": agent_name,
            "answer": fallback(user_input),
            "fallback_reason": f"{type(exc).__name__}: {exc}",
        }


def run_document_agent(query: str) -> Dict[str, str]:
    return _agent_response(
        "document",
        query,
        lambda text: (
            "Fallback document result:\n\n"
            + search_course_notes_impl(text)
            + "\n\nGeneral explanation:\n"
            + explain_course_topic_impl(text)
        ),
    )


def run_research_agent(query: str) -> Dict[str, str]:
    return _agent_response(
        "research",
        query,
        lambda text: (
            "Fallback research result based on local mock data:\n\n"
            + mock_web_search_impl(text)
            + "\n\nComparison helper:\n"
            + compare_concepts_impl(text)
        ),
    )


def run_classifier_agent(message: str) -> Dict[str, str]:
    return _agent_response(
        "classifier",
        message,
        lambda text: classify_request_impl(text) + "\n" + extract_keywords_impl(text),
    )


def run_summarizer_agent(text: str) -> Dict[str, str]:
    return _agent_response(
        "summarizer",
        text,
        lambda value: short_summary_impl(value) + "\n\n" + bullet_summary_impl(value),
    )
