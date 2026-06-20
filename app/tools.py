"""
Tool functions used by the demo agents.

Important design decision:
- Functions ending in _impl are normal Python functions.
- Decorated functions without _impl are OpenAI Agents SDK tools.

This separation matters because @function_tool converts a Python function into
an agent tool object. That object is meant for the agent runtime, not for direct
manual calls in fallback code.
"""

from pathlib import Path
import re
from typing import Dict, List, Tuple

try:
    from agents import function_tool

    OPENAI_TOOL_DECORATOR_AVAILABLE = True
except ImportError:
    function_tool = None
    OPENAI_TOOL_DECORATOR_AVAILABLE = False


DOCUMENTS_DIR = Path(__file__).resolve().parent / "documents"
COURSE_NOTES_PATH = DOCUMENTS_DIR / "course_notes.txt"


DEFAULT_COURSE_NOTES = """
Frontend
The frontend is the part of a web application that runs in the user's browser.
It is usually implemented with HTML, CSS and JavaScript. The frontend sends
HTTP requests to the backend and displays the received data.

Backend
The backend is the server-side part of a web application. It receives requests,
runs business logic, communicates with databases or external APIs and returns
responses, usually in JSON format.

REST API
A REST API exposes resources through HTTP endpoints. A client sends a request
such as GET /api/hello or POST /api/summarize, and the server returns a response.

Monolithic architecture
A monolithic application keeps most functionality in one deployable unit. This
is simple to build and understand, but large monoliths can become difficult to
scale and maintain.

Microservices architecture
A microservices architecture splits a system into several smaller services. Each
service usually owns a specific business capability and can be deployed
independently. This increases flexibility but also adds operational complexity.

Virtual machine
A virtual machine emulates a complete computer with its own operating system.
VMs are useful for strong isolation but are usually heavier than containers.

Container
A container packages application code, dependencies and runtime configuration.
Containers share the host operating system kernel, so they are usually lighter
than virtual machines.

Docker
Docker is a platform used to build images and run containers. A Dockerfile
contains the instructions used to build an image.

Docker Compose
Docker Compose lets developers define and run multiple containers using a YAML
file. It is useful when an application needs a backend, database, cache or other
services.

CI/CD
CI/CD means Continuous Integration and Continuous Delivery or Deployment. A
typical pipeline can install dependencies, run tests, build a Docker image and
optionally deploy the application.
""".strip()


def _read_course_notes() -> str:
    """
    Reads the course notes from disk.

    If the file does not exist, the function returns embedded default notes.
    This makes the demo robust even if students forget to copy the documents
    directory into the Docker image.
    """
    if COURSE_NOTES_PATH.exists():
        return COURSE_NOTES_PATH.read_text(encoding="utf-8")

    return DEFAULT_COURSE_NOTES


def _split_into_sections(text: str) -> List[str]:
    """
    Splits notes into sections.

    The simple rule is enough for classroom material: sections are separated by
    one or more blank lines.
    """
    sections = re.split(r"\n\s*\n", text.strip())
    return [section.strip() for section in sections if section.strip()]


def _keywords(text: str) -> List[str]:
    """
    Converts text into lowercase searchable words.

    Very common words are removed so that a query like
    "what is a docker container" mainly searches for "docker" and "container".
    """
    stop_words = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "the",
        "to",
        "what",
        "when",
        "where",
        "with",
    }

    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return [word for word in words if word not in stop_words]


def _score_section(query_words: List[str], section: str) -> int:
    """
    Scores a section by counting how many query words appear in it.

    This is intentionally simple, not semantic search. It is easy to explain
    before introducing embeddings, vector databases or RAG.
    """
    section_words = set(_keywords(section))
    return sum(1 for word in query_words if word in section_words)


def search_course_notes_impl(query: str) -> str:
    """
    Searches the local course notes and returns the most relevant sections.
    """
    notes = _read_course_notes()
    sections = _split_into_sections(notes)
    query_words = _keywords(query)

    if not query_words:
        return "The query does not contain searchable keywords."

    scored_sections: List[Tuple[int, str]] = [
        (_score_section(query_words, section), section) for section in sections
    ]

    matches = [
        section
        for score, section in sorted(scored_sections, key=lambda item: item[0], reverse=True)
        if score > 0
    ][:3]

    if not matches:
        return "No matching section was found in the local course notes."

    return "\n\n---\n\n".join(matches)


def explain_course_topic_impl(topic: str) -> str:
    """
    Provides compact explanations for common course concepts.
    """
    explanations: Dict[str, str] = {
        "frontend": "Frontend = the browser-side part of a web app: HTML, CSS and JavaScript.",
        "backend": "Backend = the server-side part that receives requests and executes business logic.",
        "database": "Database = the persistent storage layer used by the backend.",
        "api": "API = a contract that lets one software component communicate with another.",
        "rest": "REST = an API style based on resources, HTTP methods and request/response communication.",
        "docker": "Docker = a tool for building images and running containers.",
        "container": "Container = a packaged runtime environment for an application and its dependencies.",
        "vm": "VM = a virtualized computer with its own operating system.",
        "github": "GitHub = a platform for hosting Git repositories and collaborating through branches and pull requests.",
        "ci/cd": "CI/CD = automation for integrating, testing, building and deploying software changes.",
        "microservices": "Microservices = multiple independently deployable services, each focused on a capability.",
        "monolith": "Monolith = one application deployed as a single unit.",
    }

    topic_words = set(_keywords(topic))

    for key, explanation in explanations.items():
        if key in topic_words or key.replace("/", "") in topic_words:
            return explanation

    return (
        "I do not have a predefined explanation for that exact topic. "
        "Try asking about frontend, backend, REST, Docker, containers, VMs, GitHub or CI/CD."
    )


MOCK_WEB_RESULTS = [
    {
        "title": "Flask backend basics",
        "keywords": {"flask", "backend", "python", "server", "api"},
        "summary": (
            "Flask is a lightweight Python web framework often used to build simple APIs, "
            "teaching demos and small web applications."
        ),
    },
    {
        "title": "REST request-response model",
        "keywords": {"rest", "api", "http", "request", "response", "json"},
        "summary": (
            "A REST API exposes endpoints over HTTP. Clients send requests and receive "
            "responses, commonly encoded as JSON."
        ),
    },
    {
        "title": "Docker container workflow",
        "keywords": {"docker", "container", "image", "dockerfile", "port"},
        "summary": (
            "A Dockerfile defines how to build an image. A running container is created "
            "from that image and can publish internal ports to the host machine."
        ),
    },
    {
        "title": "GitHub collaboration",
        "keywords": {"github", "git", "branch", "pull", "request", "repository"},
        "summary": (
            "GitHub hosts Git repositories and supports collaboration through branches, "
            "commits, pull requests and code reviews."
        ),
    },
    {
        "title": "CI/CD overview",
        "keywords": {"ci", "cd", "pipeline", "actions", "deployment", "automation"},
        "summary": (
            "A CI/CD pipeline can automatically install dependencies, run tests, build "
            "artifacts or Docker images and deploy applications."
        ),
    },
]


def mock_web_search_impl(query: str) -> str:
    """
    Simulates web search using local predefined results.

    This is intentionally not a real web request. It keeps the app deterministic
    and safe to run during Docker and CI/CD demonstrations.
    """
    query_words = set(_keywords(query))

    scored_results = []
    for result in MOCK_WEB_RESULTS:
        score = len(query_words.intersection(result["keywords"]))
        if score > 0:
            scored_results.append((score, result))

    if not scored_results:
        return "No matching mock web results were found."

    scored_results.sort(key=lambda item: item[0], reverse=True)

    lines = []
    for _, result in scored_results[:3]:
        lines.append(f"- {result['title']}: {result['summary']}")

    return "\n".join(lines)


def compare_concepts_impl(query: str) -> str:
    """
    Returns short comparisons for common architecture concepts.
    """
    q = query.lower()

    if "container" in q and ("vm" in q or "virtual machine" in q):
        return (
            "Containers package an application and share the host OS kernel. "
            "VMs virtualize a full machine with its own OS. Containers are usually "
            "lighter; VMs usually provide stronger isolation."
        )

    if "monolith" in q and "microservice" in q:
        return (
            "A monolith is deployed as one unit and is simpler at the beginning. "
            "Microservices split functionality into independent services, improving "
            "scalability but adding networking and operational complexity."
        )

    if "frontend" in q and "backend" in q:
        return (
            "The frontend runs in the browser and handles user interaction. "
            "The backend runs on the server and handles data, business logic and APIs."
        )

    if "image" in q and "container" in q:
        return (
            "A Docker image is the packaged template. A container is a running instance "
            "created from that image."
        )

    return (
        "Supported comparisons: containers vs VMs, monolith vs microservices, "
        "frontend vs backend, Docker image vs container."
    )


def classify_request_impl(text: str) -> str:
    """
    Classifies a request using transparent keyword rules.

    This is intentionally rule-based. It helps students compare deterministic
    backend logic with LLM-based classification.
    """
    words = set(_keywords(text))

    if {"hi", "hello", "hey"}.intersection(words):
        category = "greeting"
    elif {"summarize", "summary", "shorten"}.intersection(words):
        category = "summarize"
    elif {"document", "notes", "course", "material"}.intersection(words):
        category = "document"
    elif {"search", "find", "research", "web"}.intersection(words):
        category = "research"
    elif {"error", "bug", "fix", "docker", "port", "build"}.intersection(words):
        category = "troubleshooting"
    else:
        category = "unknown"

    return f'{{"category": "{category}", "method": "keyword_rules"}}'


def extract_keywords_impl(text: str) -> str:
    """
    Extracts up to eight keywords from the request.
    """
    words = _keywords(text)
    unique_words = []

    for word in words:
        if word not in unique_words:
            unique_words.append(word)

    return "keywords: " + ", ".join(unique_words[:8])


def _sentences(text: str) -> List[str]:
    """
    Splits text into simple sentences.
    """
    cleaned = " ".join(text.split())
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return [part.strip() for part in parts if part.strip()]


def short_summary_impl(text: str) -> str:
    """
    Creates a very simple extractive summary using the first two sentences.
    """
    sentences = _sentences(text)

    if not sentences:
        return "No text was provided for summarization."

    return "Short summary: " + " ".join(sentences[:2])


def bullet_summary_impl(text: str) -> str:
    """
    Creates a simple bullet summary.

    The implementation uses sentence extraction instead of an LLM. That makes it
    useful as a fallback and keeps CI/CD tests deterministic.
    """
    sentences = _sentences(text)

    if not sentences:
        return "No text was provided for summarization."

    bullets = sentences[:4]
    return "Bullet summary:\n" + "\n".join(f"- {sentence}" for sentence in bullets)


if OPENAI_TOOL_DECORATOR_AVAILABLE:
    @function_tool
    def search_course_notes(query: str) -> str:
        """Search the local course notes for relevant sections."""
        return search_course_notes_impl(query)

    @function_tool
    def explain_course_topic(topic: str) -> str:
        """Explain a common modern application development topic."""
        return explain_course_topic_impl(topic)

    @function_tool
    def mock_web_search(query: str) -> str:
        """Search local mock web results about modern application development."""
        return mock_web_search_impl(query)

    @function_tool
    def compare_concepts(query: str) -> str:
        """Compare common concepts such as containers vs VMs or monolith vs microservices."""
        return compare_concepts_impl(query)

    @function_tool
    def classify_request(text: str) -> str:
        """Classify a user request into a simple application category."""
        return classify_request_impl(text)

    @function_tool
    def extract_keywords(text: str) -> str:
        """Extract important keywords from a user request."""
        return extract_keywords_impl(text)

    @function_tool
    def short_summary(text: str) -> str:
        """Create a short paragraph summary."""
        return short_summary_impl(text)

    @function_tool
    def bullet_summary(text: str) -> str:
        """Create a bullet-point summary."""
        return bullet_summary_impl(text)

else:
    # If openai-agents is not installed, these names still exist.
    # They are not used as agent tools, but this keeps imports from failing.
    search_course_notes = search_course_notes_impl
    explain_course_topic = explain_course_topic_impl
    mock_web_search = mock_web_search_impl
    compare_concepts = compare_concepts_impl
    classify_request = classify_request_impl
    extract_keywords = extract_keywords_impl
    short_summary = short_summary_impl
    bullet_summary = bullet_summary_impl
