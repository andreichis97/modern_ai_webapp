from flask import Flask, jsonify, request

try:
    # Works when the app is started as: flask --app app.main run
    from .agent_service import (
        run_classifier_agent,
        run_document_agent,
        run_research_agent,
        run_summarizer_agent,
    )
except ImportError:
    # Works when the file is started directly: python app/main.py
    from agent_service import (
        run_classifier_agent,
        run_document_agent,
        run_research_agent,
        run_summarizer_agent,
    )


app = Flask(__name__)


@app.after_request
def add_cors_headers(response):
    """
    Adds simple CORS headers.

    This keeps the frontend easy to use in class. For example, students may open
    frontend/index.html directly in the browser, while the Flask backend runs on
    http://localhost:5000.

    In production, do not use '*'. Restrict CORS to the real frontend domain.
    """
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
    return response


def get_text_from_json(*accepted_fields):
    """
    Extracts text from the JSON body.

    Different endpoints use different natural field names:
    - "query" for search-like endpoints
    - "message" for chat-like endpoints
    - "text" for summarization endpoints

    This helper avoids repeating the same validation logic in every route.
    """
    data = request.get_json(silent=True) or {}

    for field in accepted_fields:
        value = data.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip(), None

    return None, {
        "error": "Missing or invalid request body.",
        "expected_json_fields": list(accepted_fields),
        "example": {accepted_fields[0]: "Explain Docker containers."},
    }


@app.route("/", methods=["GET"])
def index():
    return jsonify(
        {
            "message": "Modern AI Web App Demo API",
            "available_routes": [
                "GET  /health",
                "GET  /api/hello",
                "POST /api/document",
                "POST /api/research",
                "POST /api/classify",
                "POST /api/summarize",
            ],
        }
    )


@app.route("/health", methods=["GET"])
def health():
    """
    Health-check endpoint.

    This is useful for Docker, CI/CD and cloud platforms because they can call
    this route to verify that the backend process is alive.
    """
    return jsonify({"status": "ok"})


@app.route("/api/hello", methods=["GET"])
def hello():
    """
    Minimal REST endpoint used before introducing agents.

    Teaching point:
    client/browser -> HTTP request -> Flask backend -> JSON response.
    """
    return jsonify(
        {
            "message": "Hello from the Flask backend!",
            "teaching_point": "This is a simple JSON response from a REST endpoint.",
        }
    )


@app.route("/api/document", methods=["POST", "OPTIONS"])
def document_agent():
    """
    Document assistant endpoint.

    Expected body:
    {
        "query": "What is Docker?"
    }

    The corresponding agent has two tools:
    1. search_course_notes
    2. explain_course_topic
    """
    if request.method == "OPTIONS":
        return jsonify({})

    query, error = get_text_from_json("query", "message")
    if error:
        return jsonify(error), 400

    result = run_document_agent(query)
    return jsonify(result)


@app.route("/api/research", methods=["POST", "OPTIONS"])
def research_agent():
    """
    Research assistant endpoint.

    The current implementation uses a deterministic mock web-search tool.
    This keeps the project safe for GitHub, Docker and CI/CD demonstrations
    because it does not require a separate web-search API.

    Expected body:
    {
        "query": "Find information about Flask and Docker."
    }
    """
    if request.method == "OPTIONS":
        return jsonify({})

    query, error = get_text_from_json("query", "message")
    if error:
        return jsonify(error), 400

    result = run_research_agent(query)
    return jsonify(result)


@app.route("/api/classify", methods=["POST", "OPTIONS"])
def classify_agent():
    """
    Request classifier endpoint.

    Expected body:
    {
        "message": "Can you summarize this Docker tutorial?"
    }

    The classifier is useful for explaining how a backend can route a request
    to the correct component, endpoint or agent.
    """
    if request.method == "OPTIONS":
        return jsonify({})

    message, error = get_text_from_json("message", "query", "text")
    if error:
        return jsonify(error), 400

    result = run_classifier_agent(message)
    return jsonify(result)


@app.route("/api/summarize", methods=["POST", "OPTIONS"])
def summarize_agent():
    """
    Summarization endpoint.

    Expected body:
    {
        "text": "Long text to summarize..."
    }

    The corresponding agent has two tools:
    1. short_summary
    2. bullet_summary
    """
    if request.method == "OPTIONS":
        return jsonify({})

    text, error = get_text_from_json("text", "message")
    if error:
        return jsonify(error), 400

    result = run_summarizer_agent(text)
    return jsonify(result)


if __name__ == "__main__":
    # host="0.0.0.0" is important for Docker.
    # Inside a container, 127.0.0.1 would only be visible inside the container.
    app.run(host="0.0.0.0", port=5000, debug=True)
