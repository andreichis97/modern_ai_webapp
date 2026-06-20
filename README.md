# App part for Modern AI Web App Demo

This folder contains the Flask API server and the agent/tool layer.

## Files

- `app/main.py` - Flask routes
- `app/agents.py` - OpenAI Agents SDK orchestration and fallback behavior
- `app/tools.py` - tool functions used by agents and fallback logic
- `app/documents/course_notes.txt` - local document searched by the document agent
- `credentials.py.example` - template for your local API key file

## Minimal requirements

```bash
pip install flask openai-agents
```

## Run locally

Create a `credentials.py` file in the project root:

```python
OPENAI_API_KEY = "sk-..."
OPENAI_MODEL = "gpt-4.1-mini"
```

Then run:

```bash
python app/main.py
```

Test:

```bash
curl http://localhost:5000/health
curl http://localhost:5000/api/hello

curl -X POST http://localhost:5000/api/document \
  -H "Content-Type: application/json" \
  -d "{\"query\":\"What is Docker?\"}"
```

The app still works in fallback mode if `credentials.py` or `openai-agents` is missing.
