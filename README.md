# Mind+ — Local Multi-Agent Workflow Orchestrator

This upgrade retains the original FastAPI UI and endpoints while adding local LLM agents, dependency-aware execution, explainable priority scoring, persistent memory, and self-evaluation.

## Features

- **Planner Agent:** asks a local Ollama model to decompose a goal into a JSON task graph; validates the response and uses a deterministic fallback if the model is offline or returns invalid data.
- **Priority + Scheduler:** transparent urgency/impact/dependency scoring; topological scheduling prevents a task from being scheduled before its prerequisites.
- **Specialist Agents:** document summarization, research, presentation drafting, email drafting, coding assistance, and general analysis.
- **Research Agent:** optionally searches the live web using `ddgs`; if search is unavailable, it must disclose that rather than fabricate citations.
- **Memory:** stores brief completed-work summaries in SQLite and retrieves overlapping prior goals as context.
- **Evaluator:** checks task statuses and asks the local model for a conservative completeness score; deterministic evaluation is used if the model is unavailable.
- **Safety:** email agent drafts only; sending email still requires a separate explicit user action in the existing UI.

## 1. Requirements

Use Python 3.10+ (Python 3.11 is a good default). In a terminal opened in this folder:

```bash
python -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On macOS/Linux, activate with `source .venv/bin/activate` instead.

## 2. Install and start Ollama

1. Install Ollama from https://ollama.com/download.
2. Open a terminal and pull a local model:

```bash
ollama pull tinyllama
```

For stronger planning and summaries, if your RAM allows it, try `ollama pull qwen2.5:3b` and set `OLLAMA_MODEL=qwen2.5:3b` in your environment before starting Mind+.

Ollama should be running at `http://127.0.0.1:11434`. Verify with:

```bash
ollama list
```

## 3. Run Mind+

Keep `main.py` and `agents.py` in the same folder. Start the server:

```bash
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. API docs are at http://127.0.0.1:8000/docs and health status is at http://127.0.0.1:8000/health.

The first LLM task may take time on CPU. If Ollama is unavailable, planning falls back to deterministic rules and agent tasks are marked `failed` with a useful error; they are not falsely reported as successful.

## 4. Test with these goals

- `Summarize this document and draft an email with the key findings` (upload a text-readable PDF first)
- `Research the advantages and risks of local AI assistants and prepare a presentation`
- `Build a Python function that validates email addresses and explain how to test it`

For research tasks, install `ddgs` (included in requirements) and allow internet access. Search results are external/untrusted content; check source URLs yourself.

## 5. Main API endpoints

- `GET /` — workflow creation UI
- `GET /health` — app and Ollama status
- `GET /server-capabilities` — PDF, upload, SMTP, and local AI capabilities
- `POST /create-workflow` — plan, schedule, execute, evaluate, and store a workflow
- `GET /workflows/{workflow_id}` — retrieve workflow and task outputs
- `GET /workflow/{workflow_id}/calendar` — download an iCalendar file
- `GET /workflow/{workflow_id}/gcal-link` — create a Google Calendar link
- `POST /send-email` — explicitly send the completed workflow by email (SMTP must be configured)

## Important limitations

- This is a student-project foundation, not a production-secure multi-tenant service. Add authentication, per-user data isolation, rate limits, upload size limits, and stricter CORS before deployment.
- Local LLM output is probabilistic. Inspect generated code, summaries, and research citations.
- The current scheduler models task durations and orders them sequentially; it does not yet run parallel workers or use real calendar availability.
- Memory retrieval is a lightweight keyword-overlap baseline, not an embedding/vector database.
- Do not upload confidential documents unless you understand where local files and SQLite data are stored.
