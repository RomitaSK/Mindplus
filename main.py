import json
import os
import re
import sqlite3
import uuid
from contextlib import contextmanager, asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import httpx
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

# ============================================================
# MIND+ — Intelligent AI Workflow Management System
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "mindplus.db"
HTML_PATH = BASE_DIR / "index.html"
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

AI_MODE = os.getenv("MINDPLUS_AI", "rules").strip().lower()
OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://127.0.0.1:11434/api/generate"
)
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


def utc_now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def get_connection():
    conn = sqlite3.connect(str(DB_PATH), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def initialize_database():
    """Create tables and migrate existing databases without deleting data."""
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS workflows (
                id TEXT PRIMARY KEY,
                goal TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL,
                ai_mode TEXT NOT NULL DEFAULT 'rules'
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS tasks (
                id TEXT PRIMARY KEY,
                workflow_id TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT DEFAULT '',
                priority INTEGER DEFAULT 1,
                dependencies TEXT DEFAULT '[]',
                status TEXT DEFAULT 'pending',
                result TEXT DEFAULT '',
                FOREIGN KEY (workflow_id)
                    REFERENCES workflows(id)
                    ON DELETE CASCADE
            )
        """)

        # Add missing columns to an older workflows table.
        workflow_columns = {
            row["name"]
            for row in conn.execute(
                "PRAGMA table_info(workflows)"
            ).fetchall()
        }

        if "ai_mode" not in workflow_columns:
            conn.execute("""
                ALTER TABLE workflows
                ADD COLUMN ai_mode TEXT NOT NULL DEFAULT 'rules'
            """)

        # Add missing columns to an older tasks table.
        task_columns = {
            row["name"]
            for row in conn.execute(
                "PRAGMA table_info(tasks)"
            ).fetchall()
        }

        migrations = {
            "description": "TEXT DEFAULT ''",
            "priority": "INTEGER DEFAULT 1",
            "dependencies": "TEXT DEFAULT '[]'",
            "status": "TEXT DEFAULT 'pending'",
            "result": "TEXT DEFAULT ''"
        }

        for column, sql_type in migrations.items():
            if column not in task_columns:
                conn.execute(
                    f"ALTER TABLE tasks ADD COLUMN {column} {sql_type}"
                )

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_tasks_workflow_id
            ON tasks(workflow_id)
        """)


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_database()
    yield


app = FastAPI(
    title="Mind+ AI Workflow Management System",
    description="Local-first intelligent workflow planning and execution",
    version="2.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:8000",
        "http://localhost:8000"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


class WorkflowRequest(BaseModel):
    goal: str = Field(min_length=1, max_length=5000)


# ============================================================
# LOCAL AI
# ============================================================

async def ask_local_ai(prompt: str) -> Optional[str]:
    """Call a local Ollama model. Return None if unavailable."""
    if AI_MODE != "ollama":
        return None

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False
    }

    try:
        async with httpx.AsyncClient(
                timeout=httpx.Timeout(180.0)
        ) as client:
            response = await client.post(OLLAMA_URL, json=payload)
            response.raise_for_status()
            data = response.json()

        answer = data.get("response", "").strip()
        if not answer:
            print("Ollama returned an empty response.")
            return None

        return answer

    except httpx.HTTPStatusError as exc:
        print(
            "Ollama HTTP error:",
            exc.response.status_code,
            exc.response.text[:500]
        )
    except httpx.RequestError as exc:
        print("Cannot connect to Ollama:", str(exc))
    except (ValueError, AttributeError) as exc:
        print("Invalid Ollama response:", str(exc))

    return None


def parse_json_array(text: str):
    """Parse a JSON array, including one wrapped in a Markdown code fence."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)

    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass

    start = text.find("[")
    end = text.rfind("]")
    if start >= 0 and end > start:
        try:
            data = json.loads(text[start:end + 1])
            if isinstance(data, list):
                return data
        except json.JSONDecodeError:
            pass

    return None


# ============================================================
# DOCUMENT EXTRACTION
# ============================================================

def extract_document_text(document_id: str) -> str:
    if not re.fullmatch(r"[a-f0-9]{32}", document_id):
        raise HTTPException(status_code=400, detail="Invalid document ID.")

    path = (UPLOAD_DIR / f"{document_id}.txt").resolve()

    if path.parent != UPLOAD_DIR.resolve() or not path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Uploaded document was not found. Please upload it again."
        )

    return path.read_text(encoding="utf-8")


@app.post("/upload-document")
async def upload_document(file: UploadFile = File(...)):
    filename = Path(file.filename or "document.txt").name
    extension = Path(filename).suffix.lower()

    if extension not in {".pdf", ".txt"}:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are supported."
        )

    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    await file.close()

    if not raw:
        raise HTTPException(status_code=400, detail="The file is empty.")

    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Maximum document size is 10 MB."
        )

    if extension == ".txt":
        try:
            extracted_text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise HTTPException(
                status_code=400,
                detail="Could not read the TXT file as UTF-8."
            )
    else:
        try:
            from pypdf import PdfReader

            reader = PdfReader(__import__("io").BytesIO(raw))
            extracted_text = "\n".join(
                page.extract_text() or "" for page in reader.pages
            )
        except Exception as exc:
            print("PDF extraction error:", str(exc))
            raise HTTPException(
                status_code=400,
                detail="Could not read this PDF. Please check that it is valid."
            )

        if not extracted_text.strip():
            raise HTTPException(
                status_code=400,
                detail=(
                    "No selectable text was found. This may be a scanned PDF "
                    "and requires OCR before upload."
                )
            )

    document_id = uuid.uuid4().hex
    target = UPLOAD_DIR / f"{document_id}.txt"
    target.write_text(extracted_text, encoding="utf-8")

    return {
        "document_id": document_id,
        "filename": filename,
        "characters": len(extracted_text)
    }


# ============================================================
# TASK PLANNING
# ============================================================

def rule_based_plan(goal: str):
    lower = goal.lower()
    tasks = []

    def add(title, description, kind, dependencies=None):
        tasks.append({
            "id": uuid.uuid4().hex,
            "title": title,
            "description": description,
            "kind": kind,
            "priority": 5,
            "dependencies": dependencies or [],
            "status": "pending",
            "result": ""
        })
        return tasks[-1]["id"]

    document_id = add(
        "Understand the request",
        f"Review the goal and identify the required outcome: {goal}",
        "analyze"
    )

    if any(word in lower for word in [
        "document", "pdf", "report", "uploaded file", "summarize"
    ]):
        read_id = add(
            "Read document",
            "Extract and organize the uploaded document text.",
            "document",
            [document_id]
        )
        add(
            "Summarize document",
            "Prepare a concise summary of the extracted content.",
            "summary",
            [read_id]
        )

    if any(word in lower for word in [
        "research", "literature", "paper", "study", "investigate"
    ]):
        add(
            "Research related topics",
            "Identify key concepts, questions and research directions. "
            "Live web search is not configured in this version.",
            "research",
            [document_id]
        )

    if any(word in lower for word in [
        "presentation", "powerpoint", "slides", "ppt"
    ]):
        add(
            "Prepare presentation outline",
            "Create a structured presentation outline.",
            "presentation",
            [document_id]
        )

    if any(word in lower for word in ["email", "e-mail", "mail draft"]):
        add(
            "Draft email",
            "Prepare an email draft for review. Nothing will be sent automatically.",
            "email",
            [document_id]
        )

    if any(word in lower for word in [
        "schedule", "plan my day", "organize my tasks", "daily plan"
    ]):
        add(
            "Create action plan",
            "Break the goal into manageable actions and suggest an order.",
            "action_plan",
            [document_id]
        )

    if len(tasks) == 1:
        add(
            "Create actionable steps",
            "Convert the request into practical, ordered actions.",
            "action_plan",
            [document_id]
        )

    return tasks


async def create_plan(goal: str):
    if AI_MODE == "ollama":
        prompt = f"""
You are the planning agent in Mind+, a workflow management system.

Break this goal into 3 to 7 concrete, practical tasks:
{goal}

Return ONLY a valid JSON array. Each array item must contain:
- "title": short task title
- "description": clear instructions
- "priority": integer from 1 to 5, where 5 is highest
- "dependencies": list of earlier task titles this task needs

Rules:
- Use only dependencies that refer to tasks in your own response.
- Order tasks so prerequisites appear first.
- Do not claim to have performed actions that have not occurred.
- Do not claim to browse the live internet, send emails, or access unavailable tools.
"""
        answer = await ask_local_ai(prompt)
        data = parse_json_array(answer) if answer else None

        if data:
            planned = []
            title_to_id = {}

            for item in data[:10]:
                if not isinstance(item, dict):
                    continue

                title = str(item.get("title", "")).strip()[:200]
                description = str(item.get("description", "")).strip()[:2000]

                if not title:
                    continue

                task_id = uuid.uuid4().hex
                priority = item.get("priority", 3)

                try:
                    priority = max(1, min(5, int(priority)))
                except (ValueError, TypeError):
                    priority = 3

                planned.append({
                    "id": task_id,
                    "title": title,
                    "description": description or title,
                    "kind": "ai_task",
                    "priority": priority,
                    "dependencies": [],
                    "dependency_titles": item.get("dependencies", []),
                    "status": "pending",
                    "result": ""
                })
                title_to_id[title.lower()] = task_id

            if planned:
                for task in planned:
                    dependency_titles = task.pop("dependency_titles", [])
                    if not isinstance(dependency_titles, list):
                        dependency_titles = []

                    resolved = []
                    for dep_title in dependency_titles:
                        if isinstance(dep_title, str):
                            dep_id = title_to_id.get(dep_title.strip().lower())
                            if dep_id and dep_id != task["id"]:
                                resolved.append(dep_id)
                    task["dependencies"] = list(dict.fromkeys(resolved))

                return planned

        print("AI planning failed; using rule-based planning.")

    return rule_based_plan(goal)


# ============================================================
# TASK EXECUTION AGENTS
# ============================================================

def extractive_summary(text: str, max_sentences: int = 5):
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return "The document contains no extractable text."

    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    return " ".join(sentences[:max_sentences])[:3500]


async def execute_task(task: dict, goal: str, document_text: str):
    title = task["title"]
    description = task["description"]
    kind = task.get("kind", "ai_task")

    if kind == "document":
        if not document_text:
            return (
                "No document was attached. Upload a PDF or TXT document "
                "and create the workflow again."
            )
        return (
            f"Document text extracted successfully. "
            f"Character count: {len(document_text)}."
        )

    if kind == "summary":
        if not document_text:
            return (
                "A document is required for this task. Upload one and retry."
            )

        prompt = f"""
Summarize the following document accurately.
Do not add unsupported facts. Highlight the main points and conclusions.

DOCUMENT:
{document_text[:24000]}
"""
        answer = await ask_local_ai(prompt)
        if answer:
            return answer

        return (
                "Extractive summary (fallback; not an AI-generated summary):\n"
                + extractive_summary(document_text)
        )

    if kind == "research":
        prompt = f"""
Create a preliminary research plan for this goal:
{goal}

List the questions to investigate, useful keywords, and evidence to seek.
Do not claim to have performed live web searches or verified sources.
"""
        answer = await ask_local_ai(prompt)
        if answer:
            return answer
        return (
            "Live web research is not connected. Suggested next step: search "
            "reliable sources using the goal and record each source, date, "
            "main finding, and limitation."
        )

    if kind == "email":
        prompt = f"""
Draft an email for this goal: {goal}
Provide a subject and professional body. Do not send it.
"""
        answer = await ask_local_ai(prompt)
        if answer:
            return answer
        return (
            "Email draft:\n"
            f"Subject: Regarding {goal[:100]}\n\n"
            "Hello,\n\n"
            f"I am writing regarding {goal}.\n"
            "Please let me know the next steps.\n\n"
            "Best regards"
        )

    if kind == "presentation":
        prompt = f"""
Create a presentation outline for this goal: {goal}
Provide a title and 5 to 8 slides with concise bullet points.
"""
        answer = await ask_local_ai(prompt)
        if answer:
            return answer
        return (
            f"Presentation outline for: {goal}\n"
            "1. Title and introduction\n"
            "2. Background and problem\n"
            "3. Objectives\n"
            "4. Proposed approach\n"
            "5. Key details\n"
            "6. Expected outcomes\n"
            "7. Conclusion and next steps"
        )

    prompt = f"""
You are an execution agent in Mind+.
User goal: {goal}
Task title: {title}
Task instructions: {description}

Complete this task as far as possible using only the information provided.
Be transparent about limitations. Do not claim external actions were performed.
"""
    answer = await ask_local_ai(prompt)

    if answer:
        return answer

    return (
        f"Task prepared: {title}\n\n"
        f"{description}\n\n"
        "The local AI model was unavailable or AI mode is disabled. "
        "This is a rule-based fallback, not an AI-generated result."
    )


async def execute_plan(tasks: list, goal: str, document_text: str):
    """Execute tasks after their dependencies have completed."""
    by_id = {task["id"]: task for task in tasks}
    completed = set()
    execution_order = []

    for task in tasks:
        deps = task.get("dependencies", [])
        if not isinstance(deps, list):
            task["status"] = "failed"
            task["result"] = "Invalid dependency list."
            continue

        unknown = [dep for dep in deps if dep not in by_id]
        if unknown:
            task["status"] = "failed"
            task["result"] = "A dependency references an unknown task."

    remaining = {
        task["id"]
        for task in tasks
        if task["status"] == "pending"
    }

    max_iterations = len(tasks) + 1
    iterations = 0

    while remaining and iterations < max_iterations:
        iterations += 1
        progressed = False

        available = [
            by_id[task_id]
            for task_id in remaining
            if all(
                dep in completed
                for dep in by_id[task_id].get("dependencies", [])
            )
        ]

        available.sort(
            key=lambda task: task.get("priority", 1),
            reverse=True
        )

        if not available:
            for task_id in list(remaining):
                task = by_id[task_id]
                task["status"] = "blocked"
                task["result"] = (
                    "Blocked because a dependency failed, was blocked, "
                    "or a dependency cycle exists."
                )
                remaining.remove(task_id)
            break

        for task in available:
            task_id = task["id"]

            try:
                result = await execute_task(task, goal, document_text)
                task["result"] = result
                task["status"] = "completed"
                completed.add(task_id)
                execution_order.append(task["title"])
            except Exception as exc:
                print("Task execution failed:", task["title"], str(exc))
                task["status"] = "failed"
                task["result"] = (
                    "This task could not be completed. Check the backend "
                    "terminal for diagnostic details."
                )

            remaining.discard(task_id)
            progressed = True

        if not progressed:
            break

    if remaining:
        for task_id in remaining:
            by_id[task_id]["status"] = "blocked"
            by_id[task_id]["result"] = "Task could not be scheduled."

    return execution_order


# ============================================================
# API ENDPOINTS
# ============================================================

@app.get("/health")
async def health():
    model_available = False
    model_message = "AI disabled; rule-based mode is active."

    if AI_MODE == "ollama":
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                response = await client.get(
                    OLLAMA_URL.replace("/api/generate", "/api/tags")
                )
                response.raise_for_status()
                models = response.json().get("models", [])
                model_names = [
                    item.get("name", "") for item in models
                ]
                model_available = any(
                    name == OLLAMA_MODEL
                    or name.startswith(OLLAMA_MODEL + ":")
                    for name in model_names
                )

                model_message = (
                    "Ollama is connected and the configured model is available."
                    if model_available
                    else "Ollama is running, but the configured model was not found."
                )
        except Exception:
            model_message = (
                "Cannot connect to Ollama. Check that Ollama is installed "
                "and running."
            )

    return {
        "status": "ok",
        "ai_mode": AI_MODE,
        "model": OLLAMA_MODEL if AI_MODE == "ollama" else None,
        "model_available": model_available,
        "message": model_message
    }


@app.post("/create-workflow")
async def create_workflow(
        request: WorkflowRequest,
        document_id: Optional[str] = None
):
    goal = request.goal.strip()
    if not goal:
        raise HTTPException(
            status_code=422,
            detail="Please enter a workflow goal."
        )

    document_text = ""
    if document_id:
        document_text = extract_document_text(document_id)

    tasks = await create_plan(goal)
    execution_order = await execute_plan(tasks, goal, document_text)

    completed_count = sum(
        task["status"] == "completed" for task in tasks
    )
    failed_count = sum(
        task["status"] in {"failed", "blocked"} for task in tasks
    )

    if failed_count == 0:
        workflow_status = "completed"
    elif completed_count:
        workflow_status = "partially_completed"
    else:
        workflow_status = "failed"

    workflow_id = uuid.uuid4().hex
    created_at = utc_now()

    try:
        with get_connection() as conn:
            conn.execute("""
                INSERT INTO workflows
                (id, goal, status, created_at, ai_mode)
                VALUES (?, ?, ?, ?, ?)
            """, (
                workflow_id,
                goal,
                workflow_status,
                created_at,
                AI_MODE
            ))

            for task in tasks:
                conn.execute("""
                    INSERT INTO tasks
                    (id, workflow_id, title, description, priority,
                     dependencies, status, result)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    task["id"],
                    workflow_id,
                    task["title"],
                    task["description"],
                    task.get("priority", 1),
                    json.dumps(task.get("dependencies", [])),
                    task["status"],
                    task.get("result", "")
                ))

    except sqlite3.Error as exc:
        print("Database save failed:", str(exc))
        raise HTTPException(
            status_code=500,
            detail=(
                "The workflow could not be saved. Please restart the backend "
                "and check the database migration."
            )
        )

    return {
        "workflow_id": workflow_id,
        "goal": goal,
        "status": workflow_status,
        "created_at": created_at,
        "ai_mode": AI_MODE,
        "execution_order": execution_order,
        "tasks": tasks,
        "message": (
            "Workflow created successfully."
            if workflow_status == "completed"
            else "Workflow created, but some tasks need attention."
        )
    }


@app.get("/workflows")
async def list_workflows():
    try:
        with get_connection() as conn:
            rows = conn.execute("""
                SELECT id, goal, status, created_at, ai_mode
                FROM workflows
                ORDER BY created_at DESC
                LIMIT 100
            """).fetchall()

        return {"workflows": [dict(row) for row in rows]}

    except sqlite3.Error as exc:
        print("Workflow history error:", str(exc))
        raise HTTPException(
            status_code=500,
            detail="Workflow history is temporarily unavailable."
        )


@app.get("/workflows/{workflow_id}")
async def get_workflow(workflow_id: str):
    with get_connection() as conn:
        workflow = conn.execute(
            "SELECT * FROM workflows WHERE id = ?",
            (workflow_id,)
        ).fetchone()

        if not workflow:
            raise HTTPException(
                status_code=404,
                detail="Workflow not found."
            )

        task_rows = conn.execute("""
            SELECT * FROM tasks
            WHERE workflow_id = ?
            ORDER BY rowid ASC
        """, (workflow_id,)).fetchall()

    tasks = []
    for row in task_rows:
        item = dict(row)
        try:
            item["dependencies"] = json.loads(
                item.get("dependencies") or "[]"
            )
        except (json.JSONDecodeError, TypeError):
            item["dependencies"] = []
        tasks.append(item)

    return {
        "workflow": dict(workflow),
        "tasks": tasks
    }


@app.delete("/workflows/{workflow_id}")
async def delete_workflow(workflow_id: str):
    """Delete one workflow. Its tasks are removed by ON DELETE CASCADE."""
    with get_connection() as conn:
        cursor = conn.execute(
            "DELETE FROM workflows WHERE id = ?",
            (workflow_id,)
        )
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Workflow not found.")
    return {"message": "Workflow deleted successfully."}


@app.delete("/workflows")
async def delete_all_workflows():
    """Delete all saved workflows and their related tasks."""
    with get_connection() as conn:
        conn.execute("DELETE FROM workflows")
    return {"message": "All workflow history deleted."}


@app.get("/", response_class=HTMLResponse)
async def homepage():
    if not HTML_PATH.is_file():
        return HTMLResponse(
            "<h1>Mind+ backend is running</h1>"
            "<p>Place index.html beside main.py to load the frontend.</p>",
            status_code=200
        )

    return HTMLResponse(
        HTML_PATH.read_text(encoding="utf-8")
    )


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
