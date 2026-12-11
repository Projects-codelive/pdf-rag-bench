import json
import sqlite3
from pathlib import Path
from config import SQLITE_PATH, MAX_HISTORY_TURNS


def _get_conn(db_path: Path | str = SQLITE_PATH) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn

def init_db(db_path: Path | str = SQLITE_PATH) -> None:
    db_path = Path(db_path)
    with _get_conn(db_path) as conn:
        conn.execute('''CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            notebook_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            citations TEXT,
            verification TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )''')
        conn.execute('''CREATE INDEX IF NOT EXISTS idx_messages_user_notebook ON messages (user_id, notebook_id)''')

def save_message(user_id: str, notebook_id: str, role: str, content: str, citations: list[dict] | None = None, verification: dict | None = None, db_path: Path | None = SQLITE_PATH) -> int:
    db_path = Path(db_path)
    role = role.lower()
    if role not in ("user", "assistant"):
        raise ValueError(f"Invalid role {role}")
    citations_json = json.dumps(citations) if citations is not None else None
    verification_json = json.dumps(verification) if verification is not None else None
    with _get_conn(db_path) as conn:
        cursor = conn.execute(
            """INSERT INTO messages (user_id, notebook_id, role, content, citations, verification)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (user_id, notebook_id, role, content, citations_json, verification_json),
        )
        newRowId = cursor.lastrowid
    return newRowId

def get_history(user_id: str, notebook_id: str, max_turns: int=MAX_HISTORY_TURNS, db_path: Path | str = SQLITE_PATH) -> list[dict]:
    db_path = Path(db_path)
    # One "turn" = 1 user question + 1 assistant answer, so calculate
    limit = max_turns * 2
    with _get_conn(db_path) as conn:
        cursor = conn.execute(
            """SELECT id, role, content, citations, verification, created_at
               FROM messages
               WHERE user_id = ? AND notebook_id = ?
               ORDER BY id DESC
               LIMIT ?""",
            (user_id, notebook_id, limit),
        )
        rows = cursor.fetchall()
    rows.reverse()
    history = []
    for row in rows:
        msg_id, role, content, citations_raw, verification_raw, created_at = row
        history.append(
            {
                "id": msg_id,
                "role": role,
                "content": content,
                "citations": json.loads(citations_raw) if citations_raw is not None else None,
                "verification": json.loads(verification_raw) if verification_raw is not None else None,
                "created_at": created_at,
            }
        )
    return history

def clear_history(user_id: str, notebook_id: str, db_path: Path | str = SQLITE_PATH) -> bool:
    db_path = Path(db_path)
    with _get_conn(db_path) as conn:
        conn.execute(
            """DELETE FROM messages WHERE user_id = ? AND notebook_id = ?""",
            (user_id, notebook_id),
        )
    return True

def rewrite_question(question: str, history: list[dict], llm) -> str:
    clean_question = question.strip()
    if not history or not clean_question:
        return clean_question
    lines = []
    for msg in history:
        role = msg["role"].capitalize()
        content = msg["content"]
        lines.append(f"{role}: {content}")
    transcript = "\n".join(lines)
    # Step 3: Build the 2-message prompt for the LLM
    system_prompt = (
        "Your ONLY job is to rewrite the user's follow-up question into a clear, "
        "self-contained search query using the chat history. "
        "Do NOT answer the question. "
        "If the question is already self-contained, return it unchanged. "
        "Output ONLY the rewritten question."
    )
    user_prompt = f"Chat history:\n{transcript}\n\nFollow-up question: {clean_question}"
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    rewritten = llm.generate(messages).strip()
    if rewritten:
        return rewritten
    return clean_question


if __name__ == "__main__":
    from common.providers import get_llm

    test_user = "test_user"
    test_nb = "test_notebook"

    print("--- 1. Initializing DB & Clearing Old Test Data ---")
    init_db()
    clear_history(test_user, test_nb)

    print("\n--- 2. Saving Sample Conversation ---")
    msg1_id = save_message(
        user_id=test_user,
        notebook_id=test_nb,
        role="user",
        content="What is LangChain?",
    )
    msg2_id = save_message(
        user_id=test_user,
        notebook_id=test_nb,
        role="assistant",
        content="LangChain is a Python framework for building LLM and RAG applications [1].",
        citations=[{"citation_id": 1, "file_name": "guide.pdf", "page_number": 3}],
        verification={"grounding_score": 1.0, "verdict": "verified"},
    )
    print(f"Saved message IDs: {msg1_id}, {msg2_id}")

    print("\n--- 3. Fetching History (Checking Order & JSON Parsing) ---")
    history = get_history(test_user, test_nb)
    print(f"Total messages loaded: {len(history)}")
    for msg in history:
        print(f"  [{msg['role']}] {msg['content']}")
        if msg["citations"]:
            print(f"     citations: {msg['citations']}")

    print("\n--- 4. Testing Question Rewriting ---")
    # Test A: Empty history should return the question unchanged (no LLM call)
    standalone_no_hist = rewrite_question("What is RAG?", [], llm=None)
    print(f"No history rewrite: '{standalone_no_hist}'")

    # Test B: Follow-up pronoun question with history using local Ollama
    try:
        llm = get_llm("ollama")
        follow_up = "What are its main use cases?"
        rewritten = rewrite_question(follow_up, history, llm)
        print(f"Original follow-up: '{follow_up}'")
        print(f"Rewritten query:    '{rewritten}'")
    except Exception as e:
        print(f"Ollama rewrite test failed (make sure Ollama is running): {e}")

    print("\n--- 5. Cleaning Up Test Data ---")
    clear_history(test_user, test_nb)
    print(f"Remaining messages after clear: {len(get_history(test_user, test_nb))}")