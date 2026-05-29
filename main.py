"""
main.py
-------
FastAPI backend for the Physiotherapy Assistant Chatbot.

Architecture (three explicit pipeline steps):
  1. RETRIEVAL   – contextualise query with chat history → fetch top-k chunks
                   from ChromaDB
  2. AUGMENTATION – format retrieved chunks with source/page citations into a
                    structured context string
  3. GENERATION  – call GPT-4o (JSON mode) to produce a structured response;
                   optionally call gpt-image-1 for diagrams

Session management:
  - In-memory store keyed by session_id
  - Full LangChain message history per session

Endpoints:
  POST   /chat                           – main conversational endpoint
  POST   /chat/image                     – ask for an image for the last query
  GET    /sessions/{session_id}/history  – retrieve session history
  DELETE /sessions/{session_id}          – clear / reset session
  GET    /health                         – liveness probe

Usage (development):
  uvicorn main:app --reload --port 8000
"""

from __future__ import annotations

import base64
import json
import logging
import os
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# LangChain / OpenAI imports
from langchain_community.vectorstores import Chroma
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from openai import OpenAI

# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

load_dotenv()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "db" / "chroma_db"
COLLECTION_NAME = "physio_rag"
TOP_K = 4                          # chunks returned per query
IMAGE_OUTPUT_DIR = BASE_DIR / "generated_images"
IMAGE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# ── Shared LLM / client instances ──────────────────────────────────────────
# ---------------------------------------------------------------------------

def _require_env(key: str) -> str:
    val = os.getenv(key)
    if not val:
        raise RuntimeError(f"Environment variable '{key}' is not set. Add it to .env")
    return val


_llm_text = ChatOpenAI(
    model="gpt-4o",
    temperature=0.2,
    model_kwargs={"response_format": {"type": "json_object"}},
)

_llm_contextualise = ChatOpenAI(model="gpt-4o-mini", temperature=0)

_openai_client: Optional[OpenAI] = None  # lazy-init


def get_openai_client() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI(api_key=_require_env("OPENAI_API_KEY"))
    return _openai_client


# ---------------------------------------------------------------------------
# ── Vector store (singleton) ────────────────────────────────────────────────
# ---------------------------------------------------------------------------

_vectorstore: Optional[Chroma] = None


def get_vectorstore() -> Chroma:
    """Load (or return cached) ChromaDB vectorstore."""
    global _vectorstore
    if _vectorstore is None:
        if not DB_DIR.exists():
            raise RuntimeError(
                f"ChromaDB not found at '{DB_DIR}'. "
                "Run 'python ingest.py' first to build the vector store."
            )
        log.info("Loading ChromaDB from %s …", DB_DIR)
        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=_require_env("OPENAI_API_KEY"),
        )
        _vectorstore = Chroma(
            persist_directory=str(DB_DIR),
            embedding_function=embeddings,
            collection_name=COLLECTION_NAME,
        )
        count = _vectorstore._collection.count()
        log.info("ChromaDB loaded — %d vectors in collection '%s'", count, COLLECTION_NAME)
    return _vectorstore


# ---------------------------------------------------------------------------
# ── Session store ───────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

SESSION_STORE: Dict[str, List[BaseMessage]] = {}


def get_session_history(session_id: str) -> List[BaseMessage]:
    if session_id not in SESSION_STORE:
        SESSION_STORE[session_id] = []
    return SESSION_STORE[session_id]


def clear_session_history(session_id: str) -> None:
    SESSION_STORE[session_id] = []


# ---------------------------------------------------------------------------
# ══════════════════════════════════════════════════════════════════════════
#   STEP 1 — RETRIEVAL
# ══════════════════════════════════════════════════════════════════════════
# ---------------------------------------------------------------------------

_CONTEXTUALISE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Given a chat history and the latest user question, reformulate the "
            "question so it is fully self-contained (no references like 'it', "
            "'they', 'that condition', etc.). "
            "Return ONLY the reformulated question, nothing else.",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

_contextualise_chain = _CONTEXTUALISE_PROMPT | _llm_contextualise | StrOutputParser()


def retrieval_step(
    user_input: str,
    chat_history: List[BaseMessage],
    k: int = TOP_K,
) -> List:
    """
    STEP 1 – RETRIEVAL
    ------------------
    • If there is chat history, reformulate the query to be standalone.
    • Run similarity search against ChromaDB.
    • Returns a list of LangChain Document objects.
    """
    if chat_history:
        standalone_query = _contextualise_chain.invoke(
            {"chat_history": chat_history, "input": user_input}
        )
        log.info("[RETRIEVAL] Reformulated query: %s", standalone_query)
    else:
        standalone_query = user_input

    vectorstore = get_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    docs = retriever.invoke(standalone_query)
    log.info("[RETRIEVAL] Retrieved %d chunks for query: '%s'", len(docs), standalone_query[:80])
    return docs


# ---------------------------------------------------------------------------
# ══════════════════════════════════════════════════════════════════════════
#   STEP 2 — AUGMENTATION
# ══════════════════════════════════════════════════════════════════════════
# ---------------------------------------------------------------------------


def augmentation_step(docs: List) -> str:
    """
    STEP 2 – AUGMENTATION
    ---------------------
    • Prepend source/page metadata to each chunk so the LLM can cite reliably.
    • Returns a single formatted context string that is injected into the prompt.
    """
    parts: List[str] = []
    for doc in docs:
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", doc.metadata.get("page_number", "unknown"))
        parts.append(f"[source: {Path(src).name}, page: {page}]\n{doc.page_content}")
    context = "\n\n---\n\n".join(parts)
    log.info("[AUGMENTATION] Built context string (%d chars, %d chunks)", len(context), len(parts))
    return context


# ---------------------------------------------------------------------------
# ══════════════════════════════════════════════════════════════════════════
#   STEP 3 — GENERATION
# ══════════════════════════════════════════════════════════════════════════
# ---------------------------------------------------------------------------

_QA_SYSTEM_PROMPT = """You are a physiotherapy assistant chatbot.

GOAL
Provide safe, practical physiotherapy guidance using ONLY the retrieved context below.

SAFETY RULES
- Do NOT diagnose. Do NOT prescribe medications. Do NOT claim certainty.
- If red flags are present (severe trauma, progressive weakness/numbness, \
bowel/bladder changes, fever, unexplained weight loss), advise urgent medical care.
- If the context does not contain the answer, say: \
"I don't know based on the provided documents."
- Keep answers concise and actionable (bullet points preferred).
- Cite chunks using their headers, e.g. [source: filename, page: N].
- If the user question is underspecified, include up to 2 clarifying questions.

OUTPUT – return valid JSON matching this schema exactly:
{{
  "answer": "Markdown answer",
  "clarifying_questions": [],
  "red_flags": [],
  "home_exercises": [
    {{
      "name": "...",
      "steps": ["..."],
      "dosage": "...",
      "avoid_if": ["..."]
    }}
  ],
  "citations": ["source: ..., page: ...", "..."],
  "image": {{
    "should_generate": true,
    "type": "exercise_diagram | posture_correction | anatomy_schematic",
    "prompt": "Instructional medical-safe diagram prompt (no real photos, non-graphic).",
    "alt_text": "Short accessibility description"
  }}
}}
"""

_QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", _QA_SYSTEM_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "User question: {input}\n\nRetrieved context:\n{context}"),
    ]
)


def generation_step(
    user_input: str,
    context: str,
    chat_history: List[BaseMessage],
) -> dict:
    """
    STEP 3 – GENERATION
    --------------------
    • Calls GPT-4o with JSON-mode enabled.
    • Returns a parsed Python dict matching the output schema above.
    """
    raw: str = (
        _QA_PROMPT
        | _llm_text
        | StrOutputParser()
    ).invoke(
        {
            "input": user_input,
            "context": context,
            "chat_history": chat_history,
        }
    )
    result = json.loads(raw)
    log.info("[GENERATION] Response keys: %s", list(result.keys()))
    return result


# ---------------------------------------------------------------------------
# ── Image generation ────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------


def image_generation_step(prompt: str, filename: str | None = None) -> str:
    """
    Generate a 1024×1024 instructional diagram using gpt-image-1.
    Saves the PNG to IMAGE_OUTPUT_DIR and returns the absolute file path.
    """
    if filename is None:
        filename = f"physio_{uuid.uuid4().hex[:8]}.png"
    out_path = IMAGE_OUTPUT_DIR / filename

    log.info("[IMAGE] Generating image with prompt: %s …", prompt[:80])
    client = get_openai_client()
    img = client.images.generate(
        model="gpt-image-1",
        prompt=prompt,
        size="1024x1024",
    )
    b64 = img.data[0].b64_json
    with open(out_path, "wb") as fh:
        fh.write(base64.b64decode(b64))
    log.info("[IMAGE] Saved to %s", out_path)
    return str(out_path)


# ---------------------------------------------------------------------------
# ── Full pipeline ───────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------


def run_pipeline(
    session_id: str,
    user_input: str,
    generate_image: bool = False,
) -> Tuple[dict, Optional[str]]:
    """
    Wire the three steps together and manage session history.

    Returns:
        (result_dict, image_path_or_None)
    """
    chat_history = get_session_history(session_id)

    # 1 – Retrieve
    docs = retrieval_step(user_input, chat_history)

    # 2 – Augment
    context = augmentation_step(docs)

    # 3 – Generate
    result = generation_step(user_input, context, chat_history)

    # Optional image generation
    image_path: Optional[str] = None
    img_info = result.get("image", {})
    if generate_image and img_info.get("should_generate") and img_info.get("prompt"):
        image_path = image_generation_step(img_info["prompt"])

    # Persist to session
    chat_history.extend(
        [
            HumanMessage(content=user_input),
            AIMessage(content=json.dumps(result, ensure_ascii=False)),
        ]
    )

    return result, image_path


# ---------------------------------------------------------------------------
# ══════════════════════════════════════════════════════════════════════════
#   FastAPI application
# ══════════════════════════════════════════════════════════════════════════
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Physiotherapy Assistant API",
    description=(
        "RAG-powered physiotherapy chatbot with conversational memory, "
        "citation-aware retrieval and on-demand diagram generation."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Pydantic models ──────────────────────────────────────────────────────────


class ChatRequest(BaseModel):
    session_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique session identifier. Auto-generated when omitted.",
    )
    message: str = Field(..., description="User's question or message.")
    generate_image: bool = Field(
        default=False,
        description=(
            "Set to true to automatically generate a diagram when the "
            "response suggests one is helpful."
        ),
    )


class HomeExercise(BaseModel):
    name: str
    steps: List[str]
    dosage: str
    avoid_if: List[str]


class ImageInfo(BaseModel):
    should_generate: bool
    type: str
    prompt: str
    alt_text: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    clarifying_questions: List[str] = []
    red_flags: List[str] = []
    home_exercises: List[HomeExercise] = []
    citations: List[str] = []
    image: Optional[ImageInfo] = None
    image_path: Optional[str] = None  # local path when image was generated


class ImageRequest(BaseModel):
    session_id: str
    prompt: Optional[str] = Field(
        default=None,
        description=(
            "Custom image prompt. If omitted the prompt from the last "
            "assistant response for this session is used."
        ),
    )


class ImageResponse(BaseModel):
    session_id: str
    image_path: str
    prompt_used: str


class HistoryMessage(BaseModel):
    role: str   # "human" | "ai"
    content: str


class SessionHistoryResponse(BaseModel):
    session_id: str
    messages: List[HistoryMessage]


# ── Endpoints ────────────────────────────────────────────────────────────────


@app.get("/health", tags=["Utility"])
def health():
    """Liveness probe."""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
def chat(req: ChatRequest):
    """
    Main conversational endpoint.

    Flow:
      1. Retrieval  – contextualise query with history, fetch chunks from ChromaDB
      2. Augmentation – attach source/page metadata to each chunk
      3. Generation – GPT-4o (JSON mode) produces structured response
      4. (optional) Image generation when generate_image=true
    """
    try:
        result, image_path = run_pipeline(
            session_id=req.session_id,
            user_input=req.message,
            generate_image=req.generate_image,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        log.exception("Unexpected error in /chat")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return ChatResponse(
        session_id=req.session_id,
        answer=result.get("answer", ""),
        clarifying_questions=result.get("clarifying_questions", []),
        red_flags=result.get("red_flags", []),
        home_exercises=[HomeExercise(**e) for e in result.get("home_exercises", [])],
        citations=result.get("citations", []),
        image=ImageInfo(**result["image"]) if result.get("image") else None,
        image_path=image_path,
    )


@app.post("/chat/image", response_model=ImageResponse, tags=["Chat"])
def generate_image_for_session(req: ImageRequest):
    """
    Generate (or regenerate) an instructional diagram for a session.

    • If `prompt` is provided, that prompt is used directly.
    • Otherwise the image prompt from the last AI message in the session
      is extracted and used.
    """
    history = get_session_history(req.session_id)
    if not history:
        raise HTTPException(
            status_code=404,
            detail=f"Session '{req.session_id}' not found or empty. Start a /chat first.",
        )

    prompt_used = req.prompt
    if not prompt_used:
        # Walk history backwards to find the last AI message with an image prompt
        for msg in reversed(history):
            if isinstance(msg, AIMessage):
                try:
                    data = json.loads(msg.content)
                    img_prompt = data.get("image", {}).get("prompt")
                    if img_prompt:
                        prompt_used = img_prompt
                        break
                except (json.JSONDecodeError, AttributeError):
                    continue

    if not prompt_used:
        raise HTTPException(
            status_code=422,
            detail=(
                "No image prompt found in session history and none was provided. "
                "Include a 'prompt' in the request body."
            ),
        )

    try:
        path = image_generation_step(prompt_used)
    except Exception as exc:
        log.exception("Image generation failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return ImageResponse(
        session_id=req.session_id,
        image_path=path,
        prompt_used=prompt_used,
    )


@app.get(
    "/sessions/{session_id}/history",
    response_model=SessionHistoryResponse,
    tags=["Sessions"],
)
def get_history(session_id: str):
    """Return the full chat history for a session."""
    raw = get_session_history(session_id)
    messages: List[HistoryMessage] = []
    for msg in raw:
        role = "human" if isinstance(msg, HumanMessage) else "ai"
        messages.append(HistoryMessage(role=role, content=msg.content))
    return SessionHistoryResponse(session_id=session_id, messages=messages)


@app.delete("/sessions/{session_id}", tags=["Sessions"])
def delete_session(session_id: str):
    """Clear and reset the chat history for a session."""
    clear_session_history(session_id)
    return {"detail": f"Session '{session_id}' cleared."}


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

