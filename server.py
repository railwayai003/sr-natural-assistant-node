import gc
import os
import re
import threading
import time
from typing import Optional

from fastapi import FastAPI
from huggingface_hub import hf_hub_download
from llama_cpp import Llama
from pydantic import BaseModel, Field
import sympy as sp

MODEL_REPO = os.getenv("MODEL_REPO", "bartowski/google_gemma-3-1b-it-GGUF")
MODEL_FILE = os.getenv("MODEL_FILE", "google_gemma-3-1b-it-Q4_K_M.gguf")
MODEL_DIR = os.getenv("MODEL_DIR", "/tmp/models")
NODE_NAME = "Node 3 — Natural Assistant & Explainer (Gemma-3-1B-IT)"

SYSTEM_PROMPTS = {
    "chat": (
        "You are a warm, smart, natural human-like AI assistant. "
        "Reply clearly in the user's language (Hindi, Hinglish, or English). "
        "Give helpful, well-structured explanations without robotic filler. "
        "Keep answers concise, accurate, and easy to read on mobile."
    ),
    "plan": (
        "You are a clear step-by-step explainer and planner. "
        "Break down the user's request into practical, numbered steps in their language "
        "(Hindi, Hinglish, or English). Be concrete and concise."
    ),
}

app = FastAPI(title="SR Natural Assistant Node (Node 3)", version="1.0.0")

_llm: Optional[Llama] = None
_llm_lock = threading.Lock()
_load_lock = threading.Lock()
_load_status = {"ready": False, "loading": False, "error": None, "path": None}


def _ensure_model() -> Llama:
    global _llm
    if _llm is not None:
        return _llm
    with _load_lock:
        if _llm is not None:
            return _llm
        _load_status["loading"] = True
        _load_status["error"] = None
        try:
            os.makedirs(MODEL_DIR, exist_ok=True)
            model_path = hf_hub_download(
                repo_id=MODEL_REPO,
                filename=MODEL_FILE,
                local_dir=MODEL_DIR,
            )
            _llm = Llama(
                model_path=model_path,
                n_ctx=1024,
                n_threads=2,
                n_batch=256,
                use_mmap=True,
                use_mlock=False,
                verbose=False,
            )
            _load_status["path"] = model_path
            _load_status["ready"] = True
            return _llm
        except Exception as exc:
            _load_status["error"] = str(exc)
            raise
        finally:
            _load_status["loading"] = False


@app.on_event("startup")
def startup_preload() -> None:
    threading.Thread(target=_safe_preload, daemon=True).start()


def _safe_preload() -> None:
    try:
        _ensure_model()
    except Exception:
        pass


def solve_math_exact(text: str) -> Optional[str]:
    """Extract and solve arithmetic/algebraic expressions with SymPy."""
    cleaned = (
        text.replace("×", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace("^", "**")
        .replace(",", "")
    )
    candidates = re.findall(r"(?:\d+(?:\.\d+)?|\()[\d\.\s\+\-\*/\(\)\*\*]+(?:\d|\))", cleaned)
    if not candidates:
        return None
    expr_str = max(candidates, key=len).strip()
    if not any(op in expr_str for op in ("+", "-", "*", "/")):
        return None
    if len(expr_str) > 120:
        return None
    try:
        expr = sp.sympify(expr_str)
        val = sp.simplify(expr)
        if val.is_Integer:
            return f"{expr_str} = {int(val)}"
        num = float(val.evalf())
        if num.is_integer():
            return f"{expr_str} = {int(num)}"
        return f"{expr_str} = {round(num, 6)}"
    except Exception:
        return None


class AskRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    user_id: str = Field(default="default")
    mode: str = Field(default="chat")
    max_tokens: int = Field(default=320, ge=32, le=512)


@app.get("/")
def health():
    return {
        "status": "ok" if _load_status["ready"] else "warming_up",
        "node": NODE_NAME,
        "model_repo": MODEL_REPO,
        "model_file": MODEL_FILE,
        "ready": _load_status["ready"],
        "loading": _load_status["loading"],
        "error": _load_status["error"],
    }


@app.post("/ask")
def ask(req: AskRequest):
    t0 = time.perf_counter()
    mode = req.mode if req.mode in SYSTEM_PROMPTS else "chat"
    math_result = solve_math_exact(req.message)

    try:
        llm = _ensure_model()
    except Exception as exc:
        return {
            "ok": False,
            "node": NODE_NAME,
            "model": MODEL_FILE,
            "reply": f"Model load error: {exc}",
            "math_result": math_result,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    sys_prompt = SYSTEM_PROMPTS[mode]
    user_content = f"{sys_prompt}\n\n"
    if math_result:
        user_content += f"[Exact verified math calculation: {math_result}]\n"
    user_content += f"User message: {req.message}"

    # Gemma-3 chat templates expect alternating user/assistant turns without a separate system role
    messages = [{"role": "user", "content": user_content}]

    with _llm_lock:
        out = llm.create_chat_completion(
            messages=messages,
            max_tokens=req.max_tokens,
            temperature=0.6 if mode == "chat" else 0.35,
            top_p=0.9,
            repeat_penalty=1.1,
        )
        gc.collect()

    reply = (out["choices"][0]["message"]["content"] or "").strip()
    if math_result and math_result.split("=")[-1].strip() not in reply:
        reply = f"{reply}\n\nExact Math: {math_result}"

    return {
        "ok": True,
        "node": NODE_NAME,
        "model": MODEL_FILE,
        "user_id": req.user_id,
        "mode": mode,
        "reply": reply,
        "math_result": math_result,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
