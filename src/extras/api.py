import json
from pathlib import Path
from typing import Generator
from fastapi import FastAPI
import uvicorn
from pydantic import BaseModel
from starlette.responses import HTMLResponse, FileResponse, StreamingResponse
from starlette.staticfiles import StaticFiles

from ..pipeline import load_model

app = FastAPI()
history: list[dict] = []
model, tokens = load_model()
tokenizer, mod = model._get_generator()

class Msg(BaseModel):
    text: str

def run():
    uvicorn.run("src.extras.api:app", host="0.0.0.0", port=8088, reload=True)

@app.get("/messages")
def get_messages():
    # Zwraca aktualną listę
    return {"messages": history}
@app.get("/", response_class=HTMLResponse)
def get():
    return FileResponse(Path(__file__).parent / "index.html")

def answer_llm(
    query: str | None = None,
) -> Generator[str, None, None]:
    query = query or ""
    model.set_prompt(query)
    matched_chunks = model.find_matches(tokens, k=5)
    retrieved_sources = [
        chunk.to_minimal_source() for chunk in matched_chunks
    ]
    yield from model.chat_answer(model.build_prompt(retrieved_sources), tokenizer, mod, history)

@app.post("/question")
def question(msg: Msg):
    history.append({"role": "user", "text": msg.text})
    return {"messages": history}

@app.post("/answer")
def answer(msg: Msg):

    def stream_answer():
        wait_think = True
        wait = True
        think = ""
        full_response = ""
        chunks = []
        for token in answer_llm(msg.text):
            full_response += token
            if not token.isspace() and "<think>" in full_response and "</think>" in full_response:
                if not wait:
                    chunks.append(token)
                    yield json.dumps({
                        "type": "answer",
                        "content": token
                    }) + "\n"
                else:
                    wait = False
            else:
                think += token
                if "<think>" in think and not wait_think:
                    yield json.dumps({
                        "type": "think",
                        "content": token
                    }) + "\n"
                else:
                    wait_think = False
        history.append({"role": "bot", "text": "".join(chunks)})

    return StreamingResponse(
        stream_answer(),
        media_type="text/plain; charset=utf-8",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

STATIC_DIR = Path(__file__).parent
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
