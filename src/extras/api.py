from pathlib import Path
from typing import List
from fastapi import FastAPI
import uvicorn
from pydantic import BaseModel
from starlette.responses import HTMLResponse, FileResponse
from starlette.staticfiles import StaticFiles
from ..pipeline import load_model

app = FastAPI()
history: list[dict] = []

class Msg(BaseModel):
    text: str

def run():
    uvicorn.run("src.extras.api:app", host="127.0.0.5", port=8080, reload=True)

@app.get("/messages")
def get_messages():
    # Zwraca aktualną listę
    return {"messages": history}
@app.get("/", response_class=HTMLResponse)
def get():
    return FileResponse(Path(__file__).parent / "index.html")

def answer_llm(
    query: str | None = None,
) -> str:
    query = query or ""
    model, tokens = load_model()
    model.set_prompt(query)
    matched_chunks = model.find_matches(tokens, k=5)
    retrieved_sources = [
        chunk.to_minimal_source() for chunk in matched_chunks
    ]
    return model.answer(model.build_prompt(retrieved_sources))

@app.post("/question")
def question(msg: Msg):
    history.append({"role": "user", "text": msg.text})
    return {"messages": history}

@app.post("/answer")
def answer(msg: Msg):
    history.append({"role": "bot", "text": answer_llm(msg.text)})
    return {"messages": history}

STATIC_DIR = Path(__file__).parent
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
