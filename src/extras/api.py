import json
from pathlib import Path
from typing import Generator

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from starlette.responses import HTMLResponse, FileResponse, StreamingResponse
from starlette.staticfiles import StaticFiles

from ..pipeline import load_model


class Msg(BaseModel):
    text: str


class API:

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8088,
        reload: bool = False,
    ):
        self.host = host
        self.port = port
        self.reload = reload

        self.app: FastAPI | None = None
        self.history: list[dict] = []

        self.model = None
        self.tokens = None
        self.tokenizer = None
        self.mod = None

        self.static_dir = Path(__file__).parent

    def initialize(self):
        """Inicjalizacja wszystkich komponentów aplikacji."""

        self.model, self.tokens = load_model()
        self.tokenizer, self.mod = self.model._get_generator()

        self.app = FastAPI()

        self._register_routes()
        self._register_static()

    def _register_routes(self):

        @self.app.get("/messages")
        def get_messages():
            return {"messages": self.history}

        @self.app.get("/", response_class=HTMLResponse)
        def get():
            return FileResponse(self.static_dir / "index.html")

        @self.app.post("/question")
        def question(msg: Msg):
            self.history.append({
                "role": "user",
                "text": msg.text
            })
            return {"messages": self.history}

        @self.app.post("/answer")
        def answer(msg: Msg):

            def stream_answer():
                wait_think = True
                wait = True
                think = ""
                full_response = ""
                chunks = []

                for token in self.answer_llm(msg.text):
                    full_response += token

                    if (
                        not token.isspace()
                        and "<think>" in full_response
                        and "</think>" in full_response
                    ):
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

                self.history.append({
                    "role": "bot",
                    "text": "".join(chunks)
                })

            return StreamingResponse(
                stream_answer(),
                media_type="text/plain; charset=utf-8",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

    def _register_static(self):
        self.app.mount(
            "/",
            StaticFiles(directory=self.static_dir, html=True),
            name="static"
        )

    def answer_llm(
        self,
        query: str | None = None,
    ) -> Generator[str, None, None]:

        query = query or ""

        self.model.set_prompt(query)

        matched_chunks = self.model.find_matches(
            self.tokens,
            k=5
        )

        retrieved_sources = [
            chunk.to_minimal_source()
            for chunk in matched_chunks
        ]

        yield from self.model.chat_answer(
            query,
            retrieved_sources,
            self.tokenizer,
            self.mod,
            self.history
        )

    def run(self):
        """Inicjalizuje i uruchamia serwer."""

        self.initialize()

        uvicorn.run(
            self.app,
            host=self.host,
            port=self.port,
            reload=False,
        )