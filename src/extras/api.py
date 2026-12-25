"""FastAPI application for chat and search."""

import json
from pathlib import Path
from typing import Generator, Dict
import asyncio

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from starlette.responses import (
    HTMLResponse,
    FileResponse,
    StreamingResponse,
)
from starlette.staticfiles import StaticFiles

from .vector import Vector
from .ssh_server import SSHChat
from ..ai import LLM
from ..tools import Retriever, Tokenizer


class Msg(BaseModel):
    """message class"""
    text: str


class API:
    """API class"""
    def __init__(self) -> None:
        """Set up API state and static file location."""
        self.vector: Vector
        self.host: str
        self.port: int
        self.reload: bool
        self.app: FastAPI
        self.history: list[dict[str, str]] = []
        self.model: LLM
        self.tokens: Dict
        self.retriever: Retriever
        self.static_dir = Path(__file__).parent

    def initialize(
        self,
        host: str = "0.0.0.0",
        port: int = 8088,
        reload: bool = False,
    ) -> None:
        """Initialization."""
        self.host = host
        self.port = port
        self.reload = reload
        self.model = LLM()
        self.tokens = Tokenizer.json_to_dict()
        self.model.get_generator()
        self.retriever = Retriever()
        self.app = FastAPI()
        self._register_routes()
        self._register_static()
        self.vector = Vector()

    def _register_routes(self) -> None:
        """Registering routes method."""

        @self.app.get("/messages")
        def get_messages() -> Dict:
            """Endpoint returning chat history"""
            return {"messages": self.history}

        @self.app.get("/", response_class=HTMLResponse)
        def get() -> FileResponse:
            """Endpoint returning main file"""
            return FileResponse(self.static_dir / "index.html")

        @self.app.post("/question")
        def question(msg: Msg) -> Dict:
            """Endpoint adding user message to history and returning it"""
            self.history.append({
                "role": "User",
                "text": msg.text
            })
            return {"messages": self.history}

        @self.app.post("/answer")
        def answer(msg: Msg) -> StreamingResponse:
            """Answering endpoint"""
            def stream_answer() -> Generator[str, None, None]:
                """
                Function yielding answer token by token,
                and at the end adding whole answer to history.
                It divides thinking from regular answer to make it more cool.
                """
                wait_think = True
                wait = True
                think = ""
                full_response = ""
                chunks = []

                for token in self.__answer_llm(msg.text):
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
                    "role": "Assistant",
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

    def _register_static(self) -> None:
        """Method registering directory with static files."""
        self.app.mount(
            "/",
            StaticFiles(directory=self.static_dir, html=True),
            name="static"
        )

    def __answer_llm(
        self,
        query: str | None = None,
    ) -> Generator[str, None, None]:
        """Method getting answer from LLM"""
        query = query or ""
        try:
            yield from self.model.chat_answer(
                self.retriever,
                query,
                self.history,
                self.vector
            )
        except RuntimeError:
            print("Something wrong")

    async def _run_servers(self) -> None:
        """Run both servers concurrently."""
        config = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
        )

        http_server = uvicorn.Server(config)

        ssh_server = SSHChat(
            self.model,
            self.retriever,
            self.vector
        )

        await asyncio.gather(
            http_server.serve(),
            ssh_server.run(),
        )

    def run(
        self,
        host: str = "0.0.0.0",
        port: int = 8080,
        reload: bool = False,
    ) -> None:
        """Inits and runs the server."""

        self.initialize(host, port, reload)
        # try:
        #     asyncio.run(self._run_servers())
        # except Exception:
        #     pass

        uvicorn.run(
            self.app,
            host=self.host,
            port=self.port,
            reload=False,
        )
