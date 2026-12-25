"""Interactive SSH chat server."""

import asyncio
from typing import Generator

import asyncssh
from wcwidth import wcwidth

from .vector import Vector
from ..ai import LLM
from ..tools import Retriever


class SSHServer(asyncssh.SSHServer):
    """Handle SSH connections."""

    def begin_auth(self, username: str) -> bool:
        """Allow connections without authentication."""
        return False


class ThinkingDisplay:
    """Manage a temporary multiline terminal display."""

    def __init__(
        self,
        process: asyncssh.SSHServerProcess,
    ) -> None:
        """Initialize the terminal display state."""
        self.process = process
        self.content = ""
        self.rendered_lines = 0

    @staticmethod
    def _wrap(text: str, width: int) -> list[str]:
        """Wrap text according to terminal width."""
        lines: list[str] = []
        line = ""
        columns = 0

        for char in text:
            if char == "\n":
                lines.append(line)
                line = ""
                columns = 0
                continue

            if char == "\t":
                char = " "

            size = wcwidth(char)

            if size < 0:
                continue

            if columns + size > width:
                lines.append(line)
                line = ""
                columns = 0

            line += char
            columns += size

        lines.append(line)
        return lines

    def clear(self) -> None:
        """Erase the previously rendered thinking area."""
        self.process.stdout.write("\r")

        if self.rendered_lines:
            self.process.stdout.write(
                f"\033[{self.rendered_lines}A"
            )

        self.process.stdout.write("\033[J")
        self.rendered_lines = 0

    def append(self, text: str) -> None:
        """Append and redraw thinking content."""
        self.content += text
        self.render()

    def render(self) -> None:
        """Render thinking within the terminal dimensions."""
        width, height, _, _ = self.process.term_size

        width = max(1, (width or 80) - 1)
        height = max(3, height or 24)

        lines = self._wrap(self.content, width)

        # Leave space for the heading and cursor.
        visible_lines = lines[-(height - 3):] if height > 3 else []

        self.clear()

        self.process.stdout.write(
            "\033[90mThinking...\033[0m\r\n"
        )

        for line in visible_lines:
            self.process.stdout.write(
                f"\033[90m{line}\033[0m\r\n"
            )

        self.rendered_lines = len(visible_lines) + 1

    def reset(self) -> None:
        """Remove thinking and reset the display."""
        self.clear()
        self.content = ""


class SSHChat:
    """Provide an interactive SSH chat."""

    def __init__(
        self,
        model: LLM,
        retriever: Retriever,
        vector: Vector
    ) -> None:
        """Initialize the chat model, retriever, and request lock."""
        self.model = model
        self.retriever = retriever
        self.lock = asyncio.Lock()
        self.vector = vector

    async def _stream_answer(
        self,
        process: asyncssh.SSHServerProcess,
        generator: Generator[str, None, None],
    ) -> str:
        """Stream thinking and the final answer."""
        display = ThinkingDisplay(process)

        thinking = False
        answer_started = False
        buffer = ""
        response = ""

        def write_text(text: str) -> None:
            """Route streamed text to the thinking display or answer output."""
            nonlocal response, answer_started

            if not text:
                return

            if thinking:
                display.append(text)
                return

            if not answer_started:
                text = text.lstrip()

                if not text:
                    return

                process.stdout.write(
                    "\033[92mAssistant: \033[0m"
                )
                answer_started = True

            response += text
            process.stdout.write(text)

        try:
            while True:
                token = await asyncio.to_thread(
                    next, generator, None
                )

                if token is None:
                    break

                buffer += token

                while buffer:
                    tag = "</think>" if thinking else "<think>"
                    index = buffer.find(tag)

                    if index != -1:
                        write_text(buffer[:index])
                        buffer = buffer[index + len(tag):]

                        if thinking:
                            display.reset()
                            process.stdout.write("\033[?25h")
                            thinking = False
                        else:
                            process.stdout.write("\033[?25l")
                            thinking = True
                            display.render()

                        continue

                    # Preserve incomplete tags between tokens.
                    keep = 0

                    for size in range(
                        1,
                        min(len(buffer), len(tag) - 1) + 1,
                    ):
                        if buffer.endswith(tag[:size]):
                            keep = size

                    text = buffer[:-keep] if keep else buffer
                    buffer = buffer[-keep:] if keep else ""

                    write_text(text)
                    break

                await process.stdout.drain()

            if buffer and not thinking:
                write_text(buffer)

        finally:
            if thinking:
                display.reset()

            process.stdout.write("\033[0m")
            await process.stdout.drain()

        return response

    async def _chat(
        self,
        process: asyncssh.SSHServerProcess,
    ) -> None:
        """Handle an interactive chat session."""
        history: list[dict[str, str]] = []

        process.stdout.write(
            "Welcome to RAG Assistant!\r\n"
            "Type 'quit' to disconnect.\r\n\r\n"
        )

        try:
            while True:
                process.stdout.write(
                    "\033[96mYou: \033[0m"
                )

                message = await process.stdin.readline()

                if not message or message.strip().lower() == "quit":
                    break

                message = message.strip()

                if not message:
                    continue

                process.stdout.write("\r\n")

                async with self.lock:
                    generator = self.model.chat_answer(
                        self.retriever,
                        message,
                        history,
                        self.vector
                    )

                    response = await self._stream_answer(
                        process,
                        generator,
                    )

                history.append({
                    "role": "User",
                    "text": message,
                })

                history.append({
                    "role": "Assistant",
                    "text": response,
                })

                process.stdout.write("\r\n\r\n")

        except (asyncssh.Error, ConnectionError):
            return

        process.stdout.write("Goodbye!\r\n")
        process.exit(0)

    async def run(
        self,
        host: str = "0.0.0.0",
        port: int = 2222,
    ) -> None:
        """Start the SSH chat server."""
        server = await asyncssh.create_server(
            SSHServer,
            host,
            port,
            server_host_keys=["ssh_host_key"],
            process_factory=self._chat,
        )

        try:
            await server.wait_closed()
        finally:
            server.close()
            await server.wait_closed()
