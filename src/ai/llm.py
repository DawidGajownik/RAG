"""Language model backends and response generation."""

from pathlib import Path
from typing import Any, List, Iterator, Generator, Dict
from threading import Thread
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TextIteratorStreamer
)

from ..extras.vector import Vector
from ..tools import Retriever
from .prompt import PromptBuilder
from ..models import MinimalSource
from enum import Enum


class Backend(Enum):
    """Some enums to make it prettier :)"""
    TRANSFORMERS = "transformers"
    LLAMA_CPP = "llama.cpp"


class LLM:
    """LLM class"""
    MODEL_NAME = "Qwen/Qwen3-0.6B"
    GGUF_MODEL_REPO = "Qwen/Qwen3-0.6B-GGUF"
    GGUF_MODEL_FILE = "Qwen3-0.6B-Q8_0.gguf"

    def __init__(self) -> None:
        """Initialization"""
        self.tokenizer: Any = None
        self.model: Any = None
        self._backend: Backend | None = None

    @staticmethod
    def _has_amd_gpu() -> bool:
        """Checks if AMD GPU is installed in device"""
        for vendor_file in Path("/sys/class/drm").glob("card*/device/vendor"):
            try:
                if vendor_file.read_text(
                        encoding="ascii"
                ).strip().lower() == "0x1002":
                    return True
            except OSError:
                continue
        return False

    def _try_load_amd_vulkan(self) -> bool:
        """Tries load Vulkan."""
        try:
            from llama_cpp import Llama, llama_supports_gpu_offload
        except ImportError:
            return False

        if not llama_supports_gpu_offload():
            return False

        try:
            self.model = Llama.from_pretrained(
                repo_id=self.GGUF_MODEL_REPO,
                filename=self.GGUF_MODEL_FILE,
                n_gpu_layers=-1,
                n_ctx=8192,
                verbose=False,
            )
        except Exception as error:
            print(f"Loading Vulkan model failed: {error}")
            return False
        self._backend = Backend.LLAMA_CPP
        print(f"Using {self._backend} for model inference.")
        return True

    def get_generator(self) -> None:
        """Sets the best generator for device where it runs."""
        if self.model is not None:
            return

        amd_gpu = self._has_amd_gpu() or torch.version.hip is not None
        if amd_gpu and not torch.cuda.is_available():
            if self._try_load_amd_vulkan():
                return

        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)

        if torch.cuda.is_available():
            try:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.MODEL_NAME,
                    dtype="auto",
                    device_map="auto",
                )
                self._backend = Backend.TRANSFORMERS
            except Exception as error:
                print(
                    f"Loading the model failed ({error}); "
                    "trying another available backend."
                )

        if self.model is None and amd_gpu and torch.cuda.is_available():
            self._try_load_amd_vulkan()

        if self.model is None:
            print("No supported GPU backend detected; using CPU.")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.MODEL_NAME,
                dtype="auto",
                device_map={"": "cpu"},
            )
            self._backend = Backend.TRANSFORMERS

    def _answer_llama_cpp(
            self,
            messages: List[Dict]
    ) -> str:
        """Gives answer using llama"""
        messages[0]["content"] += " /no_think"
        result = self.model.create_chat_completion(
            messages=messages,
            max_tokens=256,
            temperature=0.0,
        )
        content = result["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise TypeError("The model returned an invalid chat response")
        return content.strip()

    def _answer_transformers(
            self,
            messages: List[Dict[str, str]]
    ) -> str:
        """Gives answer using transformers."""
        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            enable_thinking=False,
        ).to(self.model.device)

        prompt_length = inputs["input_ids"].shape[1]

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                temperature=1.0,
                top_p=1.0,
                top_k=50,
            )

        answer_ids = generated_ids[0][prompt_length:]
        return str(
            self.tokenizer.decode(
                answer_ids, skip_special_tokens=True
            ).strip())

    def answer(
            self,
            query: str,
            sources: List[MinimalSource],
            messages: List[Dict] | None = None) -> str:
        """Answers the query"""
        messages = PromptBuilder.regular(
            query, sources
        ) if messages is None else messages

        self.get_generator()
        if self._backend == Backend.LLAMA_CPP:
            return self._answer_llama_cpp(messages)
        return self._answer_transformers(messages)

    def _chat_answer_transformers(
            self,
            messages: List[Dict]
    ) -> Generator[str, None, None]:
        """
        Gives streamed answer using transformers. Needed for chat experience.
        """
        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            enable_thinking=True,
        ).to(self.model.device)

        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        generation_kwargs = {
            **inputs,
            "max_new_tokens": 2048,
            "do_sample": False,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 50,
            "streamer": streamer,
        }
        generation_thread = Thread(
            target=self.model.generate,
            kwargs=generation_kwargs,
        )
        generation_thread.start()
        for text in streamer:
            if text:
                yield text
        generation_thread.join()

    def _chat_answer_llama_cpp(
        self,
        messages: List[Dict[str, str]],
    ) -> Iterator[str]:
        """Gives streamed answer using llama. Needed for chat experience."""
        stream = self.model.create_chat_completion(
            messages=messages,
            max_tokens=2048,
            temperature=0.0,
            stream=True,
        )
        for chunk in stream:
            token = chunk["choices"][0]["delta"].get("content")
            if token:
                yield token

    def chat_answer(
            self,
            retriever: Retriever,
            prompt: str,
            history: List[Dict],
            vector: Vector
    ) -> Generator[str, None, None]:
        """Answers the query by streaming response. Needed for chat."""
        helping_prompt = PromptBuilder.help2(prompt, history)
        helping_answer = self.answer("", [], helping_prompt)
        sources = (retriever.get_retrieved_sources(helping_answer, 15, vector))
        messages = PromptBuilder.chat(prompt, history, sources)
        if self._backend == Backend.LLAMA_CPP:
            yield from self._chat_answer_llama_cpp(messages)
        else:
            yield from self._chat_answer_transformers(messages)
