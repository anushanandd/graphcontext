from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from typing import Protocol

from .page import PromptMessage


@dataclass(frozen=True, slots=True)
class EngineResult:
    text: str
    input_tokens: int
    output_tokens: int
    prefill_tokens: int
    cache_hit_tokens: int
    latency_seconds: float
    time_to_first_token_seconds: float | None = None
    cache_fallback_reason: str | None = None


class InferenceEngine(Protocol):
    model_id: str

    def count_tokens(self, text: str) -> int: ...

    def count_prompt_tokens(self, messages: Sequence[PromptMessage]) -> int: ...

    def generate(
        self,
        messages: Sequence[PromptMessage],
        *,
        max_tokens: int,
    ) -> EngineResult: ...


class MockEngine:
    """Deterministic dependency-free engine for unit tests."""

    model_id = "graphcontext/mock"

    def benchmark_provenance(self) -> dict[str, object]:
        return {"model_id": self.model_id, "backend": "mock"}

    def count_tokens(self, text: str) -> int:
        return len(re.findall(r"\w+|[^\w\s]", text))

    def count_prompt_tokens(self, messages: Sequence[PromptMessage]) -> int:
        return sum(self.count_tokens(message.content) for message in messages)

    def generate(
        self,
        messages: Sequence[PromptMessage],
        *,
        max_tokens: int,
    ) -> EngineResult:
        started = time.perf_counter()
        query = next(
            (message.content for message in reversed(messages) if message.role == "user"),
            "",
        )
        words = re.findall(r"\w+|[^\w\s]", f"Mock response to: {query.strip()}")
        text = " ".join(words[:max_tokens])
        input_tokens = self.count_prompt_tokens(messages)
        elapsed = time.perf_counter() - started
        return EngineResult(
            text=text,
            input_tokens=input_tokens,
            output_tokens=self.count_tokens(text),
            prefill_tokens=input_tokens,
            cache_hit_tokens=0,
            latency_seconds=elapsed,
            time_to_first_token_seconds=elapsed,
        )


class MLXEngine:
    """Small MLX-LM adapter with process-local exact-prefix cache reuse."""

    def __init__(
        self,
        model_id: str,
        *,
        prompt_cache_entries: int = 8,
        prompt_cache_bytes: int = 4 * 1024**3,
        max_kv_size: int | None = None,
    ) -> None:
        if prompt_cache_entries <= 0 or prompt_cache_bytes <= 0:
            raise ValueError("prompt-cache limits must be positive")
        try:
            from huggingface_hub import scan_cache_dir
            from mlx_lm import load, stream_generate
            from mlx_lm.models.cache import (
                LRUPromptCache,
                can_trim_prompt_cache,
                make_prompt_cache,
                trim_prompt_cache,
            )
            from mlx_lm.sample_utils import make_sampler
        except ImportError as exc:
            raise RuntimeError(
                "MLX support is not installed; run `python -m pip install -e '.[mlx]'`"
            ) from exc

        self.model_id = model_id
        self.max_kv_size = max_kv_size
        self._stream_generate = stream_generate
        self._sampler = make_sampler(temp=0.0)
        self._make_prompt_cache = make_prompt_cache
        self._can_trim_prompt_cache = can_trim_prompt_cache
        self._trim_prompt_cache = trim_prompt_cache
        self._model, self._tokenizer, self._model_config = load(model_id, return_config=True)
        local_candidate = Path(model_id).expanduser()
        if local_candidate.exists():
            self._model_path = local_candidate.resolve()
        else:
            repository = next(
                (repo for repo in scan_cache_dir().repos if repo.repo_id == model_id),
                None,
            )
            if repository is None:
                raise FileNotFoundError(f"loaded model snapshot not found for {model_id}")
            revision = next(
                (item for item in repository.revisions if "main" in item.refs),
                max(repository.revisions, key=lambda item: item.last_modified),
            )
            self._model_path = Path(revision.snapshot_path).resolve()
        self._cache_model_key = (model_id,)
        self._prompt_cache_type = LRUPromptCache
        self._prompt_cache_entries_limit = prompt_cache_entries
        self._prompt_cache_bytes_limit = prompt_cache_bytes
        self._prompt_cache = self._new_prompt_cache()
        self._identity_digests: tuple[str, str] | None = None

    @property
    def prompt_cache_nbytes(self) -> int:
        return int(self._prompt_cache.nbytes)

    @property
    def prompt_cache_entries(self) -> int:
        return len(self._prompt_cache)

    def _new_prompt_cache(self) -> object:
        return self._prompt_cache_type(
            max_size=self._prompt_cache_entries_limit,
            max_bytes=self._prompt_cache_bytes_limit,
        )

    def reset_prompt_cache(self) -> None:
        self._prompt_cache = self._new_prompt_cache()
        try:
            import mlx.core as mx

            mx.clear_cache()
            mx.reset_peak_memory()
        except (ImportError, RuntimeError):
            pass

    @staticmethod
    def _files_digest(paths: Sequence[Path]) -> str:
        digest = sha256()
        for path in sorted(paths):
            digest.update(path.name.encode("utf-8"))
            with path.open("rb") as handle:
                while chunk := handle.read(1024 * 1024):
                    digest.update(chunk)
        return digest.hexdigest()

    def _model_identity_digests(self) -> tuple[str, str]:
        if self._identity_digests is None:
            weights = self._files_digest(list(self._model_path.glob("model*.safetensors")))
            tokenizer_names = {
                "tokenizer.json",
                "tokenizer.model",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "added_tokens.json",
                "vocab.json",
                "merges.txt",
            }
            tokenizer = self._files_digest(
                [path for path in self._model_path.iterdir() if path.name in tokenizer_names]
            )
            self._identity_digests = (weights, tokenizer)
        return self._identity_digests

    def benchmark_provenance(self) -> dict[str, object]:
        weights_digest, tokenizer_digest = self._model_identity_digests()
        revision = self._model_path.name if self._model_path.parent.name == "snapshots" else "local"
        return {
            "model_id": self.model_id,
            "model_revision": revision,
            "model_weights_digest": weights_digest,
            "model_config_digest": sha256(
                json.dumps(self._model_config, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest(),
            "tokenizer_digest": tokenizer_digest,
            "chat_template_digest": sha256(
                str(getattr(self._tokenizer, "chat_template", "")).encode("utf-8")
            ).hexdigest(),
            "quantization": self._model_config.get("quantization", "none"),
            "runtime_versions": {"mlx": version("mlx"), "mlx-lm": version("mlx-lm")},
            "sampler": {"type": "greedy-argmax", "temperature": 0.0},
        }

    def benchmark_warmup(self) -> float:
        started = time.perf_counter()
        self.generate(
            (
                PromptMessage("system", "Warm up local inference.", ()),
                PromptMessage("user", "Reply yes.", ()),
            ),
            max_tokens=1,
        )
        self.reset_prompt_cache()
        return time.perf_counter() - started

    def count_tokens(self, text: str) -> int:
        return len(self._tokenizer.encode(text))

    def _render(self, messages: Sequence[PromptMessage]) -> str:
        chat_messages: list[dict[str, str]] = []
        for message in messages:
            role = message.role
            content = message.content
            if role not in {"system", "user", "assistant"}:
                content = f"[{role}]\n{content}"
                role = "user"
            if chat_messages and chat_messages[-1]["role"] == role:
                chat_messages[-1]["content"] += f"\n\n{content}"
            else:
                chat_messages.append({"role": role, "content": content})
        if getattr(self._tokenizer, "chat_template", None):
            return self._tokenizer.apply_chat_template(
                chat_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return "\n\n".join(
            f"<{message['role']}>\n{message['content']}" for message in chat_messages
        )

    def count_prompt_tokens(self, messages: Sequence[PromptMessage]) -> int:
        return len(self._tokenizer.encode(self._render(messages)))

    def generate(
        self,
        messages: Sequence[PromptMessage],
        *,
        max_tokens: int,
    ) -> EngineResult:
        prompt_tokens = list(self._tokenizer.encode(self._render(messages)))
        input_tokens = len(prompt_tokens)
        fallback: str | None = None
        try:
            prompt_cache, uncached_tokens = self._prompt_cache.fetch_nearest_cache(
                self._cache_model_key,
                prompt_tokens,
            )
        except (RuntimeError, TypeError, ValueError) as exc:
            prompt_cache = None
            uncached_tokens = prompt_tokens
            fallback = f"cache-fetch:{type(exc).__name__}"
        if prompt_cache is None:
            prompt_cache = self._make_prompt_cache(self._model, max_kv_size=self.max_kv_size)
            uncached_tokens = prompt_tokens
        elif not uncached_tokens:
            if prompt_tokens and self._can_trim_prompt_cache(prompt_cache):
                self._trim_prompt_cache(prompt_cache, 1)
                uncached_tokens = prompt_tokens[-1:]
            else:
                prompt_cache = self._make_prompt_cache(self._model, max_kv_size=self.max_kv_size)
                uncached_tokens = prompt_tokens
                fallback = "exact-cache-not-replayable"

        started = time.perf_counter()
        first_token_seconds: float | None = None
        segments: list[str] = []
        generated_tokens: list[int] = []
        for response in self._stream_generate(
            self._model,
            self._tokenizer,
            prompt=uncached_tokens,
            max_tokens=max_tokens,
            prompt_cache=prompt_cache,
            sampler=self._sampler,
        ):
            if first_token_seconds is None:
                first_token_seconds = time.perf_counter() - started
            segments.append(response.text)
            generated_tokens.append(int(response.token))
        elapsed = time.perf_counter() - started
        try:
            self._prompt_cache.insert_cache(
                self._cache_model_key,
                prompt_tokens + generated_tokens,
                prompt_cache,
            )
        except (RuntimeError, TypeError, ValueError) as exc:
            fallback = fallback or f"cache-insert:{type(exc).__name__}"
        text = "".join(segments)
        return EngineResult(
            text=text,
            input_tokens=input_tokens,
            output_tokens=self.count_tokens(text),
            prefill_tokens=len(uncached_tokens),
            cache_hit_tokens=input_tokens - len(uncached_tokens),
            latency_seconds=elapsed,
            time_to_first_token_seconds=first_token_seconds,
            cache_fallback_reason=fallback,
        )
