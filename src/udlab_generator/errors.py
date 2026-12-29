"""Structured exception hierarchy for `udlab_generator` refusals and errors."""

from __future__ import annotations

from typing import Any


class UdlabError(Exception):
    """Base error carrying a structured `(code, message, hint, exit_code)` contract.

    Subclasses may also inherit from standard Python exception types (`ValueError`,
    `PermissionError`, `RuntimeError`) via multiple inheritance so existing callers
    and tests catching those stdlib types keep working while CLI and library
    callers receive structured error metadata.
    """

    default_code: str = "UDLAB_ERROR"
    default_hint: str = "Check the command options (`udlab-gen --help`) and inputs."
    default_exit_code: int = 1

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        hint: str | None = None,
        exit_code: int | None = None,
    ) -> None:
        self.code: str = (code or self.default_code).strip() or "UDLAB_ERROR"
        self.message: str = str(message)
        self.hint: str = (self.default_hint if hint is None else str(hint)).strip()
        self.exit_code: int = int(self.default_exit_code if exit_code is None else exit_code)
        super().__init__(self.message)

    def __str__(self) -> str:
        return self.message

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable structured error payload."""
        return {
            "code": self.code,
            "message": self.message,
            "hint": self.hint,
            "exit_code": self.exit_code,
        }

    def format_cli(self) -> str:
        """Format the error for CLI stderr output without exposing tracebacks."""
        rendered_message = str(self)
        if self.hint:
            return f"{rendered_message}\n  hint: {self.hint}"
        return rendered_message


class UdlabValueRefusalError(UdlabError, ValueError):
    """Safety or validation refusal that preserves `ValueError` compatibility."""

    default_code = "REFUSED"
    default_hint = "Check the rejected argument or local Ollama configuration and retry."
    default_exit_code = 1


class UdlabPermissionRefusalError(UdlabError, PermissionError):
    """Safety refusal that preserves `PermissionError` compatibility."""

    default_code = "PERMISSION_REFUSED"
    default_hint = "Supply the required authorization or runtime prerequisite and retry."
    default_exit_code = 1


class LoopbackUrlRefusalError(UdlabValueRefusalError):
    """Raised when an Ollama URL violates loopback-only transport rules (`NON_LOOPBACK_URL`)."""

    default_code = "NON_LOOPBACK_URL"
    default_hint = (
        "Use a plain loopback HTTP URL (`http://127.0.0.1:<port>`) with no userinfo, "
        "query string, fragment, control characters, or path traversal."
    )


class LoopbackRedirectRefusalError(UdlabValueRefusalError):
    """Raised when a loopback HTTP endpoint responds with a 3xx redirect (`REDIRECT_FORBIDDEN`)."""

    default_code = "REDIRECT_FORBIDDEN"
    default_hint = (
        "Point udlab-gen directly at the local loopback Ollama server; HTTP redirects are "
        "refused to prevent prompts or sealed data from leaving loopback."
    )


class PullForbiddenRefusalError(UdlabValueRefusalError):
    """Raised when code attempts to call Ollama `/api/pull` (`PULL_FORBIDDEN`)."""

    default_code = "PULL_FORBIDDEN"
    default_hint = "Auto-pull is forbidden; pull and verify the pinned model locally before running."


class ModelMissingRefusalError(UdlabValueRefusalError):
    """Raised when the pinned local Ollama model is absent from `/api/tags` (`MODEL_MISSING`)."""

    default_code = "MODEL_MISSING"
    default_hint = (
        "Ensure the pinned writer model is present in the local Ollama store (`OLLAMA_MODELS`) "
        "before running `--writer ollama`."
    )


class DigestMismatchRefusalError(UdlabValueRefusalError):
    """Raised when the local Ollama model digest differs from the pinned digest (`DIGEST_MISMATCH`)."""

    default_code = "DIGEST_MISMATCH"
    default_hint = "Verify the local Ollama model digest matches the pinned manifest digest."


class TokenizerBlobPinRefusalError(UdlabValueRefusalError):
    """Raised when `--writer-gguf` does not match the pinned model layer digest (`TOKENIZER_BLOB_PIN`)."""

    default_code = "TOKENIZER_BLOB_PIN"
    default_hint = (
        "Pass the pinned GGUF blob named `sha256-<model_layer_digest>` from Ollama's blobs directory "
        "via `--writer-gguf` or `UDLAB_WRITER_GGUF`."
    )


class GpuGrantRequiredError(UdlabPermissionRefusalError):
    """Raised when live Ollama transport is requested without a GPU grant ID (`GPU_GRANT_REQUIRED`)."""

    default_code = "GPU_GRANT_REQUIRED"
    default_hint = (
        "Pass `--grant-id <id>` or set `UDLAB_GPU_GRANT_ID` for live `--writer ollama` runs, "
        "or use `--writer mock` / `--dry` for CPU execution."
    )


class ExactCountRequiredError(UdlabPermissionRefusalError):
    """Raised when live Ollama transport is requested without an exact token counter (`EXACT_COUNT_REQUIRED`)."""

    default_code = "EXACT_COUNT_REQUIRED"
    default_hint = (
        "Provide both `--llama-tokenize` and `--writer-gguf` (or set `UDLAB_LLAMA_TOKENIZE` "
        "and `UDLAB_WRITER_GGUF`) for live `--writer ollama` runs."
    )
