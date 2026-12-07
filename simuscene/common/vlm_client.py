"""
Unified VLM client — one call signature for several backends.

    from simuscene.common.vlm_client import vlm_query

    text = vlm_query(
        prompt="Describe this image.",
        images=[bgr_np_array],          # optional, list of BGR numpy arrays
        system_prompt="You are ...",    # optional
        backend="auto",                 # "claude" | "codex" | "qwen" | "openai" | "auto"
    )

Backends
  claude  Claude Code CLI (`claude -p`), images written to per-call temp PNGs and read with the
          Read tool only. Model: `model` arg or env VLM_CLAUDE_MODEL (CLI default otherwise).
  codex   Codex CLI (`codex exec`), images attached with `-i`, read-only sandbox, last message
          captured with `--output-last-message`. Model: `model` arg or env VLM_CODEX_MODEL.
  qwen    Local vLLM OpenAI-compatible server (see scripts/launch_qwen_vllm.sh); served model id
          "./Qwen3.6-35B-A3B-FP8"; base_url arg or env VLM_QWEN_BASE_URL.
  openai  OpenAI API; key from env OPENAI_API_KEY only.
  auto    Uses env VLM_BACKEND if set (any of the above). Otherwise probes qwen with a short
          timeout and falls back to openai on connection/timeout errors only.

Every call prints a `[vlm_client] backend=...` line so logs show which backend answered.
Unknown backend names raise ValueError.
"""

import base64
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import cv2
import numpy as np

# ── defaults ──────────────────────────────────────────────────────────────────
_OPENAI_DEFAULT_MODEL = "gpt-5.4"
_QWEN_DEFAULT_MODEL = "./Qwen3.6-35B-A3B-FP8"
_QWEN_DEFAULT_BASE_URL = os.environ.get("VLM_QWEN_BASE_URL", "http://localhost:8000/v1")

BACKENDS = ("claude", "codex", "qwen", "openai", "auto")

# In "auto" mode, probe Qwen with a short timeout so a hung server fails fast.
_QWEN_AUTO_PROBE_TIMEOUT_S = float(os.environ.get("VLM_QWEN_AUTO_TIMEOUT", "60"))
# Consecutive qwen connection/timeout failures allowed in auto mode before fallback.
_QWEN_MAX_ATTEMPTS = max(1, int(os.environ.get("VLM_QWEN_RETRIES", "1")))
# VLM_NO_FALLBACK=1: auto mode never falls back to OpenAI.
_QWEN_NO_FALLBACK = os.environ.get("VLM_NO_FALLBACK", "0") == "1"

# CLI backends (claude / codex)
_CLI_TIMEOUT_S = float(os.environ.get("VLM_CLI_TIMEOUT", "900"))
_CLI_RETRIES = max(1, int(os.environ.get("VLM_CLI_RETRIES", "3")))

# Metadata about the most recent successful vlm_query() call. Not thread-safe; use
# return_call_info=True for per-request info from concurrent callers.
_LAST_CALL_INFO: dict = {"backend": None, "model": None, "fallback_from": None}


def get_last_call_info() -> dict:
    """Metadata of the most recent successful call: backend, model, fallback_from."""
    return dict(_LAST_CALL_INFO)


# ── OpenAI-compatible backends (openai / qwen) ───────────────────────────────

def _get_openai_key() -> str:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set (required for backend='openai').")
    return key


def _encode_image(img: np.ndarray) -> str:
    _, buf = cv2.imencode(".png", img)
    return base64.b64encode(buf).decode("utf-8")


def _build_messages(prompt: str, images: Optional[list], system_prompt: Optional[str]) -> list:
    content = [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_encode_image(img)}"}}
               for img in (images or [])]
    content.append({"type": "text", "text": prompt})
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": content})
    return messages


def _call_openai_compat(client, resolved_model: str, messages: list, backend: str, enable_thinking: bool,
                        max_tokens: int, temperature: Optional[float] = None, max_retries: int = 10,
                        reasoning_effort: Optional[str] = None) -> str:
    kwargs = dict(model=resolved_model, messages=messages)
    is_gpt5 = backend == "openai" and resolved_model.startswith("gpt-5")
    kwargs["max_completion_tokens" if is_gpt5 else "max_tokens"] = max_tokens
    # GPT-5 chat completions reject non-default temperature values.
    if temperature is not None and not is_gpt5:
        kwargs["temperature"] = temperature
    if backend == "qwen":
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": enable_thinking}}
    else:
        kwargs["reasoning_effort"] = reasoning_effort or "high"

    for attempt in range(1, max_retries + 1):
        response = client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content
        if content is None:
            content = getattr(response.choices[0].message, "reasoning_content", None)
        if content is not None:
            return content.strip()
        if attempt < max_retries:
            wait = min(attempt * 5, 30)
            print(f"[vlm_client] Empty content (attempt {attempt}/{max_retries}), retrying in {wait}s...")
            time.sleep(wait)
    raise ValueError(f"Model returned empty content after {max_retries} attempts")


# ── CLI backends (claude / codex) ─────────────────────────────────────────────

def _write_images(images: Optional[list], tmpdir: Path) -> list:
    paths = []
    for k, img in enumerate(images or []):
        p = tmpdir / f"image_{k:02d}.png"
        if not cv2.imwrite(str(p), img):  # images are BGR
            raise RuntimeError(f"Failed to write temp image {p}")
        paths.append(p)
    return paths


def _run_cli(cmd: list, stdin_text: str, cwd: Path, timeout: float, label: str) -> subprocess.CompletedProcess:
    last_err = None
    for attempt in range(1, _CLI_RETRIES + 1):
        try:
            proc = subprocess.run(cmd, input=stdin_text, capture_output=True, text=True, cwd=str(cwd),
                                  timeout=timeout)
            if proc.returncode == 0:
                return proc
            last_err = RuntimeError(f"{label} exited {proc.returncode}: {proc.stderr[-2000:] or proc.stdout[-2000:]}")
        except subprocess.TimeoutExpired as e:
            last_err = RuntimeError(f"{label} timed out after {timeout:.0f}s: {e}")
        print(f"[vlm_client] {label} attempt {attempt}/{_CLI_RETRIES} failed: {last_err}")
        if attempt < _CLI_RETRIES:
            time.sleep(min(5 * attempt, 30))
    raise last_err


def _image_preamble(paths: list) -> str:
    if not paths:
        return ""
    lines = "\n".join(f"  Image {k + 1}: {p}" for k, p in enumerate(paths))
    return ("The following image files are part of this request, in this order. Open every one of them "
            "with the Read tool before answering:\n" + lines + "\n\n")


def _query_claude(prompt: str, images: Optional[list], system_prompt: Optional[str], model: Optional[str],
                  timeout: float) -> tuple:
    exe = shutil.which(os.environ.get("VLM_CLAUDE_BIN", "claude"))
    if exe is None:
        raise RuntimeError("`claude` CLI not found on PATH (backend='claude').")
    resolved_model = model or os.environ.get("VLM_CLAUDE_MODEL") or None
    with tempfile.TemporaryDirectory(prefix="vlm_claude_") as td:
        tmpdir = Path(td)
        paths = _image_preamble(_write_images(images, tmpdir))
        full_prompt = paths + prompt
        cmd = [exe, "-p", "--output-format", "json", "--tools", "Read", "--allowedTools", "Read",
               "--add-dir", str(tmpdir), "--no-session-persistence", "--strict-mcp-config",
               "--setting-sources", "", "--permission-mode", "default"]
        if resolved_model:
            cmd += ["--model", resolved_model]
        if system_prompt:
            cmd += ["--append-system-prompt", system_prompt]
        proc = _run_cli(cmd, full_prompt, tmpdir, timeout, "claude")
    out = proc.stdout.strip()
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return out, resolved_model or "claude-default"
    if data.get("is_error"):
        raise RuntimeError(f"claude returned an error: {str(data.get('result'))[:2000]}")
    used_model = resolved_model
    if not used_model and isinstance(data.get("modelUsage"), dict) and data["modelUsage"]:
        used_model = next(iter(data["modelUsage"]))
    return str(data.get("result", "")).strip(), used_model or "claude-default"


def _query_codex(prompt: str, images: Optional[list], system_prompt: Optional[str], model: Optional[str],
                 timeout: float) -> tuple:
    exe = shutil.which(os.environ.get("VLM_CODEX_BIN", "codex"))
    if exe is None:
        raise RuntimeError("`codex` CLI not found on PATH (backend='codex').")
    resolved_model = model or os.environ.get("VLM_CODEX_MODEL") or None
    with tempfile.TemporaryDirectory(prefix="vlm_codex_") as td:
        tmpdir = Path(td)
        img_paths = _write_images(images, tmpdir)
        out_file = tmpdir / "last_message.txt"
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"<system_instructions>\n{system_prompt}\n</system_instructions>\n\n{prompt}"
        if img_paths:
            full_prompt = (f"{len(img_paths)} image(s) are attached to this message, in order "
                           f"(Image 1..{len(img_paths)}). Answer from the images directly; do not run "
                           f"commands.\n\n" + full_prompt)
        cmd = [exe, "exec", "--skip-git-repo-check", "--sandbox", "read-only", "--ephemeral",
               "--cd", str(tmpdir), "--output-last-message", str(out_file), "--color", "never"]
        if resolved_model:
            cmd += ["--model", resolved_model]
        for p in img_paths:
            cmd += [f"--image={p}"]
        cmd += ["--", "-"]  # prompt from stdin
        proc = _run_cli(cmd, full_prompt, tmpdir, timeout, "codex")
        text = out_file.read_text().strip() if out_file.exists() else ""
    if not text:
        raise RuntimeError(f"codex produced no final message. stderr tail: {proc.stderr[-2000:]}")
    return text, resolved_model or "codex-default"


# ── public API ────────────────────────────────────────────────────────────────

def vlm_query(
    prompt: str,
    images: Optional[list] = None,
    system_prompt: Optional[str] = None,
    backend: str = "auto",
    model: Optional[str] = None,
    enable_thinking: bool = True,
    base_url: str = _QWEN_DEFAULT_BASE_URL,
    max_tokens: int = 32768,
    temperature: Optional[float] = None,
    qwen_auto_timeout: float = _QWEN_AUTO_PROBE_TIMEOUT_S,
    return_call_info: bool = False,
    reasoning_effort: Optional[str] = None,
):
    """Query a VLM and return the text response.

    Args:
        prompt:            User text prompt.
        images:            List of BGR numpy arrays (optional).
        system_prompt:     System message (optional).
        backend:           "claude" | "codex" | "qwen" | "openai" | "auto".
        model:             Model override (backend-specific default otherwise).
        enable_thinking:   Enable chain-of-thought (qwen only).
        base_url:          vLLM server URL (qwen).
        max_tokens:        Max output tokens (openai / qwen).
        temperature:       Optional sampling temperature (openai / qwen).
        qwen_auto_timeout: Request timeout (s) of the auto-mode qwen probe.
        return_call_info:  If True, return ``(text, call_info)`` (safe for concurrent callers).
        reasoning_effort:  OpenAI reasoning effort (default "high"); ignored by other backends.
    Returns:
        Response text, or ``(text, call_info)``. Raises on failure.
    """
    def finish(result: str, info: dict):
        _LAST_CALL_INFO.update(info)
        return (result, dict(info)) if return_call_info else result

    if backend not in BACKENDS:
        raise ValueError(f"Unknown VLM backend {backend!r}; expected one of {BACKENDS}")
    resolved_backend = backend
    if resolved_backend == "auto":
        resolved_backend = os.environ.get("VLM_BACKEND", "").strip().lower() or "auto"
        if resolved_backend not in BACKENDS:
            raise ValueError(f"Unknown VLM_BACKEND env value {resolved_backend!r}; expected one of {BACKENDS}")

    if resolved_backend == "claude":
        result, used = _query_claude(prompt, images, system_prompt, model, _CLI_TIMEOUT_S)
        print(f"[vlm_client] backend=claude (model={used}, n_images={len(images or [])})")
        return finish(result, {"backend": "claude", "model": used, "fallback_from": None})

    if resolved_backend == "codex":
        result, used = _query_codex(prompt, images, system_prompt, model, _CLI_TIMEOUT_S)
        print(f"[vlm_client] backend=codex (model={used}, n_images={len(images or [])})")
        return finish(result, {"backend": "codex", "model": used, "fallback_from": None})

    from openai import APIConnectionError, APITimeoutError, OpenAI
    messages = _build_messages(prompt, images, system_prompt)

    if resolved_backend == "openai":
        resolved_model = model or _OPENAI_DEFAULT_MODEL
        print(f"[vlm_client] backend=openai (explicit, model={resolved_model})")
        client = OpenAI(api_key=_get_openai_key())
        result = _call_openai_compat(client, resolved_model, messages, "openai", enable_thinking, max_tokens,
                                     temperature, reasoning_effort=reasoning_effort)
        return finish(result, {"backend": "openai", "model": resolved_model, "fallback_from": None})

    if resolved_backend == "qwen":
        resolved_model = model or _QWEN_DEFAULT_MODEL
        print(f"[vlm_client] backend=qwen (explicit, model={resolved_model}, base_url={base_url}, timeout=3600s)")
        client = OpenAI(api_key="EMPTY", base_url=base_url, timeout=3600)
        result = _call_openai_compat(client, resolved_model, messages, "qwen", enable_thinking, max_tokens,
                                     temperature)
        return finish(result, {"backend": "qwen", "model": resolved_model, "fallback_from": None})

    # auto (no VLM_BACKEND): probe qwen, then fall back to openai on connection/timeout errors only.
    assert resolved_backend == "auto"
    qwen_model = model or _QWEN_DEFAULT_MODEL
    print(f"[vlm_client] backend=auto -> probing qwen (model={qwen_model}, base_url={base_url}, "
          f"timeout={qwen_auto_timeout:.0f}s, max_attempts={_QWEN_MAX_ATTEMPTS}, no_fallback={_QWEN_NO_FALLBACK})")
    last_err = None
    for attempt in range(1, _QWEN_MAX_ATTEMPTS + 1):
        try:
            client = OpenAI(api_key="EMPTY", base_url=base_url, timeout=qwen_auto_timeout)
            result = _call_openai_compat(client, qwen_model, messages, "qwen", enable_thinking, max_tokens,
                                         temperature)
            print(f"[vlm_client] backend=auto -> qwen OK on attempt {attempt}/{_QWEN_MAX_ATTEMPTS}")
            return finish(result, {"backend": "qwen", "model": qwen_model, "fallback_from": None})
        except (APIConnectionError, APITimeoutError) as e:
            last_err = e
            print(f"[vlm_client] qwen attempt {attempt}/{_QWEN_MAX_ATTEMPTS} failed: {type(e).__name__}: {e}")
            if attempt < _QWEN_MAX_ATTEMPTS:
                time.sleep(min(attempt * 2, 30))

    if _QWEN_NO_FALLBACK:
        print("[vlm_client] backend=auto -> qwen exhausted, VLM_NO_FALLBACK=1 -> re-raising")
        raise last_err if last_err is not None else RuntimeError("qwen exhausted retries")

    openai_model = model or _OPENAI_DEFAULT_MODEL
    print(f"[vlm_client] backend=auto -> qwen unavailable, falling back to openai (model={openai_model})")
    client = OpenAI(api_key=_get_openai_key())
    result = _call_openai_compat(client, openai_model, messages, "openai", enable_thinking, max_tokens, temperature,
                                 reasoning_effort=reasoning_effort)
    return finish(result, {"backend": "openai", "model": openai_model, "fallback_from": "qwen"})


def parse_json_response(text: str):
    """Strip ```json fences (if any) and parse JSON; falls back to the outermost {...} span."""
    s = text.strip()
    if "```json" in s:
        s = s.split("```json", 1)[1].split("```", 1)[0]
    elif "```" in s:
        s = s.split("```", 1)[1].split("```", 1)[0]
    try:
        return json.loads(s.strip())
    except json.JSONDecodeError:
        i, j = text.find("{"), text.rfind("}")
        if i >= 0 and j > i:
            return json.loads(text[i:j + 1])
        raise


class OpenAIChatCompat:
    """Drop-in for `openai.OpenAI()` chat completions that routes every request through vlm_query.

    Lets vendored prompt code written against `client.chat.completions.create(model=..., messages=...)`
    run on any backend. Message parts supported: system/user text and base64 `image_url` data URLs.
    The per-call `model` kwarg is honored only for backend "openai" (it names an OpenAI model);
    other backends use `model` given here or their env/default model.
    """

    def __init__(self, backend: str = "auto", model: Optional[str] = None):
        if backend not in BACKENDS:
            raise ValueError(f"Unknown VLM backend {backend!r}; expected one of {BACKENDS}")
        self.backend = backend
        self.model = model
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    @staticmethod
    def _decode_data_url(url: str) -> np.ndarray:
        b64 = url.split(",", 1)[1] if url.startswith("data:") else url
        img = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode image_url payload")
        return img

    def _create(self, model: Optional[str] = None, messages: Optional[list] = None,
                reasoning_effort: Optional[str] = None, **_unused):
        system_parts, texts, images = [], [], []
        for msg in messages or []:
            content = msg.get("content")
            parts = [{"type": "text", "text": content}] if isinstance(content, str) else (content or [])
            for part in parts:
                if part.get("type") == "text":
                    (system_parts if msg.get("role") == "system" else texts).append(part["text"])
                elif part.get("type") == "image_url":
                    images.append(self._decode_data_url(part["image_url"]["url"]))
        resolved_backend = self.backend
        if resolved_backend == "auto":
            resolved_backend = os.environ.get("VLM_BACKEND", "").strip().lower() or "auto"
        use_model = self.model or (model if resolved_backend == "openai" else None)
        text = vlm_query("\n\n".join(texts), images=images or None,
                         system_prompt="\n\n".join(system_parts) or None, backend=self.backend,
                         model=use_model, reasoning_effort=reasoning_effort)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Quick VLM smoke test")
    ap.add_argument("--backend", default="auto", choices=BACKENDS)
    ap.add_argument("--model", default=None)
    ap.add_argument("--image", default=None, help="optional image path")
    ap.add_argument("prompt")
    a = ap.parse_args()
    imgs = [cv2.imread(a.image)] if a.image else None
    print(vlm_query(a.prompt, images=imgs, backend=a.backend, model=a.model))
