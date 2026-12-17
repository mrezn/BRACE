"""LLM backends for the LLM-MTD controller.

Adapted from ``LLM_MTD_AUG_IP_HOP/defender/decision/llm_client.py`` (same Claude
OAuth mechanism), made standalone.

Providers
  claude_cli  Claude Code CLI in headless mode (``claude -p``), authenticated with
              the subscription OAuth token in CLAUDE_CODE_OAUTH_TOKEN (create it
              once with ``claude setup-token``). ANTHROPIC_API_KEY is removed from
              the subprocess environment so the call is billed to the subscription.
  anthropic   Anthropic Messages API with ANTHROPIC_API_KEY (pip install anthropic).
  ollama      Local Ollama server (e.g. llama3.2, as in the paper's first version).
  mock        No network; the caller uses the rule-based policy instead.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

CLAUDE_PROVIDERS = frozenset({"claude_cli", "anthropic"})
SUPPORTED_PROVIDERS = frozenset({"mock", "ollama"}) | CLAUDE_PROVIDERS
NON_RETRYABLE_HTTP = frozenset({400, 401, 403, 404, 405, 422})


@dataclass
class LLMResponse:
    provider: str
    model: str
    raw_text: str
    latency_ms: float
    retries: int = 0
    resolved_model: str = ""
    usage: dict[str, Any] = field(default_factory=dict)


class LLMError(RuntimeError):
    pass


class LLMClient:
    OPTIONAL_CLI_FLAGS = ("--tools", "--disallowedTools", "--no-session-persistence", "--effort",
                          "--fallback-model", "--json-schema")

    def __init__(self, provider: str, model: str, *, timeout_seconds: float = 120.0, max_retries: int = 2,
                 temperature: float = 0.0, effort: str = "", json_schema: dict | None = None,
                 base_url: str = "http://127.0.0.1:11434", cli_path: str | None = None, max_tokens: int = 1200,
                 rate_limit_max_wait: float = 3 * 3600, cli_max_turns: int = 8):
        if provider not in SUPPORTED_PROVIDERS:
            raise ValueError(f"unsupported provider {provider!r}; choose one of {sorted(SUPPORTED_PROVIDERS)}")
        self.provider = provider
        self.model = model
        self.timeout = float(timeout_seconds)
        self.max_retries = int(max_retries)
        self.temperature = float(temperature)
        self.effort = (effort or "").strip()
        self.json_schema = json_schema
        self.base_url = base_url.rstrip("/")
        self.cli_path = cli_path or os.environ.get("CLAUDE_CLI_PATH") or "claude"
        self.max_tokens = int(max_tokens)
        self.rate_limit_max_wait = float(rate_limit_max_wait)
        self.cli_max_turns = int(cli_max_turns)
        self._rate_limit_waited = 0.0
        self._dropped_flags: set[str] = set()
        self._schema_off = False
        self.last_error = ""

    # ================================================================ public
    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        started = time.monotonic()
        if self.provider == "claude_cli":
            return self._claude_cli(system_prompt, user_prompt, started)
        if self.provider == "anthropic":
            return self._anthropic(system_prompt, user_prompt, started)
        if self.provider == "ollama":
            return self._ollama(system_prompt, user_prompt, started)
        raise LLMError("the mock provider has no completion endpoint (use the rule policy)")

    def preflight(self) -> dict[str, Any]:
        out: dict[str, Any] = {"provider": self.provider, "model": self.model, "ok": False, "error": ""}
        if self.provider == "mock":
            out["ok"] = True
            return out
        if self.provider == "claude_cli":
            try:
                exe = self._resolve_cli()
            except LLMError as error:
                out["error"] = str(error)
                return out
            out["cli"] = exe
            if not os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"):
                out["warning"] = ("CLAUDE_CODE_OAUTH_TOKEN is not set; the CLI will fall back to an interactive "
                                  "login if one exists (create a token with: claude setup-token)")
            try:
                done = subprocess.run([*self._cli_prefix(exe), "auth", "status"], capture_output=True, text=True, timeout=30,
                                      env=self._claude_env())
                status = json.loads(done.stdout or "{}")
                out["auth_method"] = status.get("authMethod", "")
                out["ok"] = bool(status.get("loggedIn", True)) and done.returncode == 0
                if out["auth_method"] and out["auth_method"] != "oauth_token" and os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"):
                    out["warning"] = f"authMethod={out['auth_method']!r}, expected 'oauth_token'"
            except Exception as error:  # older CLIs have no `auth status`; a test call decides
                out["ok"] = True
                out["warning"] = f"`claude auth status` unavailable ({type(error).__name__}); rely on the test call"
            return out
        if self.provider == "anthropic":
            try:
                import anthropic  # noqa: F401
            except Exception:
                out["error"] = "pip install anthropic"
                return out
            out["ok"] = bool(os.environ.get("ANTHROPIC_API_KEY"))
            out["error"] = "" if out["ok"] else "ANTHROPIC_API_KEY is not set"
            return out
        try:
            with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=5) as response:
                names = [m.get("name", "") for m in json.loads(response.read() or b"{}").get("models", [])]
            out["available"] = names
            out["ok"] = any(n == self.model or n.split(":")[0] == self.model.split(":")[0] for n in names)
            out["error"] = "" if out["ok"] else f"model {self.model!r} not pulled (ollama pull {self.model})"
        except Exception as error:
            out["error"] = f"{type(error).__name__}: {error}"
        return out

    # ================================================================ Claude CLI
    def _claude_env(self) -> dict[str, str]:
        env = dict(os.environ)
        for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
            env.pop(key, None)       # these outrank the OAuth token in -p mode
        return env

    def _resolve_cli(self) -> str:
        found = shutil.which(self.cli_path)
        if found:
            return found
        if os.path.isfile(self.cli_path):
            return self.cli_path
        raise LLMError(f"claude CLI not found ({self.cli_path!r}); install Claude Code or set CLAUDE_CLI_PATH")

    @staticmethod
    def _cli_prefix(exe: str) -> list[str]:
        """A ``.py`` CLI (the test double in tests/fake_claude.py) runs under the current interpreter."""
        return [sys.executable, exe] if exe.lower().endswith(".py") else [exe]

    @staticmethod
    def _cmd_wrapper(exe: str) -> bool:
        """npm installs on Windows expose claude.cmd; cmd.exe re-parses its arguments."""
        return sys.platform.startswith("win") and exe.lower().endswith((".cmd", ".bat"))

    def _schema_on_cli(self, exe: str) -> bool:
        # cmd.exe can mangle a JSON string argument; on such wrappers the schema goes into the prompt.
        return not self._cmd_wrapper(exe)

    def _claude_command(self, exe: str, system_file: str) -> list[str]:
        cmd = [*self._cli_prefix(exe), "-p", "Answer using only the JSON controller record provided on standard input.",
               "--output-format", "json", "--model", self.model, "--system-prompt-file", system_file,
               "--max-turns", str(self.cli_max_turns)]
        # No tools: the model answers from the prompt alone (an empty argument does not survive a .cmd wrapper,
        # so the built-in tools are listed explicitly there).
        no_tools = ("--disallowedTools", ["Bash,Edit,Write,Read,Glob,Grep,WebFetch,WebSearch,Task,NotebookEdit,mcp__*"]) \
            if self._cmd_wrapper(exe) else ("--tools", [""])
        optional: list[tuple[str, list[str]]] = [no_tools, ("--no-session-persistence", [])]
        if not self._cmd_wrapper(exe):
            optional.insert(1, ("--disallowedTools", ["mcp__*"]))
        if self.json_schema and not self._schema_off and self._schema_on_cli(exe):
            optional.append(("--json-schema", [json.dumps(self.json_schema, sort_keys=True)]))
        if self.effort:
            optional.append(("--effort", [self.effort]))
        for flag, values in optional:
            if flag not in self._dropped_flags:
                cmd += [flag, *values]
        return cmd

    @staticmethod
    def _rate_limited(message: str) -> bool:
        low = message.lower()
        return any(t in low for t in ("usage limit", "rate limit", "rate_limit", "limit reached", "limit will reset",
                                      "resets at", "too many requests", "429", "overloaded", "529", "quota"))

    def _unsupported_flag(self, message: str) -> str:
        low = message.lower()
        if not any(t in low for t in ("unknown option", "unrecognized", "not supported", "invalid option", "unknown argument")):
            return ""
        for flag in self.OPTIONAL_CLI_FLAGS:
            if flag.lower() in low and flag not in self._dropped_flags:
                return flag
        return ""

    def _claude_cli(self, system_prompt: str, user_prompt: str, started: float) -> LLMResponse:
        exe = self._resolve_cli()
        if self.json_schema and (self._schema_off or not self._schema_on_cli(exe)):
            user_prompt = (user_prompt + "\n\nReturn one JSON object that validates against this JSON Schema, and nothing else:\n"
                           + json.dumps(self.json_schema, sort_keys=True))
        last_error = ""
        for attempt in range(self.max_retries + 1):
            with tempfile.TemporaryDirectory(prefix="llm_mtd_mutate_") as workdir:
                system_file = os.path.join(workdir, "system_prompt.txt")
                with open(system_file, "w", encoding="utf-8") as handle:
                    handle.write(system_prompt)
                try:
                    done = subprocess.run(self._claude_command(exe, system_file), input=user_prompt,
                                          capture_output=True, text=True, encoding="utf-8", errors="replace",
                                          timeout=self.timeout, env=self._claude_env(), cwd=workdir)
                except subprocess.TimeoutExpired:
                    last_error = f"timed out after {self.timeout:.0f}s"
                    continue
                except Exception as error:
                    last_error = f"{type(error).__name__}: {error}"
                    continue
            try:
                envelope = json.loads(done.stdout or "{}")
            except json.JSONDecodeError:
                last_error = f"non-JSON CLI output: {(done.stdout or done.stderr)[:300]}"
                flag = self._unsupported_flag(f"{done.stdout} {done.stderr}")
                if flag:
                    self._dropped_flags.add(flag)
                    return self._claude_cli(system_prompt, user_prompt, started)
                continue
            if done.returncode != 0 or envelope.get("is_error"):
                subtype = str(envelope.get("subtype") or "")
                detail = str(envelope.get("result") or done.stderr or "").strip()
                last_error = ((f"[{subtype}] " if subtype else "") + (detail or f"exit {done.returncode}"))[:400]
                if self.json_schema and not self._schema_off and ("max_turns" in subtype or "structured" in last_error.lower()):
                    self._schema_off = True
                    try:
                        return self._claude_cli(system_prompt, user_prompt, started)
                    finally:
                        self._schema_off = False
                if self._rate_limited(f"{last_error} {done.stderr}") and self._rate_limit_waited < self.rate_limit_max_wait:
                    delay = min(max(60.0, self._rate_limit_waited), 900.0, self.rate_limit_max_wait - self._rate_limit_waited)
                    print(f"[llm] Claude usage/rate limit; waiting {delay:.0f}s: {last_error[:160]}", flush=True)
                    time.sleep(delay)
                    self._rate_limit_waited += delay
                    return self._claude_cli(system_prompt, user_prompt, started)
                flag = self._unsupported_flag(f"{last_error} {done.stderr}")
                if flag:
                    self._dropped_flags.add(flag)
                    return self._claude_cli(system_prompt, user_prompt, started)
                if any(t in last_error.lower() for t in ("invalid api key", "authentication", "401", "403", "not logged in")):
                    raise LLMError(f"Claude CLI authentication failed: {last_error}")
                continue
            structured = envelope.get("structured_output")
            raw = json.dumps(structured) if isinstance(structured, (dict, list)) else str(envelope.get("result") or "")
            usage = envelope.get("modelUsage") if isinstance(envelope.get("modelUsage"), dict) else {}
            self._rate_limit_waited = 0.0
            return LLMResponse(self.provider, self.model, raw, (time.monotonic() - started) * 1000.0, attempt,
                               ",".join(sorted(usage)) or self.model,
                               {"total_cost_usd": envelope.get("total_cost_usd"), "duration_api_ms": envelope.get("duration_api_ms"),
                                "num_turns": envelope.get("num_turns"), "usage": envelope.get("usage")})
        self.last_error = last_error
        raise LLMError(f"Claude CLI completion failed: {last_error}")

    # ================================================================ Anthropic API
    def _anthropic(self, system_prompt: str, user_prompt: str, started: float) -> LLMResponse:
        try:
            import anthropic
        except Exception as error:
            raise LLMError("pip install anthropic") from error
        client = anthropic.Anthropic(timeout=self.timeout, max_retries=self.max_retries)
        prompt = user_prompt
        if self.json_schema:
            prompt += ("\n\nReturn one JSON object that validates against this JSON Schema, and nothing else:\n"
                       + json.dumps(self.json_schema, sort_keys=True))
        message = client.messages.create(model=self.model, max_tokens=self.max_tokens, temperature=self.temperature,
                                         system=system_prompt, messages=[{"role": "user", "content": prompt}])
        raw = "".join(getattr(b, "text", "") for b in message.content if getattr(b, "type", "") == "text")
        usage = getattr(message, "usage", None)
        return LLMResponse(self.provider, self.model, raw, (time.monotonic() - started) * 1000.0, 0,
                           str(getattr(message, "model", self.model)),
                           {"input_tokens": getattr(usage, "input_tokens", None), "output_tokens": getattr(usage, "output_tokens", None)})

    # ================================================================ Ollama
    def _ollama(self, system_prompt: str, user_prompt: str, started: float) -> LLMResponse:
        prompt = f"{system_prompt}\n\n{user_prompt}"
        if self.json_schema:
            prompt += "\n\nReturn one JSON object that validates against this JSON Schema:\n" + json.dumps(self.json_schema)
        last_error = ""
        for attempt in range(self.max_retries + 1):
            body = json.dumps({"model": self.model, "prompt": prompt, "stream": False, "format": "json",
                               "options": {"temperature": self.temperature}, "keep_alive": "30m"}).encode("utf-8")
            request = urllib.request.Request(f"{self.base_url}/api/generate", data=body,
                                             headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    parsed = json.loads(response.read().decode("utf-8", errors="replace") or "{}")
                return LLMResponse(self.provider, self.model, str(parsed.get("response", "")),
                                   (time.monotonic() - started) * 1000.0, attempt, self.model,
                                   {"eval_count": parsed.get("eval_count"), "prompt_eval_count": parsed.get("prompt_eval_count")})
            except urllib.error.HTTPError as error:
                last_error = f"HTTP {error.code}"
                if error.code in NON_RETRYABLE_HTTP:
                    raise LLMError(f"Ollama: {last_error} (model {self.model!r} pulled?)") from error
            except Exception as error:
                last_error = f"{type(error).__name__}: {error}"
        raise LLMError(f"Ollama completion failed: {last_error}")
