#!/usr/bin/env python3
"""Talk to an assistant in your browser, through local VoiceStudio.

You speak into the page; VoiceStudio writes down what you said, a language
model answers, and VoiceStudio speaks the answer in the voice you chose.

Run VoiceStudio first (default http://localhost:3900), then:

    python examples/agentic/voice_chat.py --voice <voice id or name>

and open http://127.0.0.1:3980. Listening and speaking stay on this machine.
The model that writes the answers is your choice:

    --llm local    a model server on this machine that speaks the OpenAI chat
                   format: Ollama (the default address), LM Studio, llama.cpp.
                   --llm-url takes any other address in that format, such as
                   a hosted API, with its key in LLM_API_KEY; what you say,
                   as text, is then sent there.
    --llm claude   Claude, through the Anthropic SDK (`pip install anthropic`).
                   What you say, as text, is then sent to Anthropic.

This script needs nothing beyond Python for `--llm local`. The page is served
to this machine only. See docs/agentic-voice.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Iterator

PAGE = Path(__file__).with_name("voice_chat.html")
VOICESTUDIO_URL = os.environ.get("OMNIVOICE_API_URL", "http://localhost:3900")
LOCAL_LLM_URL = "http://127.0.0.1:11434/v1"  # Ollama
PORT = 3980  # clear of the ports VoiceStudio itself listens on (3900 to 3902, 3950)
CLAUDE_MODEL = "claude-opus-5-5"
MAX_BODY = 32 * 1024 * 1024  # one spoken turn is a few hundred kilobytes
SYSTEM_PROMPT = (
    "You are a voice assistant. The person is talking to you out loud and "
    "hears your answer as speech, so answer the way people talk: one to three "
    "short sentences, plain words, no lists, no markdown, no emoji, and "
    "numbers written as words. Their words reach you through speech "
    "recognition, so read past small transcription mistakes and ask again "
    "when you cannot tell what was said. Answer in the language and dialect "
    "the person speaks."
)

Llm = Callable[[list], Iterator[str]]


class ChatError(RuntimeError):
    """Something the person running the example can act on."""


def _error_detail(body: bytes) -> str:
    try:
        payload = json.loads(body)
    except ValueError:
        return body.decode("utf-8", "replace").strip()[:300]
    error = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(error, dict):
        return str(error.get("message") or error)
    return str(error or (payload.get("detail") if isinstance(payload, dict) else payload))


def _open(url: str, *, headers=None, data=None, timeout=300):
    host = urllib.parse.urlsplit(url).netloc
    try:
        return urllib.request.urlopen(
            urllib.request.Request(url, data=data, headers=headers or {}), timeout=timeout)
    except urllib.error.HTTPError as exc:
        raise ChatError(f"{host} answered {exc.code}: {_error_detail(exc.read(4000))}") from None
    except (urllib.error.URLError, OSError) as exc:
        raise ChatError(f"Could not reach {host}: {getattr(exc, 'reason', exc)}") from None


class VoiceStudio:
    """The two VoiceStudio calls the page needs: listen and speak."""

    def __init__(self, base: str, key: str = "", *, voice: str = "default",
                 language: str = "", tts_model: str = "tts-1", steps: int = 0):
        self._base = base.rstrip("/") + "/v1"
        self._headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.voice, self.language, self.tts_model, self.steps = voice, language, tts_model, steps

    def listen(self, wav: bytes) -> str:
        fields = {"response_format": "json"}
        if self.language:
            fields["language"] = self.language
        boundary = uuid.uuid4().hex
        parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
                 for name, value in fields.items()]
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="turn.wav"\r\n'
                     f"Content-Type: audio/wav\r\n\r\n".encode() + wav + f"\r\n--{boundary}--\r\n".encode())
        with _open(self._base + "/audio/transcriptions", data=b"".join(parts), headers={
                **self._headers, "Content-Type": f"multipart/form-data; boundary={boundary}"}) as response:
            return str(json.loads(response.read()).get("text") or "").strip()

    def speak(self, text: str) -> bytes:
        payload = {"model": self.tts_model, "input": text, "voice": self.voice, "response_format": "wav"}
        if self.language:
            payload["language"] = self.language
        if self.steps:
            payload["num_step"] = self.steps
        with _open(self._base + "/audio/speech", data=json.dumps(payload).encode("utf-8"),
                   headers={**self._headers, "Content-Type": "application/json"}) as response:
            return response.read()


def local_llm(base: str, model: str = "", key: str = "") -> tuple[Llm, str]:
    """A model server on this machine that speaks the OpenAI chat format."""
    base = base.rstrip("/")
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    if not model:
        with _open(base + "/models", headers=headers, timeout=10) as response:
            models = [item.get("id") for item in json.loads(response.read()).get("data") or []]
        if not models:
            raise ChatError(f"{base} has no models yet. With Ollama, pull one first: ollama pull gemma3")
        model = models[0]

    def reply(messages: list) -> Iterator[str]:
        body = json.dumps({"model": model, "messages": messages, "stream": True}).encode("utf-8")
        with _open(base + "/chat/completions", data=body, headers=headers) as response:
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                choices = json.loads(line[5:]).get("choices") or [{}]
                text = (choices[0].get("delta") or {}).get("content")
                if text:
                    yield text

    return reply, f"{model} on {urllib.parse.urlsplit(base).netloc}"


def claude_llm(model: str = "") -> tuple[Llm, str]:
    """Claude, through the Anthropic SDK. Credentials come from the environment."""
    try:
        import anthropic
    except ImportError:
        raise ChatError("--llm claude needs the Anthropic SDK: pip install anthropic") from None
    model = model or CLAUDE_MODEL
    client = anthropic.Anthropic()

    def reply(messages: list) -> Iterator[str]:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [m for m in messages if m["role"] != "system"]
        try:
            # Spoken answers are short and wanted quickly, so thinking stays
            # light. If the model declines a request, `fallbacks` lets the API
            # hand that turn to another Claude model in the same call.
            with client.beta.messages.stream(
                model=model, max_tokens=8192, system=system, messages=turns,
                output_config={"effort": "low"},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            ) as stream:
                yield from stream.text_stream
                if stream.get_final_message().stop_reason == "refusal":
                    raise ChatError("The assistant declined to answer that.")
        except anthropic.AuthenticationError:
            raise ChatError("Anthropic did not accept the credentials: run `ant auth login`, "
                            "or set ANTHROPIC_API_KEY.") from None
        except anthropic.RateLimitError:
            raise ChatError("Anthropic is rate limiting this account; try again in a moment.") from None
        except anthropic.APIStatusError as exc:
            raise ChatError(f"Anthropic answered {exc.status_code}: {exc.message}") from None
        except anthropic.APIConnectionError:
            raise ChatError("Could not reach Anthropic.") from None
        except TypeError as exc:  # a missing credential surfaces when the request is built
            raise ChatError(f"{exc} Run `ant auth login`, or set ANTHROPIC_API_KEY.") from None

    return reply, f"Claude ({model})"


class App:
    def __init__(self, studio: VoiceStudio, llm: Llm, llm_name: str, *,
                 system: str = SYSTEM_PROMPT, greeting: str = ""):
        self.studio, self.llm, self.llm_name = studio, llm, llm_name
        self.system, self.greeting = system, greeting

    def config(self) -> dict:
        return {"voice": self.studio.voice, "language": self.studio.language,
                "llm": self.llm_name, "greeting": self.greeting}

    def reply(self, turns: list) -> Iterator[str]:
        system = self.system
        if self.greeting:  # said by the page before the first turn, so it is not a turn here
            system += f"\n\nYou opened the conversation by saying: {self.greeting}"
        messages = [{"role": "system", "content": system}]
        for turn in turns:
            if turn.get("role") in ("user", "assistant") and str(turn.get("content") or "").strip():
                messages.append({"role": turn["role"], "content": str(turn["content"])})
        if messages[-1]["role"] != "user":
            raise ChatError("There is nothing to answer yet.")
        return self.llm(messages)


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, body: bytes, content_type: str, status: int = 200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload, status: int = 200):
            self._send(json.dumps(payload).encode("utf-8"), "application/json", status)

        def _allowed(self) -> bool:
            """Only this machine's own page may use the example.

            Another website open in the same browser could otherwise make this
            server speak, listen or spend model credit, by addressing it
            directly or through a host name it points at 127.0.0.1.
            """
            host = self.headers.get("Host", "")
            name = host.rsplit(":", 1)[0] if ":" in host else host
            if name not in ("127.0.0.1", "localhost", "[::1]"):
                return False
            origin = self.headers.get("Origin")
            return origin is None or origin == f"http://{host}"

        def do_GET(self):
            if not self._allowed():
                return self._json({"error": "This page is served to this machine only."}, 403)
            if self.path in ("/", "/index.html"):
                return self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
            if self.path == "/api/config":
                return self._json(app.config())
            self._json({"error": "Not found."}, 404)

        def do_POST(self):
            if not self._allowed():
                return self._json({"error": "This page is served to this machine only."}, 403)
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if not 0 < length <= MAX_BODY:
                return self._json({"error": "Send one spoken turn at a time."}, 413 if length > 0 else 400)
            body = self.rfile.read(length)
            try:
                if self.path == "/api/listen":
                    return self._json({"text": app.studio.listen(body)})
                payload = json.loads(body)
                if self.path == "/api/speak":
                    return self._send(app.studio.speak(str(payload.get("text") or "")), "audio/wav")
                if self.path == "/api/reply":
                    return self._stream(app.reply(payload.get("messages") or []))
            except ChatError as exc:
                return self._json({"error": str(exc)}, 502)
            except ValueError:
                return self._json({"error": "That request was not valid JSON."}, 400)
            self._json({"error": "Not found."}, 404)

        def _stream(self, deltas: Iterator[str]):
            """One JSON object per line as the answer is written, then the connection closes."""
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def line(payload):
                self.wfile.write(json.dumps(payload).encode("utf-8") + b"\n")
                self.wfile.flush()

            try:
                for text in deltas:
                    line({"text": text})
                line({"done": True})
            except ChatError as exc:
                line({"error": str(exc)})
            except (BrokenPipeError, ConnectionResetError):
                pass  # the page stopped listening to this answer

    return Handler


def serve(app: App, port: int = PORT) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))
    server.daemon_threads = True
    return server


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog="OMNIVOICE_API_URL and OMNIVOICE_API_KEY point at a VoiceStudio on another "
               "machine. LLM_API_KEY is sent to --llm-url when set. --llm claude reads "
               "Anthropic credentials from the environment.")
    parser.add_argument("--voice", default=os.environ.get("OMNIVOICE_VOICE", "default"),
                        help="voice id or name, from GET /v1/audio/voices (default: the engine's own voice)")
    parser.add_argument("--language", default="", help="language you will speak, e.g. ar or en (default: detect)")
    parser.add_argument("--llm", choices=("local", "claude"), default="local",
                        help="who writes the answers (default: a model server on this machine)")
    parser.add_argument("--llm-url", default=LOCAL_LLM_URL,
                        help=f"OpenAI-format address of the local model server (default: {LOCAL_LLM_URL})")
    parser.add_argument("--llm-model", default="",
                        help=f"model name (default: the local server's first model, or {CLAUDE_MODEL})")
    parser.add_argument("--system", default="", help="what the assistant is and how it should answer")
    parser.add_argument("--system-file", type=Path, help="read --system from a file")
    parser.add_argument("--greeting", default="", help="a line the assistant says first")
    parser.add_argument("--tts-model", default="tts-1",
                        help="VoiceStudio engine id (default: tts-1, the engine active in VoiceStudio)")
    parser.add_argument("--tts-steps", type=int, default=0, metavar="N",
                        help="synthesis steps for engines that take them, such as OmniVoice: fewer is "
                             "faster and a little rougher (default: the engine's own, 16 for OmniVoice)")
    parser.add_argument("--url", default=VOICESTUDIO_URL, help=f"VoiceStudio backend (default: {VOICESTUDIO_URL})")
    parser.add_argument("--port", type=int, default=PORT, help=f"port for the page (default: {PORT})")
    args = parser.parse_args(argv)
    try:
        system = args.system_file.read_text(encoding="utf-8") if args.system_file else args.system
        if args.llm == "claude":
            llm, llm_name = claude_llm(args.llm_model)
        else:
            llm, llm_name = local_llm(args.llm_url, args.llm_model, os.environ.get("LLM_API_KEY", ""))
        studio = VoiceStudio(args.url, os.environ.get("OMNIVOICE_API_KEY", ""), voice=args.voice,
                             language=args.language, tts_model=args.tts_model, steps=args.tts_steps)
        app = App(studio, llm, llm_name, system=system.strip() or SYSTEM_PROMPT, greeting=args.greeting)
        try:
            server = serve(app, args.port)
        except OSError as exc:
            raise ChatError(f"Port {args.port} cannot be used ({exc.strerror or exc}). "
                            "Pick another with --port.") from None
    except (ChatError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Open http://127.0.0.1:{args.port}  (voice: {args.voice}, answers: {llm_name})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
