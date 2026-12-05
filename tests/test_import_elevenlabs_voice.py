"""scripts/import_elevenlabs_voice.py against stand-ins for both services."""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import import_elevenlabs_voice as script  # noqa: E402

VOICE = {
    "voice_id": "voice123", "name": "Lin",
    "samples": [
        {"sample_id": "s1", "file_name": "one.mp3", "duration_secs": 36.7},
        {"sample_id": "s2", "file_name": "two.mp3", "duration_secs": 40.2},
    ],
}
PLS = """<lexicon version="1.0" xmlns="http://www.w3.org/2005/01/pronunciation-lexicon" xml:lang="ar-PS">
  <lexeme><grapheme>قهوة</grapheme><alias>ʔahwe</alias></lexeme>
  <lexeme><grapheme>بـ</grapheme><alias>b-</alias></lexeme>
</lexicon>"""


@pytest.fixture
def services(monkeypatch):
    """One local server playing ElevenLabs and VoiceStudio; records every request."""
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _reply(self, body: bytes, content_type="application/json", status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _record(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            calls.append({"method": self.command, "path": self.path, "body": body,
                          "headers": {k.lower(): v for k, v in self.headers.items()}})
            return body

        def do_GET(self):
            self._record()
            if self.path == "/v1/voices/voice123":
                self._reply(json.dumps(VOICE).encode())
            elif self.path == "/v1/voices/voice123/samples/s2/audio":
                self._reply(b"SAMPLE-TWO", "audio/mpeg")
            else:
                self._reply(b'{"detail": "voice_not_found"}', status=404)

        def do_POST(self):
            self._record()
            if self.path.startswith("/v1/text-to-speech/voice123"):
                self._reply(b"SPOKEN-LINE", "audio/mpeg")
            elif self.path == "/profiles":
                self._reply(b'{"id": "abc12345", "name": "Lin"}')
            else:
                self._reply(b"{}")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setenv("ELEVENLABS_API_KEY", "secret-key")
    monkeypatch.delenv("OMNIVOICE_API_KEY", raising=False)
    yield base, calls
    server.shutdown()
    server.server_close()


def run(base, *argv):
    return script.main([*argv, "--url", base, "--elevenlabs-url", base])


def test_imports_the_voice_from_a_spoken_line(services, capsys):
    base, calls = services
    assert run(base, "voice123", "--consent", "speaker_permission") == 0
    assert [(c["method"], c["path"].split("?")[0]) for c in calls] == [
        ("GET", "/v1/voices/voice123"),
        ("POST", "/v1/text-to-speech/voice123"),
        ("POST", "/profiles"),
        ("POST", "/profiles/abc12345/attestation"),
    ]
    spoken = json.loads(calls[1]["body"])
    assert spoken == {"text": script.REFERENCE_LINE, "model_id": "eleven_multilingual_v2"}
    upload = calls[2]["body"]
    assert b'name="ref_audio"; filename="reference.mp3"' in upload and b"SPOKEN-LINE" in upload
    assert b'name="name"\r\n\r\nLin\r\n' in upload and b'name="language"\r\n\r\nar\r\n' in upload
    # The clip's exact words are its transcript, so nothing has to be transcribed.
    assert script.REFERENCE_LINE.encode("utf-8") in upload
    assert json.loads(calls[3]["body"]) == {"basis": "speaker_permission"}
    assert "abc12345" in capsys.readouterr().out


def test_the_elevenlabs_key_goes_only_to_elevenlabs(services):
    base, calls = services
    run(base, "voice123", "--consent", "own_voice")
    for call in calls:
        to_elevenlabs = call["path"].startswith("/v1/")
        assert (call["headers"].get("xi-api-key") == "secret-key") is to_elevenlabs
        assert b"secret-key" not in call["body"]
        assert "authorization" not in call["headers"]


def test_a_sample_can_be_the_reference(services):
    base, calls = services
    assert run(base, "voice123", "--consent", "own_voice", "--reference", "sample", "--sample", "2",
               "--name", "Lin (sample)") == 0
    assert calls[1]["path"] == "/v1/voices/voice123/samples/s2/audio"
    upload = calls[2]["body"]
    assert b"SAMPLE-TWO" in upload and b'name="ref_text"\r\n\r\n\r\n' in upload
    assert "Lin (sample)".encode() in upload


def test_nothing_is_saved_without_a_consent_basis(services, capsys):
    base, calls = services
    assert run(base, "voice123") == 1
    assert [c["path"] for c in calls] == ["/v1/voices/voice123"]
    assert "--consent" in capsys.readouterr().err


def test_list_samples(services, capsys):
    base, calls = services
    assert run(base, "voice123", "--list-samples") == 0
    assert capsys.readouterr().out.splitlines() == ["1. one.mp3 (37 s)", "2. two.mp3 (40 s)"]
    assert len(calls) == 1


def test_the_lexicon_becomes_the_voice_dictionary(services, tmp_path, capsys):
    base, calls = services
    lexicon = tmp_path / "words.pls"
    lexicon.write_text(PLS, encoding="utf-8")
    assert run(base, "voice123", "--consent", "own_voice", "--lexicon", str(lexicon)) == 0
    sent = json.loads(calls[-1]["body"])
    assert calls[-1]["path"] == "/pronunciation/import"
    assert sent["profile_id"] == "abc12345" and sent["replace"] is True
    assert {entry["term"] for entry in sent["entries"]} == {"قهوة", "القهوة"}
    assert {entry["language"] for entry in sent["entries"]} == {"*"}
    assert "2 pronunciation entries" in capsys.readouterr().out


def test_a_lexicon_can_be_loaded_into_an_existing_voice(services, tmp_path, monkeypatch):
    base, calls = services
    monkeypatch.delenv("ELEVENLABS_API_KEY")
    lexicon = tmp_path / "words.pls"
    lexicon.write_text(PLS, encoding="utf-8")
    assert run(base, "--profile-id", "zzz99999", "--lexicon", str(lexicon),
               "--respelling", "latin") == 0
    assert [c["path"] for c in calls] == ["/pronunciation/import"]
    sent = json.loads(calls[0]["body"])
    assert sent["profile_id"] == "zzz99999"
    assert sent["entries"][0]["replacement"] == "ʔahwe"


def test_errors_name_the_service_and_its_answer(services, capsys, monkeypatch):
    base, _calls = services
    assert run(base, "missing", "--consent", "own_voice") == 1
    assert "404" in capsys.readouterr().err
    monkeypatch.delenv("ELEVENLABS_API_KEY")
    assert run(base, "voice123", "--consent", "own_voice") == 1
    assert "ELEVENLABS_API_KEY" in capsys.readouterr().err
