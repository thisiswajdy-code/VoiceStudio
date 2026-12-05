#!/usr/bin/env python3
"""Bring one of your ElevenLabs voices into a running VoiceStudio.

VoiceStudio clones a voice from one reference clip. This fetches that clip
from your ElevenLabs account and saves it as a voice in the VoiceStudio
running on this machine. The audio goes straight from ElevenLabs into your
VoiceStudio data folder.

    export ELEVENLABS_API_KEY=...
    python scripts/import_elevenlabs_voice.py <voice-id> --consent speaker_permission

The reference is, by default, a short line spoken by the ElevenLabs voice
(about 90 characters of your quota), so the clone matches the voice as you
hear it there and its transcript is exact. ``--reference sample`` uses one of
the recordings the voice was made from instead; ``--list-samples`` shows them.

``--lexicon words.pls`` also loads a Palestinian Arabic transliteration
lexicon as that voice's own pronunciation dictionary (see
``scripts/palestinian_lexicon.py``).

The ElevenLabs key is read from the environment only. ``--consent`` records
on the voice whether it is your own voice or you have the speaker's
permission; without one of those, do not clone it.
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
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import palestinian_lexicon  # noqa: E402

ELEVENLABS_URL = "https://api.elevenlabs.io"
VOICESTUDIO_URL = "http://127.0.0.1:3900"
# What the reference clip says: about fifteen seconds of everyday Palestinian
# Arabic. It is saved as the voice's reference text, so keep the two in step.
REFERENCE_LINE = (
    "مرحبا، كيف حالكم؟ اليوم الجو حلو كثير، فقلت بطلع أتمشى شوي في البلد القديمة. "
    "بحب أشرب قهوتي الصبح على البلكونة، وبعدين بروح عالسوق أشتري خضرة وفواكه. "
    "وإنتو، شو بتحبوا تعملوا بيوم العطلة؟"
)


class VoiceImportError(RuntimeError):
    """Something the person running the script can act on."""


def _request(url: str, *, headers=None, data=None, method=None, timeout=300):
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read(2000).decode("utf-8", "replace").strip()
        raise VoiceImportError(f"{urllib.parse.urlsplit(url).netloc} answered {exc.code}: {detail}") from None
    except urllib.error.URLError as exc:
        raise VoiceImportError(f"Could not reach {urllib.parse.urlsplit(url).netloc}: {exc.reason}") from None


def _multipart(fields: dict[str, str], file_field: str, filename: str, content: bytes, mime: str):
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'
                     .encode() + value.encode("utf-8") + b"\r\n")
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; '
        f'filename="{filename}"\r\nContent-Type: {mime}\r\n\r\n'.encode() + content + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


class ElevenLabs:
    def __init__(self, key: str, base: str = ELEVENLABS_URL):
        self._headers = {"xi-api-key": key}
        self._base = base.rstrip("/")

    def voice(self, voice_id: str) -> dict:
        voice_id = urllib.parse.quote(voice_id, safe="")
        return json.loads(_request(f"{self._base}/v1/voices/{voice_id}", headers=self._headers))

    def sample(self, voice_id: str, sample_id: str) -> bytes:
        voice_id, sample_id = (urllib.parse.quote(part, safe="") for part in (voice_id, sample_id))
        return _request(f"{self._base}/v1/voices/{voice_id}/samples/{sample_id}/audio",
                        headers=self._headers)

    def speak(self, voice_id: str, text: str, model: str) -> bytes:
        voice_id = urllib.parse.quote(voice_id, safe="")
        return _request(
            f"{self._base}/v1/text-to-speech/{voice_id}?output_format=mp3_44100_128",
            headers={**self._headers, "Content-Type": "application/json", "Accept": "audio/mpeg"},
            data=json.dumps({"text": text, "model_id": model}).encode("utf-8"),
        )


class VoiceStudio:
    def __init__(self, base: str = VOICESTUDIO_URL, key: str = ""):
        self._base = base.rstrip("/")
        self._headers = {"Authorization": f"Bearer {key}"} if key else {}

    def _json(self, path: str, payload: dict) -> dict:
        return json.loads(_request(
            self._base + path, data=json.dumps(payload).encode("utf-8"),
            headers={**self._headers, "Content-Type": "application/json"}))

    def create_voice(self, name: str, language: str, audio: bytes, filename: str, ref_text: str) -> dict:
        body, content_type = _multipart(
            {"name": name, "language": language, "ref_text": ref_text, "kind": "clone"},
            "ref_audio", filename, audio, "audio/mpeg")
        return json.loads(_request(self._base + "/profiles", data=body,
                                   headers={**self._headers, "Content-Type": content_type}))

    def attest(self, profile_id: str, basis: str) -> None:
        self._json(f"/profiles/{urllib.parse.quote(profile_id, safe='')}/attestation", {"basis": basis})

    def import_dictionary(self, profile_id: str, entries: list[dict]) -> dict:
        return self._json("/pronunciation/import",
                          {"entries": entries, "replace": True, "profile_id": profile_id})


def _pick_sample(voice: dict, number: int) -> dict:
    samples = voice.get("samples") or []
    if not samples:
        raise VoiceImportError("This voice has no downloadable samples; use --reference speech.")
    if not 1 <= number <= len(samples):
        raise VoiceImportError(f"--sample must be between 1 and {len(samples)}.")
    return samples[number - 1]


def _dictionary(path: Path, mode: str) -> tuple[list[dict], dict]:
    return palestinian_lexicon.build_entries(
        palestinian_lexicon.read_pls(path.read_text(encoding="utf-8")), mode=mode)


def run(args, out=print) -> int:
    studio = VoiceStudio(args.url, os.environ.get("OMNIVOICE_API_KEY", ""))
    entries = stats = None
    if args.lexicon:
        entries, stats = _dictionary(args.lexicon, args.respelling)  # fail before any upload

    profile_id = args.profile_id
    if not profile_id or args.list_samples:
        key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
        if not key:
            raise VoiceImportError("Set ELEVENLABS_API_KEY to your ElevenLabs API key.")
        if not args.voice_id:
            raise VoiceImportError("Give the ElevenLabs voice id.")
        eleven = ElevenLabs(key, args.elevenlabs_url)
        voice = eleven.voice(args.voice_id)
        if args.list_samples:
            for n, sample in enumerate(voice.get("samples") or [], 1):
                out(f"{n}. {sample.get('file_name', '')} ({sample.get('duration_secs') or 0:.0f} s)")
            return 0
        if not args.consent:
            raise VoiceImportError(
                "Say whose voice this is: --consent own_voice, or --consent speaker_permission "
                "when the speaker agreed to the clone.")
        name = args.name or voice.get("name") or args.voice_id
        if args.reference == "sample":
            sample = _pick_sample(voice, args.sample)
            audio = eleven.sample(args.voice_id, sample["sample_id"])
            ref_text = ""  # VoiceStudio transcribes the recording when it saves the voice
        else:
            audio = eleven.speak(args.voice_id, args.text, args.model)
            ref_text = args.text
        created = studio.create_voice(name, args.language, audio, "reference.mp3", ref_text)
        profile_id = created["id"]
        studio.attest(profile_id, args.consent)
        out(f"Saved the voice {name!r} in VoiceStudio (id {profile_id}).")

    if entries is not None:
        studio.import_dictionary(profile_id, entries)
        out(f"Loaded {len(entries)} pronunciation entries for this voice from "
            f"{stats['lexemes']} words ({stats['affixes']} affixes, {stats['as_written']} "
            f"phrases read as written and {stats['unaligned']} that did not fit were left out).")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog="ELEVENLABS_API_KEY holds your ElevenLabs key. OMNIVOICE_API_KEY, when set, "
               "is sent to VoiceStudio (needed only for a backend on another machine).")
    parser.add_argument("voice_id", nargs="?", help="the ElevenLabs voice id")
    parser.add_argument("--consent", choices=("own_voice", "speaker_permission"),
                        help="whose voice this is; required to save a voice")
    parser.add_argument("--name", help="name for the voice (default: its ElevenLabs name)")
    parser.add_argument("--language", default="ar", help="the voice's language (default: ar)")
    parser.add_argument("--reference", choices=("speech", "sample"), default="speech",
                        help="speech: a line spoken by the ElevenLabs voice (default); "
                             "sample: one of the recordings it was made from")
    parser.add_argument("--sample", type=int, default=1, help="which sample, from --list-samples")
    parser.add_argument("--list-samples", action="store_true", help="list the voice's samples and stop")
    parser.add_argument("--text", default=REFERENCE_LINE, help="the line the reference clip speaks")
    parser.add_argument("--model", default="eleven_multilingual_v2",
                        help="ElevenLabs model for the reference clip")
    parser.add_argument("--lexicon", type=Path,
                        help="PLS transliteration lexicon to load as this voice's dictionary")
    parser.add_argument("--respelling", choices=("arabic", "latin"), default="arabic",
                        help="how lexicon words are respelled (see palestinian_lexicon.py)")
    parser.add_argument("--profile-id",
                        help="load --lexicon into this existing VoiceStudio voice instead of saving a new one")
    parser.add_argument("--url", default=VOICESTUDIO_URL, help=f"VoiceStudio backend (default: {VOICESTUDIO_URL})")
    parser.add_argument("--elevenlabs-url", default=ELEVENLABS_URL, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.profile_id and not args.lexicon and not args.list_samples:
        parser.error("--profile-id needs --lexicon")
    try:
        return run(args)
    except VoiceImportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
