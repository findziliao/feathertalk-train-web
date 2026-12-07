"""Independent OpenAI-compatible speech adapters and local connection settings."""
import asyncio
import io
import json
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

import edge_tts
import keyring
import requests

from guide_data import ffmpeg
from studio_build import save

SILICONFLOW = "https://api.siliconflow.cn/v1"
KEY_SERVICE = "FeatherTalk Studio"
DEFAULTS = {
    "asr": {"base": SILICONFLOW, "model": "XingChenAGI/XingChenASR-V3.2-Ultra", "language": ""},
    "llm": {"base": SILICONFLOW, "model": "Qwen/Qwen2.5-14B-Instruct",
            "instruction": "請用與使用者相同的語言簡潔回答。答案會直接朗讀，請用純文字。"},
    "tts": {"provider": "edge-direct", "base": "", "model": "", "voice": "zh-HK-HiuMaanNeural"},
}
ENDPOINT = {"asr": "/audio/transcriptions", "llm": "/chat/completions", "tts": "/audio/speech"}


class SpeechServices:
    def __init__(self, config, shared_key):
        self.path = config
        self.shared_key = shared_key

    def config(self):
        if not self.path.is_file():
            return DEFAULTS
        data = json.loads(self.path.read_text("utf-8"))
        if "tts" in data and "provider" not in data["tts"]:
            data["tts"]["provider"] = "openai"
        return {stage: {**default, **data.get(stage, {})} for stage, default in DEFAULTS.items()}

    def credential(self, stage, base):
        dedicated = keyring.get_password(KEY_SERVICE, stage.upper())
        if dedicated:
            return dedicated
        # Only send the existing video/image key to the official SiliconFlow API.
        if urlsplit(base).netloc.lower() == "api.siliconflow.cn" and urlsplit(base).scheme == "https":
            return self.shared_key()
        return None

    def describe(self):
        config = self.config()
        return {stage: {**values, "hasDedicatedKey": bool(keyring.get_password(KEY_SERVICE, stage.upper()))}
                for stage, values in config.items()}

    def configure(self, body):
        previous = self.config()
        config = {}
        for stage, defaults in DEFAULTS.items():
            entry = body[stage]
            values = {name: entry.get(name, "").strip() for name in defaults}
            base = values["base"] = values["base"].rstrip("/")
            if stage == "tts":
                if values["provider"] not in ("edge-direct", "openai") or not values["voice"]:
                    raise ValueError("請選擇 TTS 服務並填寫音色")
                if values["provider"] == "edge-direct":
                    config[stage] = {**values, "base": "", "model": ""}
                    continue
            url = urlsplit(base)
            if url.scheme not in ("https", "http") or not url.hostname or url.username or url.password or url.query or url.fragment:
                raise ValueError(f"{stage.upper()} Base URL 格式無效")
            if not values["model"] or (stage == "tts" and not values["voice"]):
                raise ValueError(f"請填寫 {stage.upper()} 模型與必填欄位")
            config[stage] = values
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for stage, entry in body.items():
            if stage not in config:
                continue
            credential = entry.get("apiKey", "").strip()
            if stage == "tts" and config[stage]["provider"] == "edge-direct":
                credential = ""
            if credential:
                keyring.set_password(KEY_SERVICE, stage.upper(), credential)
            elif (entry.get("clearKey") or previous[stage]["base"] != config[stage]["base"]) and keyring.get_password(KEY_SERVICE, stage.upper()):
                keyring.delete_password(KEY_SERVICE, stage.upper())
        save(self.path, config)
        return self.describe()

    def post(self, stage, values, **kwargs):
        base = values["base"]
        credential = self.credential(stage, base)
        headers = {"Authorization": "Bearer " + credential} if credential else {}
        try:
            response = requests.post(base+ENDPOINT[stage], headers=headers, timeout=(10, 120),
                                     allow_redirects=False, **kwargs)
        except requests.RequestException as error:
            raise ConnectionError(f"{stage.upper()} 連線失敗或逾時，請檢查 API 網址。") from error
        if not 200 <= response.status_code < 300:
            response.close()
            raise ConnectionError(f"{stage.upper()} 回傳 HTTP {response.status_code}，請檢查模型與 API Key。")
        return response

    def transcribe(self, path):
        values = self.config()["asr"]
        with tempfile.TemporaryDirectory(prefix="ft-asr-") as tmp:
            wav = Path(tmp)/"recording.wav"
            ffmpeg("-i", path, "-t", "30", "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", wav)
            fields = {"model": values["model"]}
            if values["language"]:
                fields["language"] = values["language"]
            with wav.open("rb") as audio:
                response = self.post("asr", values, data=fields, files={"file": ("recording.wav", audio, "audio/wav")})
        try:
            text = response.json()["text"].strip()
        except (ValueError, KeyError, AttributeError, TypeError):
            raise ConnectionError("ASR 回應缺少可辨識的文字。") from None
        if not text:
            raise ValueError("沒有辨識到語音，請再錄一次。")
        return text

    def chat_body(self, prompt, stream):
        values = self.config()["llm"]
        messages = [{"role": "user", "content": prompt}]
        if values["instruction"]:
            messages.insert(0, {"role": "system", "content": values["instruction"]})
        return values, {"model": values["model"], "messages": messages, "max_tokens": 350, "stream": stream}

    def complete(self, prompt):
        values, body = self.chat_body(prompt, False)
        answer = self.post("llm", values, json=body)
        try:
            text = answer.json()["choices"][0]["message"]["content"].strip()
        except (ValueError, KeyError, IndexError, AttributeError, TypeError):
            raise ConnectionError("LLM 回應缺少可播報的文字。") from None
        if not text:
            raise ConnectionError("LLM 回傳了空白答案。")
        return text

    def stream_answer(self, prompt):
        values, body = self.chat_body(prompt, True)
        try:
            with self.post("llm", values, json=body, stream=True) as response:
                if "application/json" in response.headers.get("Content-Type", ""):
                    yield response.json()["choices"][0]["message"]["content"]
                    return
                response.encoding = "utf-8"
                for line in response.iter_lines(chunk_size=1, decode_unicode=True):
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    choices = json.loads(data).get("choices") or []
                    text = choices[0].get("delta", {}).get("content") if choices else None
                    if isinstance(text, str) and text:
                        yield text
        except requests.RequestException as error:
            raise ConnectionError("LLM 串流中斷或逾時。") from error
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise ConnectionError("LLM 回傳的串流格式無法讀取。") from error

    def synthesize(self, text):
        values = self.config()["tts"]
        if values["provider"] == "edge-direct":
            async def synthesize_edge():
                output = bytearray()
                stream = edge_tts.Communicate(text, values["voice"], connect_timeout=8, receive_timeout=15)
                async for chunk in stream.stream():
                    if chunk["type"] == "audio":
                        output.extend(chunk["data"])
                return output

            try:
                content = asyncio.run(synthesize_edge())
            except Exception as error:
                raise ConnectionError("Edge TTS 無法合成音訊，請檢查網路及音色名稱。") from error
        else:
            audio = self.post("tts", values, json={"model": values["model"], "voice": values["voice"],
                                                   "input": text, "response_format": "wav"})
            content = audio.content
        if not content or len(content) > 24 * 1024 ** 2:
            raise ConnectionError("TTS 音訊為空或超過 24 MiB。")
        return io.BytesIO(content)
