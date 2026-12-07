"""Exercise the speech adapters with a local WAV and mocked provider replies."""
import io
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

from studio_speech import DEFAULTS, SpeechServices, SILICONFLOW


class SpeechTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.services = SpeechServices(self.root/"settings.json", lambda: "shared-test")
        keyring = patch("studio_speech.keyring.get_password", return_value=None)
        keyring.start()
        self.addCleanup(keyring.stop)
        self.wav = self.root/"sample.wav"
        with wave.open(str(self.wav), "wb") as file:
            file.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            file.writeframes(b"\x00\x00" * 3200)

    @patch("studio_speech.requests.post")
    def test_asr_llm_and_tts_requests(self, post):
        asr = Mock(status_code=200, **{"json.return_value": {"text": "你好"}})
        llm = Mock(status_code=200, **{"json.return_value": {"choices": [{"message": {"content": "你好，歡迎。"}}]}})
        tts = Mock(status_code=200, content=self.wav.read_bytes())

        def respond(url, **params):
            self.assertEqual(params["headers"]["Authorization"], "Bearer shared-test")
            self.assertFalse(params["allow_redirects"])
            if url == SILICONFLOW+"/audio/transcriptions":
                name, audio, mime = params["files"]["file"]
                self.assertEqual((name, mime), ("recording.wav", "audio/wav"))
                with wave.open(io.BytesIO(audio.read()), "rb") as uploaded:
                    self.assertEqual(uploaded.getframerate(), 16000)
                return asr
            if url == SILICONFLOW+"/chat/completions":
                self.assertEqual(params["json"]["messages"][-1]["content"], "你好")
                return llm
            self.assertEqual(url, SILICONFLOW+"/audio/speech")
            self.assertEqual(params["json"]["input"], "你好，歡迎。")
            self.assertEqual(params["json"]["response_format"], "wav")
            return tts

        self.use_openai_tts(SILICONFLOW)
        post.side_effect = respond
        prompt = self.services.transcribe(self.wav)
        answer = self.services.complete(prompt)
        self.assertEqual(self.services.synthesize(answer).read(), self.wav.read_bytes())

    @patch("studio_speech.requests.post")
    def test_custom_service_does_not_receive_shared_key(self, post):
        self.use_openai_tts("http://127.0.0.1:8001/v1")
        post.return_value = Mock(status_code=401)
        with self.assertRaisesRegex(ConnectionError, "TTS.*401"):
            self.services.synthesize("你好")
        self.assertEqual(post.call_args.kwargs["headers"], {})


    @patch("studio_speech.requests.post")
    def test_llm_stream_emits_deltas_as_received(self, post):
        streamed = Mock(status_code=200, headers={"Content-Type": "text/event-stream"})
        streamed.__enter__ = Mock(return_value=streamed)
        streamed.__exit__ = Mock(return_value=False)
        streamed.iter_lines.return_value = iter([
            'data: {"choices":[{"delta":{"role":"assistant"}}]}',
            'data: {"choices":[{"delta":{"content":"第一句。"}}]}',
            'data: {"choices":[{"delta":{"content":"第二句。"}}]}',
            'data: [DONE]'
        ])
        post.return_value = streamed
        answer = self.services.stream_answer("測試")
        self.assertEqual(next(answer), "第一句。")
        self.assertEqual(list(answer), ["第二句。"])
        self.assertTrue(post.call_args.kwargs["json"]["stream"])
        self.assertTrue(post.call_args.kwargs["stream"])

    def use_openai_tts(self, base):
        body = {stage: {**values} for stage, values in DEFAULTS.items()}
        body["tts"].update(provider="openai", base=base, model="test-model", voice="test-voice")
        self.services.configure(body)

    @patch("studio_speech.edge_tts.Communicate")
    def test_edge_tts_uses_saved_voice(self, communicate):
        async def stream():
            yield {"type": "WordBoundary", "text": "你好"}
            yield {"type": "audio", "data": b"sample audio"}

        communicate.return_value.stream = stream
        self.assertEqual(self.services.synthesize("你好").read(), b"sample audio")
        self.assertEqual(communicate.call_args.args, ("你好", "zh-HK-HiuMaanNeural"))


if __name__ == "__main__":
    unittest.main()
