"""Exercise billable job recovery without submitting a remote task."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import requests

from studio_build import fetch, regenerate_clip


class GenerationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root/"photo.jpg").write_bytes(cv2.imencode(".jpg", np.zeros((10,10,3), np.uint8))[1].tobytes())
        self.config = {"language": "粵語", "photo": "photo.jpg"}
        env = patch.dict(os.environ, SILICONFLOW_API_KEY="test")
        env.start()
        self.addCleanup(env.stop)

    def test_resume_download_without_new_submission(self):
        submitted = Mock(status_code=200)
        submitted.json.return_value = {"requestId": "saved-job"}
        done = Mock(status_code=200)
        done.json.return_value = {"status": "Succeed", "results": {"videos": [{"url": "https://example.test/a"}]}}
        with patch("studio_build.requests.post", side_effect=[submitted, requests.Timeout()]) as post:
            with self.assertRaises(requests.Timeout):
                fetch(self.root, self.config, 1)
            body = post.call_args_list[0].kwargs["json"]
            self.assertEqual(body["model"], "MiniMaxAI/MiniMax-H3")
            self.assertEqual(body["images"][0]["role"], "first_frame")
        self.assertEqual(json.loads((self.root/"generation-1.json").read_text("utf-8"))["requestId"], "saved-job")
        with patch("studio_build.requests.post", return_value=done) as post, patch("studio_build.requests.get") as get:
            get.return_value.__enter__.return_value.iter_content.return_value = [b"video"]
            self.assertEqual(fetch(self.root, self.config, 1).read_bytes(), b"video")
            fetch(self.root, self.config, 1)
            self.assertEqual(post.call_count, 1)
            self.assertTrue(post.call_args.args[0].endswith("/status"))

    def test_unknown_submission_stops_before_second_charge(self):
        with patch("studio_build.requests.post", side_effect=requests.Timeout()) as post:
            with self.assertRaises(requests.Timeout):
                fetch(self.root, self.config, 1)
            with self.assertRaisesRegex(ValueError, "待確認"):
                fetch(self.root, self.config, 1)
            self.assertEqual(post.call_count, 1)


    def test_single_clip_failure_keeps_original_and_success_replaces_only_selected(self):
        (self.root/"project.json").write_text(json.dumps(self.config), "utf-8")
        first = self.root/"source-1.mp4"
        second = self.root/"source-2.mp4"
        first.write_bytes(b"old first")
        second.write_bytes(b"keep second")

        with patch("studio_build.fetch", side_effect=requests.Timeout()):
            with self.assertRaises(requests.Timeout):
                regenerate_clip(self.root, 1)
        self.assertEqual(first.read_bytes(), b"old first")

        def download(project, config, index, *, destination):
            self.assertEqual(index, 1)
            self.assertEqual(first.read_bytes(), b"old first")
            replacement = destination/"source-1.mp4"
            replacement.write_bytes(b"new first")
            (destination/"generation-1.json").write_text('{"requestId":"replacement-job"}', "utf-8")
            return replacement

        with patch("studio_build.fetch", side_effect=download), patch("studio_build.gd.ffmpeg"):
            regenerate_clip(self.root, 1)
        self.assertEqual(first.read_bytes(), b"new first")
        self.assertEqual(second.read_bytes(), b"keep second")
        self.assertFalse((self.root/"replacement-1").exists())
        self.assertEqual(json.loads((self.root/"generation-1.json").read_text("utf-8"))["requestId"], "replacement-job")


if __name__ == "__main__":
    unittest.main()
