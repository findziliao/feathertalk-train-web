"""Local face-detail restoration for a finished FeatherTalk mouth frame."""

from functools import lru_cache

import cv2
import numpy as np

from guide_data import UPSTREAM, WORK
from detect_face import SCRFD
from face_utils import read_landmarks

FACE_TEMPLATE = np.float32([[192.98138, 239.94708], [318.90277, 240.1936],
                            [256.63416, 314.01935], [201.26117, 371.41043],
                            [313.08905, 371.15118]])


class GuideFaceDetail:
    def __init__(self, model_path, loop, *, directml=False):
        import onnxruntime as ort

        self.loop_start = loop["start"]
        self.loop_length = loop["end_inclusive"] - self.loop_start + 1
        options = ort.SessionOptions()
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.enable_mem_pattern = False
        options.intra_op_num_threads = 4
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"] if directml else ["CPUExecutionProvider"]
        if providers[0] not in ort.get_available_providers():
            raise RuntimeError(f"ONNX Runtime provider is unavailable: {providers[0]}")
        self.session = ort.InferenceSession(str(model_path), options, providers=providers)
        if self.session.get_providers()[0] != providers[0]:
            raise RuntimeError(f"ONNX Runtime failed to activate {providers[0]}")
        self.detector = SCRFD(str(UPSTREAM / "data_utils/scrfd_2.5g_kps.onnx"),
                              confThreshold=0.25, nmsThreshold=0.5)
        self.previous = None

    @lru_cache(maxsize=256)
    def _align_idle(self, resource_index):
        idle = WORK / "clip-00"
        image = cv2.imread(str(idle / f"full_body_img/{resource_index}.jpg"))
        _, keep, keypoints = self.detector.detect(image)
        if len(keep) == 0:
            raise ValueError(f"No face found in idle frame {resource_index}")
        matrix, _ = cv2.estimateAffinePartial2D(keypoints[keep[0]].astype(np.float32),
                                                FACE_TEMPLATE, method=cv2.LMEDS)
        if matrix is None:
            raise ValueError(f"Cannot align idle frame {resource_index}")
        points = read_landmarks(str(idle / f"landmarks/{resource_index}.lms"))
        center = matrix[:, :2] @ points[90:110].mean(axis=0) + matrix[:, 2]
        width = np.linalg.norm(matrix[:, :2] @ (points[96] - points[90]))
        y, x = np.ogrid[:512, :512]
        radius = ((x - center[0]) / (width * 0.67))**2 + ((y - center[1]) / (width * 0.47))**2
        mask = np.clip((1.0 - radius) * 2.6, 0, 1).astype(np.float32)
        sigma = max(2.0, np.linalg.norm(matrix[0, :2]) * 2.0)
        return matrix, cv2.invertAffineTransform(matrix), mask, sigma

    def __call__(self, frame, index, strength):
        resource = self.loop_start + index % self.loop_length
        matrix, inverse, mask, sigma = self._align_idle(resource)
        aligned = cv2.warpAffine(frame, matrix, (512, 512), borderMode=cv2.BORDER_REFLECT_101)
        rgb = np.ascontiguousarray(aligned[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
        output = self.session.run(["output"], {"input": rgb / 127.5 - 1})[0][0].transpose(1, 2, 0)
        restored = (output[..., ::-1] * 127.5 + 127.5).clip(0, 255)
        current = aligned.astype(np.float32)
        delta = restored - current
        detail = delta - cv2.GaussianBlur(delta, (0, 0), sigma)
        if self.previous is not None and self.previous[0] == index - 1:
            _, prior_image, prior_detail = self.previous
            still = (1.0 - np.abs(current - prior_image).mean(axis=2) / 9).clip(0, 1)[..., None] * 0.14
            detail = (detail + prior_detail * still) / (1 + still)
        self.previous = (index, current, detail)
        correction = detail * (mask * strength * 0.85)[..., None]
        correction = cv2.warpAffine(correction, inverse, (frame.shape[1], frame.shape[0]))
        return (frame + correction).clip(0, 255).astype(np.uint8)
