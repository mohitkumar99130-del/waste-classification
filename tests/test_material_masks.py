import unittest
import base64

import cv2
import numpy as np
import torch
from experiments.material_masks.model import MaskDetector
from experiments.material_masks.train import material


class ColorModel(torch.nn.Module):
    def forward(self, x):
        return x * 15


class MaskEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.detector = MaskDetector.__new__(MaskDetector)
        self.detector.model = ColorModel()
        self.detector.edge = 80

    def test_touching_materials_preserve_both_supports(self):
        frame = np.zeros((40, 80, 3), np.uint8)
        frame[:, :40, 1] = 255
        frame[:, 40:, 2] = 255
        result = self.detector.predict(frame)
        self.assertTrue(result["mixed_waste"])
        encoded = base64.b64decode(result["evidence_png"])
        mask = cv2.imdecode(np.frombuffer(encoded, np.uint8), 0)
        np.testing.assert_array_equal(mask[:, :40], 1)
        np.testing.assert_array_equal(mask[:, 40:], 2)

    def test_unsupported_speck_does_not_confirm_mixing(self):
        frame = np.zeros((40, 80, 3), np.uint8)
        frame[:, :, 1] = 255
        frame[0, 0] = [0, 0, 255]
        result = self.detector.predict(frame)
        self.assertFalse(result["mixed_waste"])
        self.assertEqual(len(result["items"]), 1)

    def test_annotation_palette(self):
        pixels = np.uint8([[[0, 0, 0], [112, 224, 131], [94, 53, 255]]])
        np.testing.assert_array_equal(material(pixels), [[0, 1, 2]])
