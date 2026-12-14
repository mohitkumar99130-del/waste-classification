import unittest

import numpy as np
import torch
from ultralytics.data.augment import LetterBox
from ultralytics.utils.ops import scale_boxes


class GeometryTest(unittest.TestCase):
    def test_detector_letterbox_inverse_on_portrait_and_landscape(self):
        for h, w in ((307, 173), (173, 307)):
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            frame[31:91, 18:78, 2] = 255
            padded = LetterBox(new_shape=(512, 512), auto=True, stride=32)(image=frame)
            y, x = np.where(padded[:, :, 2] > 200)
            box = torch.tensor(
                [[x.min(), y.min(), x.max() + 1, y.max() + 1]], dtype=torch.float32
            )
            display_box = scale_boxes(padded.shape[:2], box, frame.shape).numpy()
            np.testing.assert_allclose(display_box, [[18, 31, 78, 91]], atol=1)
