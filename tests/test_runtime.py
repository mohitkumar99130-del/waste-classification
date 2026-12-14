import asyncio
import base64
import json
from types import SimpleNamespace
from io import BytesIO
import unittest
from unittest.mock import patch
from fastapi import HTTPException
from PIL import Image
from api import DetectionRequest, decode_image, detect_waste, safe_validation_error
from decision import BIO, NONBIO, object_results, scene_estimate


class RuntimeTest(unittest.TestCase):
    def image(self,w=96,h=64,fmt="JPEG"):
        data = BytesIO()
        Image.new('RGB',(w,h),'white').save(data,format=fmt)
        return base64.b64encode(data.getvalue()).decode()

    def test_jpeg_and_png(self):
        for fmt in ("JPEG","PNG"):
            x=decode_image(self.image(fmt=fmt))
            self.assertEqual(x.shape,(64,96,3))

    def test_oriented_webp_has_display_coordinates_and_bgr_pixels(self):
        data = BytesIO()
        photo = Image.new("RGB", (80, 40), "red")
        photo.paste("blue", (0, 0, 40, 40))
        exif = Image.Exif()
        exif[274] = 6
        photo.save(data, format="WEBP", lossless=True, exif=exif)
        frame = decode_image(base64.b64encode(data.getvalue()).decode())
        self.assertEqual(frame.shape, (80, 40, 3))
        self.assertEqual(frame[10, 10].tolist(), [255, 0, 0])
        self.assertEqual(frame[60, 10].tolist(), [0, 0, 255])

    def test_invalid_or_oversize(self):
        for payload in ("####",self.image(w=1921),self.image(w=12),self.image(fmt="GIF")):
            with self.assertRaises(HTTPException) as cm:decode_image(payload)
            self.assertEqual(cm.exception.status_code,400)

    def test_declared_media_type_must_match(self):
        with self.assertRaises(HTTPException) as cm:
            decode_image("data:image/jpeg;base64," + self.image(fmt="PNG"))
        self.assertEqual(cm.exception.status_code, 400)
        self.assertEqual(decode_image("data:image/png;base64," + self.image(fmt="PNG")).shape, (64,96,3))

    def test_validation_never_echoes_input(self):
        e = SimpleNamespace(errors=lambda: [{"loc": ("body", "image"), "type": "string_too_short", "input": "private-image"}])
        r = asyncio.run(safe_validation_error(None, e))
        self.assertEqual(r.status_code, 422)
        self.assertEqual(json.loads(r.body), {"detail": [{"loc": ["body", "image"], "type": "string_too_short"}]})

    def test_scene_abstains_on_weak_or_unknown(self):
        self.assertIsNone(scene_estimate([.51,.39,.10],.63))
        self.assertIsNone(scene_estimate([.05,.15,.80],.63))
        self.assertIsNone(scene_estimate([float("nan"),0,0],.63))
        self.assertEqual(scene_estimate([.71,.21,.08],.63)["category"],BIO)

    def test_mixed_requires_two_distinct_locations(self):
        overlap=[[1,1,45,45,.8,0],[2,2,41,41,.79,1],[50,2,64,16,.4,2]]
        only=object_results(overlap,64,64,(.15,.15,.2))
        self.assertFalse(only["mixed_waste"])
        self.assertEqual(len(only["items"]),2)
        separated=[[1,1,23,25,.8,0],[30,2,55,30,.79,1]]
        grouped=object_results(separated,64,64,(.15,.15,.2))
        self.assertTrue(grouped["mixed_waste"])
        self.assertEqual([x["category"] for x in grouped["items"]],[BIO,NONBIO])

    def test_minimum_size_finite_class_and_threshold(self):
        rows=[[1,1,3,4,.9,0],[5,5,60,40,.1,0],[1,1,44,44,.9,1.9],[1,1,44,44,float("inf"),2],[0,0,20,30,.5,1]]
        r=object_results(rows,64,64,(.15,.15,.2))
        self.assertEqual([x["category"] for x in r["items"]],[NONBIO])

    def test_api_routes_modes_and_never_reports_image_on_error(self):
        with patch("api.engine.run", return_value={"success": True}) as run:
            detect_waste(DetectionRequest(image=self.image(),mode="single"))
        self.assertEqual(run.call_args.args[1],"single")
        with patch("api.engine.run", side_effect=RuntimeError("internal file contents")), self.assertLogs("api",level="ERROR"), self.assertRaises(HTTPException) as cm:
            detect_waste(DetectionRequest(image=self.image()))
        self.assertEqual(cm.exception.status_code,503)
        self.assertNotIn("internal",cm.exception.detail)
