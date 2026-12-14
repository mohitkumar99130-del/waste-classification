import asyncio,base64,json
from io import BytesIO
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from api import app, decode_image, DetectionRequest, detect_waste
from scene_lite import LiteSceneModel,no_visual_detail


class Verification(unittest.TestCase):
    def png(self,im):
        v=BytesIO();im.save(v,format='PNG')
        return base64.b64encode(v.getvalue()).decode()
    def test_rgba_hidden_pixels_have_no_visual_detail(self):
        im=Image.new("RGBA",(160,96),(160,190,25,0))
        ImageDraw.Draw(im).rectangle((10,10,80,85),fill=(20,240,90,0))
        x=decode_image("data:image/png;base64,"+self.png(im))
        self.assertEqual(np.count_nonzero(x),0)
        self.assertTrue(no_visual_detail(x))
    def test_blank_in_all_modes_without_inference(self):
        im=np.full((120,180,3),(100,50,240),np.uint8)
        with patch('api.engine.scene_lock',side_effect=AssertionError),patch('api.engine.detector_lock',side_effect=AssertionError):
            for mode in ('single','guided','objects'):
                v=detect_waste(DetectionRequest(image=self.png(Image.fromarray(im)),mode=mode))
                self.assertTrue(v['success'])
                self.assertFalse(v['mixed_waste'])
                self.assertEqual(v['mixed_status'], 'mixed_not_confirmed')
                self.assertEqual(v['quality'],'no_visual_detail')
                self.assertEqual(v['items'],[])
                self.assertIsNone(v['frame_estimate'])
    def test_colored_edge_not_blank(self):
        a=np.zeros((40,40,3),np.uint8); a[:]=(67,98,174); a[:20,20:]=(85,73,216)
        self.assertFalse(no_visual_detail(a))
    def test_partial_guided_crop_only_infers_one_side(self):
        solid=np.zeros((40,40,3),np.uint8); other=solid.copy();other[5:20,5:20]=235
        class Fake:
            def set_tensor(self,*_): pass
            def invoke(self): pass
            def get_tensor(self,*_): return np.zeros((1,1280),np.float32)
        s=LiteSceneModel.__new__(LiteSceneModel)
        s.mean=np.zeros(1280);s.scale=np.ones(1280);s.weights=np.zeros((1280,9));s.bias=np.r_[[4.] ,np.zeros(8)]
        s.group=np.repeat(np.arange(3),3);s.threshold=.63
        with patch.object(s,'_encoder',return_value=(Fake(),0,1)) as run:
            res=s.predict_frames([solid,other])
        run.assert_called_once_with(1);self.assertIsNone(res[0]);self.assertEqual(res[1]['category'],'Biodegradable')
    def test_http_body_limit_counts_chunks_and_preserves_cors(self):
        origin=b'https://waste-classification-two.vercel.app'
        async def req(length):
            h=[(b'origin',origin),(b'content-type',b'application/json')]
            if length is not None:h.append((b'content-length',length))
            events=iter([{'type':'http.request','body':b'a'*1_500_000,'more_body':True},
                         {'type':'http.request','body':b'a'*1_000_000,'more_body':False}])
            sent=[]
            async def send(v):sent.append(v)
            async def receive():return next(events,{'type':'http.disconnect'})
            scope=dict(type='http',asgi={'version':'3.0'},http_version='1.1',scheme='http',path='/detect',
                       query_string=b'',method='POST',headers=h,server=('localhost',8000),client=('127.0.0.1',9200))
            await app(scope,receive,send)
            return sent[0]['status'],dict(sent[0]['headers'])
        for length in (None,b'10',b'99999999'):
            status,headers=asyncio.run(req(length));self.assertEqual(status,413);self.assertEqual(headers[b'access-control-allow-origin'],origin)
        self.assertEqual(asyncio.run(req(b'-9'))[0],400)
    def test_health_is_unavailable_if_asset_dir_is_missing(self):
        from api import health
        with patch('api.ASSETS',Path('/__ecovision_missing_fixture__')):
            self.assertEqual(health().status_code,503)
