"""HTTP katmanı: /api/recon/jobs uç noktaları (app.py + recon.upload_store)."""
import io
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

import numpy as np


def _jpeg() -> bytes:
    import cv2
    ok, buf = cv2.imencode('.jpg', np.full((32, 48, 3), 128, np.uint8))
    assert ok
    return buf.tobytes()


class ReconApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        os.environ['VIDEOFEM_RECON_DIR'] = cls.tmp.name
        import importlib
        import app
        importlib.reload(app)
        cls.server = app.make_server(0)
        cls.base = f'http://127.0.0.1:{cls.server.server_port}'
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.tmp.cleanup()

    def call(self, method, path, body=None, ctype='application/json'):
        data = json.dumps(body).encode() if isinstance(body, dict) else body
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={'Content-Type': ctype} if data is not None else {})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_full_flow(self):
        st, job = self.call('POST', '/api/recon/jobs', {'meta': {}})
        self.assertEqual(st, 201, job)
        jid = job['job_id']
        st, res = self.call('PUT', f'/api/recon/jobs/{jid}/frames/000001.jpg', _jpeg(), 'image/jpeg')
        self.assertEqual(st, 200, res)
        st, res = self.call('GET', f'/api/recon/jobs/{jid}')
        self.assertEqual(st, 200)
        self.assertEqual(res['frame_count'], 1)
        st, res = self.call('POST', f'/api/recon/jobs/{jid}/finalize', {})
        self.assertEqual(st, 200, res)
        self.assertEqual(res['frame_count'], 1)

    def test_rejects_bad_names_and_ids(self):
        st, job = self.call('POST', '/api/recon/jobs', {'meta': {}})
        jid = job['job_id']
        st, _ = self.call('PUT', f'/api/recon/jobs/{jid}/frames/..%2Fx.jpg', _jpeg(), 'image/jpeg')
        self.assertEqual(st, 400)
        st, _ = self.call('PUT', f'/api/recon/jobs/{jid}/frames/000001.jpg', b'not a jpeg', 'image/jpeg')
        self.assertEqual(st, 422)
        st, _ = self.call('GET', '/api/recon/jobs/0123456789abcdef')
        self.assertEqual(st, 404)
        st, _ = self.call('GET', '/api/recon/jobs/../../etc')
        self.assertEqual(st, 404)


if __name__ == '__main__':
    unittest.main()
