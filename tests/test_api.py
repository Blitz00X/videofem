import json
import threading
import unittest
from urllib.request import Request, urlopen
from urllib.error import HTTPError

from app import make_server
from test_fem import inputs


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = make_server(0)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f'http://127.0.0.1:{cls.server.server_port}'

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def post(self, data):
        req = Request(self.base+'/api/solve', data=data,headers={'Content-Type':'application/json'})
        try:
            with urlopen(req,timeout=20) as r:
                return r.status,json.load(r)
        except HTTPError as r:
            return r.code,json.load(r)

    def test_health(self):
        with urlopen(self.base+'/api/health') as r:
            self.assertEqual(json.load(r)['status'],'ok')

    def test_solve_real_http(self):
        code,r = self.post(json.dumps(inputs()).encode())
        self.assertEqual(code,200)
        self.assertAlmostEqual(r['max_displacement_m'],5e-7,places=14)

    def test_bad_json(self):
        self.assertEqual(self.post(b'{oops')[0],400)

    def test_bad_inputs(self):
        code,r = self.post(json.dumps(inputs(width=-1)).encode())
        self.assertEqual(code,422)
        self.assertIn('error',r)

    def test_static_and_traversal(self):
        with urlopen(self.base+'/') as r:
            self.assertIn('VideoFEM',r.read().decode())
        with self.assertRaises(HTTPError) as cm:
            urlopen(self.base+'/../fem.py')
        self.assertEqual(cm.exception.code,404)

    def test_cross_origin_request_rejected(self):
        req=Request(self.base+'/api/solve',data=b'{}',headers={'Origin':'https://example.org'})
        with self.assertRaises(HTTPError) as cm:
            urlopen(req)
        self.assertEqual(cm.exception.code,403)


if __name__=='__main__': unittest.main()
