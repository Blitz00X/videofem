"""Real UI handlers and HTTP/FEM, with a DOM double (not a browser test)."""
import os
from pathlib import Path
import shutil
import subprocess
import threading
import unittest
from app import make_server


class UIIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('node'),'Optional Node.js UI smoke test')
    def test_ui_handlers_with_live_fem_api_and_exports(self):
        server=make_server(0)
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            result=subprocess.run(['node',str(Path(__file__).with_name('test_media.cjs'))],
                env={**os.environ,'VIDEOFEM_BASE_URL':f'http://127.0.0.1:{server.server_port}'},
                capture_output=True,text=True,timeout=30)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.assertIn('PASS: real UI handlers',result.stdout)
        finally:
            server.shutdown();server.server_close();thread.join()
