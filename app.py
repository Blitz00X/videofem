"""Loopback-only, dependency-light local application server."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
from urllib.parse import urlsplit

from fem import solve
from scale.api_scale import estimate_scale_payload
from scale.measurement_graph import solve_measurement_graph_payload
from scale.video_pipeline import analyze_video, check_pipeline_capabilities

ROOT = Path(__file__).resolve().parent / 'web'
SOLVE_LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def send_bytes(self, status, body, content_type):
        self.send_response(status)
        self.send_header('Content-Type',content_type)
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.send_header('Access-Control-Allow-Origin','*')
        self.send_header('Access-Control-Allow-Methods','GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers','Content-Type, X-Filename')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('Content-Security-Policy',
                         "default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; "
                         "style-src 'self'; script-src 'self'; connect-src 'self'; object-src 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_bytes(204, b'', 'text/plain; charset=utf-8')

    def json_response(self,status,data):
        self.send_bytes(status,json.dumps(data,ensure_ascii=False,allow_nan=False).encode(),
                        'application/json; charset=utf-8')

    def allowed(self):
        allowed_hosts = {f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'}
        return True  # public demo copy

    def do_GET(self):
        if not self.allowed():
            return self.json_response(403,{'error':'Yerel adres gerekli.'})
        path = urlsplit(self.path).path
        if path == '/api/health':
            return self.json_response(200,{'status':'ok','version':'0.1.0'})
        if path == '/api/scale/video/capabilities':
            return self.json_response(200, check_pipeline_capabilities())
        files = {'/':('index.html','text/html'),'/app.js':('app.js','text/javascript'),
                 '/style.css':('style.css','text/css')}
        if path not in files:
            return self.json_response(404,{'error':'Bulunamadı.'})
        name,kind = files[path]
        self.send_bytes(200,(ROOT/name).read_bytes(),kind+'; charset=utf-8')

    def do_POST(self):
        origin = self.headers.get('Origin')
        if not self.allowed():
            return self.json_response(403,{'error':'Farklı kaynaktan istek reddedildi.'})
        path = urlsplit(self.path).path
        if path not in ('/api/solve','/api/scale/estimate','/api/scale/graph/solve','/api/scale/video/analyze'):
            return self.json_response(404,{'error':'Bulunamadı.'})
        if path == '/api/scale/video/analyze':
            max_video = 104857600  # 100 MB
            try:
                size = int(self.headers.get('Content-Length','0'))
            except ValueError:
                return self.json_response(400,{'error':'Geçersiz video boyutu.'})
            if not 0 < size <= max_video:
                return self.json_response(413,{'error':f'Video boyutu 1–{max_video} bayt olmalı.'})
            raw = self.rfile.read(size)
            ctype = (self.headers.get('Content-Type') or '').lower()
            fname = (self.headers.get('X-Filename') or '').lower()
            ext = '.mp4' if ('mp4' in ctype or fname.endswith('.mp4')) else ('.mov' if fname.endswith('.mov') else '.webm')
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
                    tf.write(raw)
                    tmp_path = tf.name
                result = analyze_video(tmp_path)
                return self.json_response(200, result)
            except RuntimeError as exc:
                return self.json_response(503, {'error': str(exc), 'capabilities': check_pipeline_capabilities()})
            except ValueError as exc:
                return self.json_response(422, {'error': str(exc)})
            except Exception as exc:
                return self.json_response(500, {'error': f'Video analizi tamamlanamadı: {exc}'})
            finally:
                if tmp_path:
                    try:
                        Path(tmp_path).unlink(missing_ok=True)
                    except OSError:
                        pass
        max_size = 524288 if path in ('/api/scale/estimate','/api/scale/graph/solve') else 65536
        try:
            size = int(self.headers.get('Content-Length','0'))
        except ValueError:
            return self.json_response(400,{'error':'Geçersiz istek boyutu.'})
        if not 0 < size <= max_size:
            return self.json_response(413,{'error':f'İstek 1–{max_size} bayt olmalı.'})
        try:
            data = json.loads(self.rfile.read(size))
        except (ValueError,UnicodeError):
            return self.json_response(400,{'error':'Geçerli JSON gerekli.'})
        if path == '/api/scale/estimate':
            try:
                result = estimate_scale_payload(data)
            except ValueError as exc:
                return self.json_response(422,{'error':str(exc)})
            except Exception:
                return self.json_response(500,{'error':'Ölçek hesabı tamamlanamadı; girdileri kontrol edin.'})
            return self.json_response(200,result)
        if path == '/api/scale/graph/solve':
            try:
                result = solve_measurement_graph_payload(data)
            except ValueError as exc:
                return self.json_response(422,{'error':str(exc)})
            except Exception:
                return self.json_response(500,{'error':'Denklem ağı çözülemedi; girdileri kontrol edin.'})
            return self.json_response(200,result)
        if not SOLVE_LOCK.acquire(blocking=False):
            return self.json_response(429,{'error':'Bir analiz zaten çalışıyor; tamamlanmasını bekleyin.'})
        try:
            try:
                result = solve(data)
            except ValueError as exc:
                return self.json_response(422,{'error':str(exc)})
            except Exception:
                return self.json_response(500,{'error':'Hesap tamamlanamadı; terminali ve girdileri kontrol edin.'})
            self.json_response(200,result)
        finally:
            SOLVE_LOCK.release()


def make_server(port=8000):
    return ThreadingHTTPServer(('127.0.0.1',port),Handler)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='VideoFEM yerel MVP')
    parser.add_argument('--port',type=int,default=8000)
    args = parser.parse_args()
    with make_server(args.port) as server:
        print(f'VideoFEM: http://127.0.0.1:{server.server_port}',flush=True)
        print('Kapatmak için Ctrl+C. Video dosyaları tarayıcıda kalır.',flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
