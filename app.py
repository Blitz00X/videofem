"""Loopback-only, dependency-light local application server."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import tempfile
import threading
from urllib.parse import urlsplit

from fem import solve
from scale.api_scale import estimate_scale_payload
from scale.measurement_graph import solve_measurement_graph_payload
from scale.video_pipeline import analyze_video, check_pipeline_capabilities
from recon.upload_store import JobStore, StoreError, MAX_FRAME_BYTES

RECON_STORE = JobStore(os.environ.get('VIDEOFEM_RECON_DIR')
                       or Path(tempfile.gettempdir()) / 'videofem-recon-jobs')
RECON_JOB_RE = re.compile(r'^/api/recon/jobs/([0-9a-f]{16})(?:/(frames/[^/]+|meta|finalize))?$')
RECON_WORKER = os.environ.get('VIDEOFEM_RECON_WORKER') == '1'
RECON_FILES = {'building.ply': ('out/building.ply', 'application/octet-stream'),
               'preview_top.png': ('out/preview_top.png', 'image/png'),
               'preview_3d.png': ('out/preview_3d.png', 'image/png'),
               'result.json': ('out/result.json', 'application/json; charset=utf-8')}


def _read_json(path):
    try:
        return json.loads(Path(path).read_text('utf-8'))
    except (OSError, ValueError):
        return None


def recon_status(job):
    status = RECON_STORE.job_status(job)
    jdir = RECON_STORE.job_dir(job)
    progress = _read_json(jdir / 'progress.json')
    if progress is None and status.get('finalized'):
        progress = {'state': 'queued' if RECON_WORKER else 'not_processed',
                    'message': 'Sırada bekliyor' if RECON_WORKER else 'Bu sunucuda işleme kapalı'}
    status['progress'] = progress
    result = _read_json(jdir / 'out' / 'result.json')
    if result is not None:
        status['result'] = result
    status['worker'] = RECON_WORKER
    return status


RECON_STATUS = {'InvalidJobId':400,'InvalidFrameName':400,'InvalidMeta':400,'InvalidFrameData':422,
                'FrameTooLarge':413,'TooManyFrames':409,'JobNotFound':404,'EmptyJob':409}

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
        self.send_header('Access-Control-Allow-Methods','GET, POST, PUT, OPTIONS')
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

    def recon_error(self, exc):
        return self.json_response(RECON_STATUS.get(type(exc).__name__, 400), exc.to_dict())

    def read_body(self, limit):
        try:
            size = int(self.headers.get('Content-Length','0'))
        except ValueError:
            return None, self.json_response(400,{'error':'invalid_length','message':'Geçersiz boyut.'})
        if not 0 <= size <= limit:
            return None, self.json_response(413,{'error':'body_too_large','message':f'Gövde en fazla {limit} bayt.'})
        return self.rfile.read(size), None

    def recon_post(self, path):
        if path == '/api/recon/jobs':
            raw, err = self.read_body(65536)
            if err is not None:
                return err
            try:
                data = json.loads(raw or b'{}')
                return self.json_response(201, RECON_STORE.create_job((data or {}).get('meta')))
            except ValueError:
                return self.json_response(400,{'error':'invalid_meta','message':'Geçerli JSON gerekli.'})
            except StoreError as exc:
                return self.recon_error(exc)
        m = RECON_JOB_RE.match(path)
        if not m or m.group(2) not in ('meta','finalize'):
            return self.json_response(404,{'error':'not_found','message':'Bulunamadı.'})
        job = m.group(1)
        raw, err = self.read_body(262144)
        if err is not None:
            return err
        try:
            if m.group(2) == 'meta':
                data = json.loads(raw or b'{}')
                return self.json_response(200, RECON_STORE.set_meta(job, data.get('meta', data)))
            result = RECON_STORE.finalize(job)
            result['queued'] = RECON_WORKER
            return self.json_response(200, result)
        except ValueError:
            return self.json_response(400,{'error':'invalid_meta','message':'Geçerli JSON gerekli.'})
        except StoreError as exc:
            return self.recon_error(exc)

    def do_PUT(self):
        path = urlsplit(self.path).path
        m = RECON_JOB_RE.match(path)
        if not m or not (m.group(2) or '').startswith('frames/'):
            return self.json_response(404,{'error':'not_found','message':'Bulunamadı.'})
        raw, err = self.read_body(MAX_FRAME_BYTES)
        if err is not None:
            return err
        try:
            return self.json_response(200, RECON_STORE.put_frame(m.group(1), m.group(2)[7:], raw))
        except StoreError as exc:
            return self.recon_error(exc)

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
        fm = re.match(r'^/api/recon/jobs/([0-9a-f]{16})/files/([a-z_0-9]+\.(?:ply|png|json))$', path)
        if fm:
            spec = RECON_FILES.get(fm.group(2))
            try:
                fpath = RECON_STORE.job_dir(fm.group(1)) / spec[0] if spec else None
            except StoreError as exc:
                return self.recon_error(exc)
            if fpath is None or not fpath.is_file():
                return self.json_response(404,{'error':'not_found','message':'Dosya yok.'})
            return self.send_bytes(200, fpath.read_bytes(), spec[1])
        m = RECON_JOB_RE.match(path)
        if m and m.group(2) is None:
            try:
                return self.json_response(200, recon_status(m.group(1)))
            except StoreError as exc:
                return self.recon_error(exc)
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
        if path.startswith('/api/recon/'):
            return self.recon_post(path)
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


def make_server(port=8000, host='127.0.0.1'):
    return ThreadingHTTPServer((host,port),Handler)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='VideoFEM yerel MVP')
    parser.add_argument('--port',type=int,default=8000)
    parser.add_argument('--host',default='127.0.0.1',
                        help='Dinlenecek adres (konteynerde 0.0.0.0; önünde ters vekil olmalı).')
    args = parser.parse_args()
    if RECON_WORKER:
        from recon.worker import start_worker_thread
        skip = [x for x in os.environ.get('VIDEOFEM_RECON_SKIP', '').split(',') if x.strip()]
        start_worker_thread(RECON_STORE.root, skip=skip)
    with make_server(args.port, args.host) as server:
        print(f'VideoFEM: http://127.0.0.1:{server.server_port}',flush=True)
        print('Kapatmak için Ctrl+C. Video dosyaları tarayıcıda kalır.',flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
