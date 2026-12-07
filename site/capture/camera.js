/**
 * Mobile rear-camera video scanner.
 *
 * Dependency-free browser ES module:
 *   - capability detection,
 *   - getUserMedia with rear-camera -> any-camera fallback,
 *   - MediaRecorder video capture,
 *   - sharp keyframe sampling (variance of Laplacian) for 3D reconstruction
 *     / photogrammetry style pipelines.
 *
 * Usage:
 *   import { CameraScanner } from './camera.js';
 *
 *   const scanner = new CameraScanner();
 *   const video = document.querySelector('video');
 *   await scanner.start(video);
 *   scanner.startRecording((frame) => console.log('keyframe', frame.t, frame.sharpness));
 *   // ...
 *   const result = await scanner.stopRecording();
 *   await scanner.stop();
 */

const MIME_CANDIDATES = [
  'video/webm;codecs=vp9',
  'video/webm;codecs=vp8',
  'video/webm',
  'video/mp4',
];

const DEFAULT_MAX_FRAMES = 36;
const DEFAULT_KEYFRAME_INTERVAL_MS = 700;
const DEFAULT_KEYFRAME_MAX_WIDTH = 960;
const DEFAULT_ANALYSIS_MAX_WIDTH = 320;
const DEFAULT_JPEG_QUALITY = 0.82;
const RECORDER_TIMESLICE_MS = 1000;
const VIDEO_METADATA_TIMEOUT_MS = 2000;

const MESSAGES = {
  insecureContext:
    'Kamera erişimi için güvenli bağlantı (HTTPS) gerekir. Siteyi mobilde https:// üzerinden açın; localhost yalnızca geliştirme içindir.',
  unsupported:
    'Bu tarayıcı kamera erişimini (getUserMedia) desteklemiyor. Lütfen güncel bir Safari veya Chrome kullanın.',
  permissionDenied:
    'Kamera izni verilmedi. Tarayıcı adres çubuğundaki izinlerden bu siteye kamera erişimine izin verip sayfayı yenileyin.',
  noCamera:
    'Kullanılabilir kamera bulunamadı. Cihazda kamera olduğundan emin olun.',
  cameraBusy:
    'Kamera başlatılamadı; başka bir uygulama kamerayı kullanıyor olabilir. Diğer kamera uygulamalarını kapatıp tekrar deneyin.',
  constraints:
    'İstenen kamera çözünürlüğü bu cihazda desteklenmiyor. Farklı bir çözünürlükle tekrar deneyin.',
  recorderUnsupported:
    'Bu tarayıcı video kaydını (MediaRecorder) desteklemiyor. Lütfen Safari veya Chrome tarayıcınızı güncelleyin.',
  noCameraStream:
    'Kamera başlatılmadı. Kayda başlamadan önce start() çağırın.',
  alreadyRecording:
    'Zaten etkin bir kayıt var. Yeni kayıt için önce stopRecording() çağırın.',
  noActiveRecording:
    'Etkin bir kayıt yok. Önce startRecording() çağırın.',
  invalidVideoElement:
    'Geçersiz video elementi. start() için bir <video> öğesi verin.',
  recordingFailed:
    'Video kaydı başlatılamadı. Lütfen tekrar deneyin.',
};

const PERMISSION_ERROR_NAMES = new Set([
  'NotAllowedError',
  'PermissionDeniedError',
  'SecurityError',
]);

const NO_FALLBACK_ERROR_NAMES = new Set([
  ...PERMISSION_ERROR_NAMES,
  'NotFoundError',
  'DevicesNotFoundError',
]);

/**
 * Detects browser/device capabilities relevant to camera scanning.
 * Resolves `hasWebXR` asynchronously via navigator.xr.
 *
 * @returns {Promise<{
 *   isMobile: boolean,
 *   isIOS: boolean,
 *   isAndroid: boolean,
 *   hasCamera: boolean,
 *   hasMediaRecorder: boolean,
 *   hasWebXR: boolean,
 *   hasGeolocation: boolean,
 *   hasDeviceOrientation: boolean,
 *   isSecureContext: boolean
 * }>}
 */
export async function detectCapabilities() {
  const nav = globalThis.navigator ?? {};
  const win = globalThis.window ?? {};
  const ua = typeof nav.userAgent === 'string' ? nav.userAgent : '';
  const platform = nav.userAgentData?.platform || nav.platform || '';
  const hasTouch = (nav.maxTouchPoints ?? 0) > 1;

  // iPadOS 13+ reports a desktop "MacIntel" platform, so touch support is
  // required to distinguish it from a real Mac.
  const isIOS = /iPad|iPhone|iPod/.test(ua) || (platform === 'MacIntel' && hasTouch);
  const isAndroid = /Android/i.test(ua);
  const isMobile = isIOS || isAndroid || (/Mobi|Tablet|Mobile/i.test(ua) && hasTouch);

  let hasWebXR = false;
  try {
    if (nav.xr && typeof nav.xr.isSessionSupported === 'function') {
      hasWebXR = await nav.xr.isSessionSupported('immersive-ar');
    }
  } catch {
    hasWebXR = false;
  }

  return {
    isMobile,
    isIOS,
    isAndroid,
    hasCamera: typeof nav.mediaDevices?.getUserMedia === 'function',
    hasMediaRecorder: typeof win.MediaRecorder === 'function',
    hasWebXR,
    hasGeolocation: 'geolocation' in nav,
    hasDeviceOrientation: 'DeviceOrientationEvent' in win,
    isSecureContext: Boolean(win.isSecureContext),
  };
}

/**
 * @typedef {Object} SharpKeyframe
 * @property {number} t Milliseconds since recording started.
 * @property {number} sharpness Variance of the Laplacian (higher = sharper).
 * @property {number} width Captured keyframe width in pixels.
 * @property {number} height Captured keyframe height in pixels.
 * @property {string} dataUrl JPEG data URL of the keyframe.
 */

/**
 * @typedef {Object} RecordingResult
 * @property {Blob} videoBlob Recorded video data.
 * @property {string} mimeType MIME type used by MediaRecorder.
 * @property {number} durationMs Recording duration in milliseconds.
 * @property {SharpKeyframe[]} keyframes Sharpest frames in chronological order.
 */

export class CameraScanner {
  /**
   * @param {Object} [config]
   * @param {number} [config.maxFrames=36] Maximum number of keyframes to keep.
   * @param {number} [config.keyframeIntervalMs=700] Keyframe sampling interval.
   * @param {number} [config.keyframeMaxWidth=960] Max width of captured keyframes.
   * @param {number} [config.analysisMaxWidth=320] Max width used for sharpness analysis.
   * @param {number} [config.jpegQuality=0.82] JPEG quality for keyframe data URLs.
   * @param {HTMLVideoElement} [config.video] Optional default video element.
   * @param {(frame: SharpKeyframe) => void} [config.onFrame] Optional default
   *   keyframe callback used when startRecording() gets no callback.
   */
  constructor(config = {}) {
    config = config ?? {};
    this.maxFrames = positiveInteger(config.maxFrames, DEFAULT_MAX_FRAMES);
    this.keyframeIntervalMs = positiveNumber(
      config.keyframeIntervalMs,
      DEFAULT_KEYFRAME_INTERVAL_MS,
    );
    this.keyframeMaxWidth = positiveInteger(
      config.keyframeMaxWidth,
      DEFAULT_KEYFRAME_MAX_WIDTH,
    );
    this.analysisMaxWidth = positiveInteger(
      config.analysisMaxWidth,
      DEFAULT_ANALYSIS_MAX_WIDTH,
    );
    this.jpegQuality = clamp(
      Number.isFinite(config.jpegQuality) ? config.jpegQuality : DEFAULT_JPEG_QUALITY,
      0.1,
      1,
    );

    this.stream = null;
    this.videoEl = null;
    this._configuredVideo = isVideoElement(config.video) ? config.video : null;
    this._defaultOnFrame = typeof config.onFrame === 'function' ? config.onFrame : null;

    this._recorder = null;
    this._recordingDone = null;
    this._resolveRecording = null;
    this._recordingStartedAt = null;
    this._chunks = [];
    this._keyframes = [];
    this._sampleTimer = null;
    this._onKeyframe = null;

    this._analysisCanvas = null;
    this._analysisCtx = null;
    this._captureCanvas = null;
    this._captureCtx = null;
  }

  /**
   * Opens the rear camera (with graceful fallback to any camera) and attaches
   * the stream to the given video element.
   *
   * @param {HTMLVideoElement} [videoEl] Target video element. May be omitted if
   *   a `video` element was supplied to the constructor; options may also be
   *   passed as the first argument in that case.
   * @param {{ facingMode?: string, width?: number, height?: number }} [options]
   * @returns {Promise<{
   *   width: number,
   *   height: number,
   *   track: MediaStreamTrack,
   *   capabilities: MediaTrackCapabilities | Object
   * }>}
   */
  async start(
    videoEl,
    options = { facingMode: 'environment', width: 1920, height: 1080 },
  ) {
    let targetVideo = videoEl;
    let startOptions = options;

    if (isVideoElement(targetVideo)) {
      this._configuredVideo = targetVideo;
    } else {
      if (targetVideo && typeof targetVideo === 'object') {
        startOptions = targetVideo;
      }
      targetVideo = this._configuredVideo;
    }

    if (!isVideoElement(targetVideo)) {
      throw new Error(MESSAGES.invalidVideoElement);
    }
    if (!startOptions || typeof startOptions !== 'object') {
      startOptions = {};
    }
    if (globalThis.window?.isSecureContext === false) {
      throw new Error(MESSAGES.insecureContext);
    }

    const mediaDevices = globalThis.navigator?.mediaDevices;
    if (typeof mediaDevices?.getUserMedia !== 'function') {
      throw new Error(MESSAGES.unsupported);
    }

    const facingMode = startOptions.facingMode ?? 'environment';
    const width = startOptions.width ?? 1920;
    const height = startOptions.height ?? 1080;

    // Release a previous stream/recording before opening a new camera.
    await this.stop();

    const constraintAttempts = [
      {
        audio: false,
        video: {
          facingMode: { exact: facingMode },
          width: { ideal: width },
          height: { ideal: height },
        },
      },
      {
        audio: false,
        video: {
          facingMode,
          width: { ideal: width },
          height: { ideal: height },
        },
      },
      // Rear camera unavailable (e.g. front-only device): use any camera.
      { audio: false, video: true },
    ];

    let stream;
    let lastError;
    for (const constraints of constraintAttempts) {
      try {
        stream = await mediaDevices.getUserMedia(constraints);
        break;
      } catch (error) {
        lastError = error;
        if (NO_FALLBACK_ERROR_NAMES.has(error?.name)) {
          throw toCameraError(error);
        }
      }
    }

    if (!stream) {
      throw toCameraError(lastError);
    }

    const track = stream.getVideoTracks()[0];
    if (!track) {
      stopStream(stream);
      throw new Error(MESSAGES.noCamera);
    }

    try {
      this.stream = stream;
      this.videoEl = targetVideo;

      targetVideo.setAttribute('playsinline', '');
      targetVideo.playsInline = true;
      targetVideo.muted = true;
      targetVideo.autoplay = true;
      targetVideo.srcObject = stream;

      try {
        await targetVideo.play();
      } catch {
        // Autoplay may be blocked until the next user gesture; the live
        // stream is still attached and can be played by the caller.
      }
      await waitForVideoSize(targetVideo);
    } catch (error) {
      stopStream(stream);
      this.stream = null;
      this.videoEl = null;
      throw new Error(`Kamera görüntüsü bağlanamadı: ${error?.message || 'bilinmeyen hata'}`);
    }

    const settings = getTrackSettings(track);
    let capabilities = {};
    try {
      capabilities =
        typeof track.getCapabilities === 'function' ? track.getCapabilities() : {};
    } catch {
      capabilities = {};
    }

    return {
      width: settings.width || targetVideo.videoWidth || 0,
      height: settings.height || targetVideo.videoHeight || 0,
      track,
      capabilities,
    };
  }

  /**
   * Starts recording and sharp-keyframe sampling.
   * The callback is invoked whenever a sampled frame enters the top-N set.
   *
   * @param {(frame: SharpKeyframe) => void} [onKeyframe] Overrides the
   *   constructor's `onFrame` callback when provided.
   * @returns {{ mimeType: string, keyframeIntervalMs: number }}
   */
  startRecording(onKeyframe) {
    if (this._recorder) {
      throw new Error(MESSAGES.alreadyRecording);
    }
    if (!this.stream) {
      throw new Error(MESSAGES.noCameraStream);
    }

    const Recorder = globalThis.MediaRecorder;
    if (typeof Recorder !== 'function') {
      throw new Error(MESSAGES.recorderUnsupported);
    }

    const mimeType = pickSupportedMimeType();
    let recorder;
    try {
      recorder = mimeType
        ? new Recorder(this.stream, { mimeType })
        : new Recorder(this.stream);
    } catch (error) {
      if (!mimeType) {
        throw new Error(
          `${MESSAGES.recordingFailed} (${error?.message || 'bilinmeyen hata'})`,
        );
      }
      // Some browsers advertise a MIME type but reject it in the constructor.
      try {
        recorder = new Recorder(this.stream);
      } catch (fallbackError) {
        throw new Error(
          `${MESSAGES.recordingFailed} (${fallbackError?.message || 'bilinmeyen hata'})`,
        );
      }
    }

    const actualMimeType = recorder.mimeType || mimeType || 'video/webm';
    const startedAt = now();

    this._recorder = recorder;
    this._chunks = [];
    this._keyframes = [];
    this._onKeyframe =
      typeof onKeyframe === 'function' ? onKeyframe : this._defaultOnFrame;
    this._recordingStartedAt = startedAt;

    this._recordingDone = new Promise((resolve) => {
      this._resolveRecording = resolve;
    });

    recorder.addEventListener('dataavailable', (event) => {
      if (event.data && event.data.size > 0) {
        this._chunks.push(event.data);
      }
    });

    recorder.addEventListener('stop', () => {
      if (this._recorder !== recorder) return;
      const durationMs = Math.round(now() - startedAt);
      const videoBlob = new Blob(this._chunks, { type: actualMimeType });
      const keyframes = [...this._keyframes].sort((a, b) => a.t - b.t);
      const resolve = this._resolveRecording;

      this._stopSampling();
      this._recorder = null;
      this._recordingDone = null;
      this._resolveRecording = null;
      this._recordingStartedAt = null;
      this._chunks = [];
      this._keyframes = [];

      resolve?.({ videoBlob, mimeType: actualMimeType, durationMs, keyframes });
    });

    try {
      recorder.start(RECORDER_TIMESLICE_MS);
    } catch (error) {
      this._recorder = null;
      this._recordingDone = null;
      this._resolveRecording = null;
      this._recordingStartedAt = null;
      this._chunks = [];
      throw new Error(`${MESSAGES.recordingFailed} (${error?.message || 'bilinmeyen hata'})`);
    }

    this._sampleTimer = globalThis.setInterval(() => {
      try {
        this._sampleKeyframe();
      } catch (error) {
        console.warn('[CameraScanner] Keyframe örnekleme hatası:', error);
      }
    }, this.keyframeIntervalMs);

    return {
      mimeType: actualMimeType,
      keyframeIntervalMs: this.keyframeIntervalMs,
    };
  }

  /**
   * Stops recording and resolves with the video blob plus the sharpest
   * keyframes collected during the session.
   *
   * @returns {Promise<RecordingResult>}
   */
  async stopRecording() {
    const recorder = this._recorder;
    const recordingDone = this._recordingDone;

    if (!recorder || !recordingDone) {
      throw new Error(MESSAGES.noActiveRecording);
    }

    if (recorder.state !== 'inactive') {
      try {
        recorder.stop();
      } catch (error) {
        throw new Error(
          `Kayıt durdurulamadı: ${error?.message || 'bilinmeyen hata'}`,
        );
      }
    }

    return recordingDone;
  }

  /**
   * Stops any active recording and releases the camera stream and tracks.
   *
   * @returns {Promise<void>}
   */
  async stop() {
    const recordingDone = this._recordingDone;

    if (this._recorder && this._recorder.state !== 'inactive') {
      try {
        this._recorder.stop();
      } catch {
        // The stop event still finalizes whatever MediaRecorder produced.
      }
    }

    this._stopSampling();
    this._releaseStream();
    this._releaseCanvases();

    if (recordingDone) {
      try {
        await recordingDone;
      } catch {
        // Nothing else to release; recording is already being discarded.
      }
    }
  }

  /** @private */
  _sampleKeyframe() {
    if (!this._recorder || !this.videoEl || this._sampleTimer === null) return;

    const video = this.videoEl;
    if (video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
      return;
    }

    const documentRef = globalThis.document;
    if (!documentRef) return;

    // Analyse a small grayscale/downscaled copy for a cheap sharpness score.
    const analysisSize = fitWithin(
      video.videoWidth,
      video.videoHeight,
      this.analysisMaxWidth,
    );

    if (!this._analysisCanvas) {
      this._analysisCanvas = documentRef.createElement('canvas');
      this._analysisCtx = this._analysisCanvas.getContext('2d', {
        willReadFrequently: true,
      });
    }
    const analysisCanvas = this._analysisCanvas;
    const analysisCtx = this._analysisCtx;
    if (!analysisCtx) {
      this._releaseCanvases();
      return;
    }

    if (analysisCanvas.width !== analysisSize.width) {
      analysisCanvas.width = analysisSize.width;
    }
    if (analysisCanvas.height !== analysisSize.height) {
      analysisCanvas.height = analysisSize.height;
    }

    analysisCtx.drawImage(video, 0, 0, analysisSize.width, analysisSize.height);

    let imageData;
    try {
      imageData = analysisCtx.getImageData(
        0,
        0,
        analysisSize.width,
        analysisSize.height,
      );
    } catch {
      return;
    }

    const sharpness = laplacianVariance(
      imageData,
      analysisSize.width,
      analysisSize.height,
    );

    const frames = this._keyframes;
    if (frames.length >= this.maxFrames && sharpness <= frames[0].sharpness) {
      return;
    }

    // Only generate a full-resolution data URL for frames that qualify.
    const captureSize = fitWithin(
      video.videoWidth,
      video.videoHeight,
      this.keyframeMaxWidth,
    );

    if (!this._captureCanvas) {
      this._captureCanvas = documentRef.createElement('canvas');
      this._captureCtx = this._captureCanvas.getContext('2d');
    }
    const captureCanvas = this._captureCanvas;
    const captureCtx = this._captureCtx;
    if (!captureCtx) {
      this._releaseCanvases();
      return;
    }

    if (captureCanvas.width !== captureSize.width) {
      captureCanvas.width = captureSize.width;
    }
    if (captureCanvas.height !== captureSize.height) {
      captureCanvas.height = captureSize.height;
    }

    captureCtx.drawImage(video, 0, 0, captureSize.width, captureSize.height);

    let dataUrl;
    try {
      dataUrl = captureCanvas.toDataURL('image/jpeg', this.jpegQuality);
    } catch {
      return;
    }

    const frame = {
      t: Math.round(now() - (this._recordingStartedAt ?? now())),
      sharpness,
      width: captureSize.width,
      height: captureSize.height,
      dataUrl,
    };

    if (frames.length < this.maxFrames) {
      frames.push(frame);
    } else {
      frames[0] = frame; // Replace the current lowest-sharpness frame.
    }
    frames.sort((a, b) => a.sharpness - b.sharpness);

    if (this._onKeyframe) {
      try {
        this._onKeyframe(frame);
      } catch (error) {
        console.warn('[CameraScanner] onKeyframe hatası:', error);
      }
    }
  }

  /** @private */
  _stopSampling() {
    if (this._sampleTimer !== null) {
      globalThis.clearInterval(this._sampleTimer);
      this._sampleTimer = null;
    }
    this._onKeyframe = null;
  }

  /** @private */
  _releaseStream() {
    const stream = this.stream;
    if (stream) {
      stopStream(stream);
    }

    if (this.videoEl) {
      try {
        this.videoEl.pause();
      } catch {
        // Ignore pause errors on detached/unsupported elements.
      }
      try {
        if (this.videoEl.srcObject === stream) {
          this.videoEl.srcObject = null;
        }
      } catch {
        // Ignore srcObject reset errors during teardown.
      }
    }

    this.stream = null;
    this.videoEl = null;
  }

  /** @private */
  _releaseCanvases() {
    if (this._analysisCanvas) {
      this._analysisCanvas.width = 0;
      this._analysisCanvas.height = 0;
    }
    if (this._captureCanvas) {
      this._captureCanvas.width = 0;
      this._captureCanvas.height = 0;
    }
    this._analysisCanvas = null;
    this._analysisCtx = null;
    this._captureCanvas = null;
    this._captureCtx = null;
  }
}

/**
 * Variance of the 4-neighbour Laplacian, computed on grayscale pixels.
 * Higher values indicate sharper frames; motion blur lowers the score.
 *
 * @param {ImageData} imageData
 * @param {number} width
 * @param {number} height
 * @returns {number}
 */
function laplacianVariance(imageData, width, height) {
  if (width < 3 || height < 3) return 0;

  const { data } = imageData;
  const gray = new Float32Array(width * height);

  for (let i = 0, p = 0; i < gray.length; i += 1, p += 4) {
    gray[i] = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
  }

  let sum = 0;
  let sumSquares = 0;
  let count = 0;

  for (let y = 1; y < height - 1; y += 1) {
    const row = y * width;
    for (let x = 1; x < width - 1; x += 1) {
      const i = row + x;
      const laplacian =
        4 * gray[i] - gray[i - 1] - gray[i + 1] - gray[i - width] - gray[i + width];

      sum += laplacian;
      sumSquares += laplacian * laplacian;
      count += 1;
    }
  }

  if (count === 0) return 0;

  const mean = sum / count;
  const variance = sumSquares / count - mean * mean;
  return Math.round(Math.max(0, variance) * 100) / 100;
}

/**
 * Scales source dimensions to fit within maxWidth while preserving aspect.
 *
 * @param {number} sourceWidth
 * @param {number} sourceHeight
 * @param {number} maxWidth
 * @returns {{ width: number, height: number }}
 */
function fitWithin(sourceWidth, sourceHeight, maxWidth) {
  if (sourceWidth <= maxWidth) {
    return { width: sourceWidth, height: sourceHeight };
  }

  const scale = maxWidth / sourceWidth;
  return {
    width: maxWidth,
    height: Math.max(1, Math.round(sourceHeight * scale)),
  };
}

/**
 * @returns {string} Best supported MediaRecorder MIME type, or '' if the
 * browser exposes no explicit preference.
 */
function pickSupportedMimeType() {
  const Recorder = globalThis.MediaRecorder;
  if (typeof Recorder?.isTypeSupported !== 'function') return '';

  for (const mimeType of MIME_CANDIDATES) {
    try {
      if (Recorder.isTypeSupported(mimeType)) return mimeType;
    } catch {
      // Continue with the next candidate.
    }
  }

  return '';
}

/**
 * @param {unknown} error
 * @returns {Error}
 */
function toCameraError(error) {
  const name = error?.name || '';

  switch (name) {
    case 'NotAllowedError':
    case 'PermissionDeniedError':
      return new Error(MESSAGES.permissionDenied);
    case 'SecurityError':
      return new Error(MESSAGES.insecureContext);
    case 'NotFoundError':
    case 'DevicesNotFoundError':
      return new Error(MESSAGES.noCamera);
    case 'NotReadableError':
    case 'TrackStartError':
      return new Error(MESSAGES.cameraBusy);
    case 'OverconstrainedError':
    case 'ConstraintNotSatisfiedError':
      return new Error(MESSAGES.constraints);
    case 'AbortError':
      return new Error('Kamera açılamadı; işlem yarıda kaldı. Lütfen tekrar deneyin.');
    default:
      return new Error(
        `Kamera açılamadı${error?.message ? `: ${error.message}` : '.'}`,
      );
  }
}

/**
 * Resolves once video dimensions are known, or after a short timeout.
 *
 * @param {HTMLVideoElement} videoEl
 * @param {number} [timeoutMs]
 * @returns {Promise<void>}
 */
function waitForVideoSize(videoEl, timeoutMs = VIDEO_METADATA_TIMEOUT_MS) {
  if (videoEl.videoWidth > 0) return Promise.resolve();

  return new Promise((resolve) => {
    let timer = null;

    const finish = () => {
      videoEl.removeEventListener('loadedmetadata', finish);
      if (timer !== null) globalThis.clearTimeout(timer);
      resolve();
    };

    videoEl.addEventListener('loadedmetadata', finish, { once: true });
    timer = globalThis.setTimeout(finish, timeoutMs);
  });
}

/**
 * @param {unknown} value
 * @returns {boolean}
 */
function isVideoElement(value) {
  return (
    Boolean(value) &&
    typeof value === 'object' &&
    typeof value.play === 'function' &&
    'srcObject' in value
  );
}

/**
 * @param {MediaStreamTrack} track
 * @returns {MediaTrackSettings | Object}
 */
function getTrackSettings(track) {
  try {
    return typeof track.getSettings === 'function' ? track.getSettings() ?? {} : {};
  } catch {
    return {};
  }
}

/**
 * @param {MediaStream | null | undefined} stream
 */
function stopStream(stream) {
  if (!stream) return;

  for (const track of stream.getTracks()) {
    try {
      track.stop();
    } catch {
      // Ignore already-ended tracks.
    }
  }
}

/** @returns {number} Monotonic-ish millisecond timestamp. */
function now() {
  return typeof globalThis.performance?.now === 'function'
    ? globalThis.performance.now()
    : Date.now();
}

/**
 * @param {unknown} value
 * @param {number} fallback
 * @returns {number}
 */
function positiveInteger(value, fallback) {
  return Number.isFinite(value) && value > 0
    ? Math.max(1, Math.floor(value))
    : fallback;
}

/**
 * @param {unknown} value
 * @param {number} fallback
 * @returns {number}
 */
function positiveNumber(value, fallback) {
  return Number.isFinite(value) && value > 0 ? value : fallback;
}

/**
 * @param {number} value
 * @param {number} min
 * @param {number} max
 * @returns {number}
 */
function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}
