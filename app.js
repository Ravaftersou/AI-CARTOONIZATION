(() => {
  const fileInput = document.querySelector('#imageInput');
  const dropzone = document.querySelector('#dropzone');
  const filterSelect = document.querySelector('#filterSelect');
  const canvas = document.querySelector('#resultCanvas');
  const emptyState = document.querySelector('#emptyState');
  const downloadButton = document.querySelector('#downloadButton');
  const fileLabel = document.querySelector('#fileLabel');
  const cameraButton = document.querySelector('#cameraButton');
  const cameraStatus = document.querySelector('#cameraStatus');
  const video = document.querySelector('#cameraVideo');
  const processingStatus = document.querySelector('#processingStatus');
  const filterDescription = document.querySelector('#filterDescription');
  const LIVE_FRAME_INTERVAL_MS = 30;
  const GESTURE_INTERVAL_MS = 220;

  let photoData = null;
  let stream = null;
  let cameraOn = false;
  let cameraStarting = false;
  let cameraSession = 0;
  let busy = false;
  let animationId = 0;
  let lastFrameTime = 0;
  let lastGestureTime = 0;
  let lastDetectTimestamp = -1;
  let renderSequence = 0;
  let frameCanvas = null;
  let frameContext = null;
  let fpsFrames = 0;
  let fpsWindowStart = 0;
  let handLandmarker = null;
  let handTrackerFailed = false;
  let candidateGesture = null;
  let candidateFrames = 0;
  let activeGesture = null;
  let missingHandFrames = 0;

  const gestureFilters = {
    1: {value: 'cartoon', label: 'Toon'},
    2: {value: 'sketch', label: 'Sketch'},
    3: {value: 'pop', label: 'Pop art'},
    4: {value: 'vintage', label: 'Vintage'},
    5: {value: 'mono', label: 'Mono'}
  };
  const filterDescriptions = {
    cartoon: 'Vibrant cel-shaded colors, clear facial details, and crisp cartoon outlines.',
    sketch: 'A crisp, detailed graphite pencil sketch on clean white paper.',
    pop: 'Bold comic color blocks, crisp ink lines, and a printed dot texture.',
    vintage: 'Warm tones with gentle contrast for a nostalgic photo look.',
    mono: 'A clean black-and-white finish with a little extra contrast.'
  };

  function updateFilterDescription() {
    if (filterDescription && filterSelect) {
      filterDescription.textContent = filterDescriptions[filterSelect.value] || '';
    }
  }

  async function initializeHandTracker(session) {
    if (handLandmarker) return true;
    try {
      // MediaPipe runs locally in the browser; the library and model load from Google's CDN.
      const version = '1.2.3';
      const base = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${version}`;
      const vision = await import(`${base}/vision_bundle.mjs`);
      const files = await vision.FilesetResolver.forVisionTasks(`${base}/wasm`);
      const tracker = await vision.HandLandmarker.createFromOptions(files, {
        baseOptions: {
          modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
          delegate: 'CPU'
        },
        runningMode: 'VIDEO',
        numHands: 1,
        minHandDetectionConfidence: 0.55,
        minHandPresenceConfidence: 0.55,
        minTrackingConfidence: 0.55
      });
      if (!cameraOn || session !== cameraSession) { tracker.close(); return false; }
      handLandmarker = tracker;
      handTrackerFailed = false;
      return true;
    } catch (error) {
      console.warn('Hand gesture control could not be loaded:', error);
      handTrackerFailed = true;
      return false;
    }
  }

  function landmarkDistance(a, b) {
    return Math.hypot(a.x - b.x, a.y - b.y);
  }

  function countRaisedFingers(landmarks) {
    if (!landmarks || landmarks.length < 21) return null;
    const palmWidth = landmarkDistance(landmarks[5], landmarks[17]);
    if (palmWidth < 0.02) return null;

    let count = 0;
    const wrist = landmarks[0];
    // Fingertip landmarks are compared with their middle joint and wrist distance.
    for (const [tip, joint] of [[8, 6], [12, 10], [16, 14], [20, 18]]) {
      const raisedY = landmarks[tip].y < landmarks[joint].y - 0.04 * palmWidth;
      const fartherFromWrist = landmarkDistance(landmarks[tip], wrist) > landmarkDistance(landmarks[joint], wrist);
      if (raisedY && fartherFromWrist) count += 1;
    }
    // Count the thumb only when its tip extends away from both the index knuckle and pinky edge.
    const thumbAwayFromPinky =
      landmarkDistance(landmarks[4], landmarks[17]) > landmarkDistance(landmarks[3], landmarks[17]) + 0.16 * palmWidth;
    const thumbAwayFromIndex = landmarkDistance(landmarks[4], landmarks[5]) > 0.35 * palmWidth;
    if (thumbAwayFromPinky && thumbAwayFromIndex) count += 1;
    return count;
  }

  function setGestureStatus(message) {
    const status = document.querySelector('#gestureStatus');
    if (status) status.textContent = message;
  }

  function updateGesture(count) {
    if (count === null || count === 0) {
      missingHandFrames = count === 0 ? 3 : missingHandFrames + 1;
      if (missingHandFrames >= 3) {
        candidateGesture = null;
        candidateFrames = 0;
        activeGesture = null;
        if (cameraOn && handLandmarker && !handTrackerFailed) setGestureStatus('Show 1 to 5 fingers to choose a filter.');
      }
      return;
    }

    missingHandFrames = 0;
    if (count === candidateGesture) candidateFrames += 1;
    else { candidateGesture = count; candidateFrames = 1; }

    const choice = gestureFilters[count];
    if (!choice) return;
    if (candidateFrames >= 3 && activeGesture !== count) {
      activeGesture = count;
      if (filterSelect.value !== choice.value) {
        filterSelect.value = choice.value;
        filterSelect.dispatchEvent(new Event('change'));
      }
      setGestureStatus(`${count} fingers · ${choice.label} selected`);
    }
  }

  async function requestFilteredBlob(data, filterName, maxSide = 1400, format = 'png') {
    const response = await fetch('/api/filter', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({image: data, look: filterName, max_side: maxSide, format})
    });
    if (!response.ok) {
      const message = (await response.text()).trim();
      throw new Error(message || 'Could not process that image.');
    }
    return response.blob();
  }

  function loadImageFromUrl(objectUrl) {
    return new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => { URL.revokeObjectURL(objectUrl); resolve(image); };
      image.onerror = () => { URL.revokeObjectURL(objectUrl); reject(new Error('Could not display the filtered image.')); };
      image.src = objectUrl;
    });
  }

  async function renderPhoto(data, name) {
    const sequence = ++renderSequence;
    if (processingStatus) processingStatus.textContent = 'Applying your filter…';
    try {
      const blob = await requestFilteredBlob(data, filterSelect.value, 1400, 'png');
      if (sequence !== renderSequence || cameraOn) return;
      const image = await loadImageFromUrl(URL.createObjectURL(blob));
      if (sequence !== renderSequence || cameraOn) return;
      photoData = data;
      if (name && fileLabel) fileLabel.textContent = name;
      canvas.width = image.naturalWidth;
      canvas.height = image.naturalHeight;
      canvas.getContext('2d').drawImage(image, 0, 0);
      canvas.classList.add('visible');
      emptyState.hidden = true;
      downloadButton.disabled = false;
      if (processingStatus) processingStatus.textContent = 'Ready to save';
    } catch (error) {
      if (sequence !== renderSequence || cameraOn) return;
      if (processingStatus) {
        processingStatus.textContent = error?.message || 'Could not process that image. Try a smaller photo.';
      }
    }
  }

  function isSupportedImageFile(selectedFile) {
    if (!selectedFile) return false;
    if (selectedFile.type) return selectedFile.type.startsWith('image/');
    return /\.(png|jpe?g|webp|bmp|tiff?)$/i.test(selectedFile.name || '');
  }

  function chooseFile(selectedFile) {
    if (!selectedFile) return;
    if (!isSupportedImageFile(selectedFile)) {
      if (processingStatus) processingStatus.textContent = 'Please choose a JPG, PNG, or WEBP image.';
      return;
    }
    if (selectedFile.size > 10 * 1024 * 1024) {
      if (processingStatus) processingStatus.textContent = 'Please choose an image smaller than 10 MB.';
      return;
    }
    stopCamera();
    const reader = new FileReader();
    reader.onload = () => renderPhoto(reader.result, selectedFile.name);
    reader.onerror = () => { if (processingStatus) processingStatus.textContent = 'Could not read that file. Try another image.'; };
    reader.readAsDataURL(selectedFile);
  }

  if (dropzone && fileInput) {
    dropzone.addEventListener('click', () => fileInput.click());
    dropzone.addEventListener('keydown', event => {
      if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); fileInput.click(); }
    });
    dropzone.addEventListener('dragover', event => { event.preventDefault(); dropzone.classList.add('dragging'); });
    dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragging'));
    dropzone.addEventListener('drop', event => {
      event.preventDefault(); dropzone.classList.remove('dragging'); chooseFile(event.dataTransfer.files[0]);
    });
    fileInput.addEventListener('change', event => {
      const selected = event.target.files[0];
      chooseFile(selected);
      event.target.value = '';
    });
  }

  filterSelect?.addEventListener('change', () => {
    updateFilterDescription();
    if (cameraOn) lastFrameTime = 0;
    else if (photoData) renderPhoto(photoData);
  });
  updateFilterDescription();

  async function sendCameraFrame() {
    if (!video.videoWidth || !video.videoHeight || !cameraOn) return;
    const maxWidth = 440;
    const scale = Math.min(1, maxWidth / video.videoWidth);
    const width = Math.max(1, Math.round(video.videoWidth * scale));
    const height = Math.max(1, Math.round(video.videoHeight * scale));

    if (!frameCanvas) {
      frameCanvas = document.createElement('canvas');
      frameContext = frameCanvas.getContext('2d');
    }
    if (frameCanvas.width !== width || frameCanvas.height !== height) {
      frameCanvas.width = width;
      frameCanvas.height = height;
    }
    frameContext.save();
    frameContext.translate(width, 0);
    frameContext.scale(-1, 1);
    frameContext.drawImage(video, 0, 0, width, height);
    frameContext.restore();

    const blob = await requestFilteredBlob(
      frameCanvas.toDataURL('image/jpeg', 0.78),
      filterSelect.value,
      440,
      'jpeg'
    );
    if (!cameraOn) return;

    if (typeof createImageBitmap === 'function') {
      const bitmap = await createImageBitmap(blob);
      if (!cameraOn) { bitmap.close(); return; }
      if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
        canvas.width = bitmap.width;
        canvas.height = bitmap.height;
      }
      canvas.getContext('2d').drawImage(bitmap, 0, 0);
      bitmap.close();
    } else {
      const image = await loadImageFromUrl(URL.createObjectURL(blob));
      if (!cameraOn) return;
      if (canvas.width !== image.naturalWidth || canvas.height !== image.naturalHeight) {
        canvas.width = image.naturalWidth;
        canvas.height = image.naturalHeight;
      }
      canvas.getContext('2d').drawImage(image, 0, 0);
    }

    canvas.classList.add('visible');
    emptyState.hidden = true;
    downloadButton.disabled = false;

    fpsFrames += 1;
    const now = performance.now();
    if (!fpsWindowStart) fpsWindowStart = now;
    const elapsed = now - fpsWindowStart;
    if (elapsed >= 1000) {
      const fps = Math.round((fpsFrames * 1000) / elapsed);
      if (processingStatus) processingStatus.textContent = `Live preview · ${fps} FPS`;
      fpsFrames = 0;
      fpsWindowStart = now;
    } else if (processingStatus && !processingStatus.textContent.startsWith('Live preview')) {
      processingStatus.textContent = 'Live preview · active';
    }
  }

  async function cameraLoop(time) {
    if (!cameraOn) return;
    if (time - lastFrameTime >= LIVE_FRAME_INTERVAL_MS && !busy && video.readyState >= 2) {
      const session = cameraSession;
      busy = true;
      lastFrameTime = time;
      try {
        if (handLandmarker && video.videoWidth > 0 && video.videoHeight > 0 && time - lastGestureTime >= GESTURE_INTERVAL_MS) {
          lastGestureTime = time;
          try {
            const ts = Math.max(lastDetectTimestamp + 1, Math.round(performance.now()));
            lastDetectTimestamp = ts;
            const result = handLandmarker.detectForVideo(video, ts);
            updateGesture(countRaisedFingers(result.landmarks?.[0]));
          } catch (gestureError) {
            console.warn('Hand gesture frame skipped:', gestureError);
          }
        }
        await sendCameraFrame();
      } catch (_) {
        if (cameraOn && session === cameraSession && cameraStatus) cameraStatus.textContent = 'The preview paused. Try starting the camera again.';
      } finally {
        if (session === cameraSession) busy = false;
      }
    }
    if (cameraOn) animationId = requestAnimationFrame(cameraLoop);
  }

  async function startCamera() {
    if (cameraStarting || cameraOn) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      cameraStatus.textContent = 'Camera access needs localhost or HTTPS in a modern browser.'; return;
    }
    cameraStarting = true;
    const session = ++cameraSession;
    try {
      const nextStream = await navigator.mediaDevices.getUserMedia({video: {facingMode: 'user'}, audio: false});
      if (!cameraStarting || session !== cameraSession) {
        nextStream.getTracks().forEach(track => track.stop());
        return;
      }
      stream = nextStream;
      video.srcObject = stream;
      await video.play();
      if (!cameraStarting || session !== cameraSession) return;
      renderSequence += 1;
      photoData = null;
      if (fileLabel) fileLabel.textContent = 'Drop a photo here';
      cameraOn = true;
      busy = false;
      lastFrameTime = 0;
      lastGestureTime = 0;
      lastDetectTimestamp = -1;
      fpsFrames = 0;
      fpsWindowStart = 0;
      cameraButton.textContent = '◉ Stop live camera';
      cameraStatus.textContent = 'Camera is on. Loading hand gestures…';
      setGestureStatus('Loading gesture controls…');
      animationId = requestAnimationFrame(cameraLoop);
      const ready = await initializeHandTracker(session);
      if (cameraOn && session === cameraSession) {
        cameraStatus.textContent = ready ? 'Camera and hand gestures are ready.' : 'Camera is on. Choose filters manually; gesture controls need an internet connection.';
        setGestureStatus(ready ? 'Show 1 to 5 fingers to choose a filter.' : 'Hand gesture library could not load.');
      }
    } catch (error) {
      cameraStatus.textContent = error.name === 'NotAllowedError' ? 'Allow camera access in your browser to continue.' : 'Could not start the camera. Check that it is connected.';
    } finally {
      cameraStarting = false;
    }
  }

  function stopCamera() {
    cameraStarting = false;
    cameraOn = false;
    cameraSession += 1;
    busy = false;
    renderSequence += 1;
    cancelAnimationFrame(animationId);
    if (stream) stream.getTracks().forEach(track => track.stop());
    stream = null;
    if (video) video.srcObject = null;
    if (handLandmarker) { handLandmarker.close(); handLandmarker = null; }
    handTrackerFailed = false;
    candidateGesture = null; candidateFrames = 0; activeGesture = null; missingHandFrames = 0;
    fpsFrames = 0; fpsWindowStart = 0;
    if (cameraButton) cameraButton.textContent = '◉ Start live camera';
    if (cameraStatus) cameraStatus.textContent = 'Camera access works on localhost or HTTPS.';
    setGestureStatus('Start the camera to use hand gestures.');
  }

  cameraButton?.addEventListener('click', () => (cameraOn || cameraStarting) ? stopCamera() : startCamera());
  downloadButton?.addEventListener('click', () => {
    if (!canvas.width) return;
    const link = document.createElement('a');
    link.href = canvas.toDataURL('image/png'); link.download = 'toon-studio-creation.png'; link.click();
  });
  window.addEventListener('pagehide', stopCamera);

  document.querySelector('.menu-toggle')?.addEventListener('click', event => {
    const nav = document.querySelector('.nav');
    const open = nav.classList.toggle('open');
    event.currentTarget.setAttribute('aria-expanded', String(open));
  });

  document.querySelector('#contactForm')?.addEventListener('submit', event => {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const subject = encodeURIComponent('[Toon Studio] ' + form.get('topic'));
    const body = encodeURIComponent(`From: ${form.get('name')} (${form.get('email')})\n\n${form.get('message')}`);
    location.href = `mailto:hello@toonstudio.example?subject=${subject}&body=${body}`;
  });
})();
