document.addEventListener('DOMContentLoaded', function() {
    // --- Dashboard Page Logic ---
    const detectForm = document.getElementById('detect-form');
    if (detectForm) {
        setupDashboardForm();
    }

    // --- Real-time Page Logic ---
    const startWebcamBtn = document.getElementById('start-webcam');
    if (startWebcamBtn) {
        setupRealtimeDetection();
    }
});

function setupDashboardForm() {
    const detectForm = document.getElementById('detect-form');
    const mediaInput = document.getElementById('media-input');
    const previewBox = document.getElementById('preview-box');
    const imagePreview = document.getElementById('image-preview');
    const videoPreview = document.getElementById('video-preview');

    const resultCard = document.getElementById('result-card');
    const processingIndicator = document.getElementById('processing-indicator');
    const resultDisplay = document.getElementById('result-display');

    const originalMediaBox = document.getElementById('original-media-box');
    const detectedMediaBox = document.getElementById('detected-media-box');

    const reportButtons = document.getElementById('report-buttons');
    const pdfLink = document.getElementById('pdf-report-link');
    const csvLink = document.getElementById('csv-report-link');

    const confidenceSlider = document.getElementById('confidence-slider');
    const confidenceValue = document.getElementById('confidence-value');

    confidenceSlider.addEventListener('input', () => {
        confidenceValue.textContent = `${Math.round(confidenceSlider.value * 100)}%`;
    });

    mediaInput.addEventListener('change', function(e) {
        const file = e.target.files[0];
        if (!file) return;

        const url = URL.createObjectURL(file);
        previewBox.style.display = 'block';
        if (file.type.startsWith('image/')) {
            imagePreview.src = url;
            imagePreview.style.display = 'block';
            videoPreview.style.display = 'none';
        } else if (file.type.startsWith('video/')) {
            videoPreview.src = url;
            videoPreview.style.display = 'block';
            imagePreview.style.display = 'none';
        }
    });

    detectForm.addEventListener('submit', async function(e) {
        e.preventDefault();
        const formData = new FormData(this);

        resultCard.style.display = 'block';
        processingIndicator.style.display = 'flex';
        resultDisplay.style.display = 'none';

        try {
            const response = await fetch('/detect', {
                method: 'POST',
                body: formData
            });
            const data = await response.json();

            if (data.success) {
                const timestamp = '?t=' + new Date().getTime();

                originalMediaBox.innerHTML = '';
                detectedMediaBox.innerHTML = '';

                if (data.media_type === 'image') {
                    originalMediaBox.innerHTML = `<h4>Original</h4><img src="${data.original_path + timestamp}">`;
                    detectedMediaBox.innerHTML = `<h4>Detected</h4><img src="${data.detected_path + timestamp}">`;
                } else if (data.media_type === 'video') {
                    // Display original video player
                    originalMediaBox.innerHTML = `<h4>Original</h4><video src="${data.original_path + timestamp}" controls muted></video>`;

                    // Display detected keyframe and download button, matching the screenshot
                    let keyframeHTML = '<h4>Detected Keyframes</h4>'; // Title matches the image
                    if (data.keyframes && data.keyframes.length > 0) {
                        // Display only the first (and only) keyframe image
                        keyframeHTML += `<img src="${data.keyframes[0] + timestamp}" class="keyframe-img">`;
                    }
                    // Add the purple download button below the keyframe
                    keyframeHTML += `<a href="${data.detected_path}" class="download-video-btn" download><i class="fas fa-download"></i> Download Processed Video</a>`;
                    detectedMediaBox.innerHTML = keyframeHTML;
                }

                populateSummary(data.summary);

                pdfLink.href = data.pdf_url;
                csvLink.href = data.csv_url;

                processingIndicator.style.display = 'none';
                resultDisplay.style.display = 'block';
            } else {
                processingIndicator.innerHTML = `<p style="color: #ff6b6b;">Error: ${data.error}</p>`;
            }
        } catch (error) {
            console.error('Error:', error);
            processingIndicator.innerHTML = '<p style="color: #ff6b6b;">A network error occurred.</p>';
        }
    });

    function populateSummary(summary) {
        const meta = summary.meta;
        delete summary.meta;

        let totalObjects = 0;
        let uniqueClasses = 0;
        let breakdownHTML = '';
        if (Object.keys(summary).length > 0) {
            uniqueClasses = Object.keys(summary).length;
            const totalDetections = Object.values(summary).reduce((sum, item) => sum + item.count, 0);
            for (const [key, value] of Object.entries(summary)) {
                totalObjects += value.count;
                const percentage = totalDetections > 0 ? ((value.count / totalDetections) * 100).toFixed(1) : 0;
                breakdownHTML += `<li><span>${value.count} ${key}</span><span>${percentage}%</span></li>`;
            }
        }

        document.getElementById('stat-processing-time').textContent = meta.processing_time;
        document.getElementById('stat-objects-detected').innerHTML = `${totalObjects} <span>${uniqueClasses} unique classes</span>`;
        document.getElementById('stat-resolution').textContent = meta.resolution;

        document.getElementById('object-breakdown-list').innerHTML = breakdownHTML || '<li>No objects detected for this confidence.</li>';

        const perfList = document.getElementById('performance-metrics-list');
        perfList.innerHTML = `
            <li><span>Pre-processing</span><span>${meta.speed_stats.preprocess.toFixed(1)}ms</span></li>
            <li><span>AI Inference</span><span>${meta.speed_stats.inference.toFixed(1)}ms</span></li>
            <li><span>Post-processing</span><span>${meta.speed_stats.postprocess.toFixed(1)}ms</span></li>
        `;

        reportButtons.style.display = 'flex';
    }
}

function setupRealtimeDetection() {
    const socket = io();
    const startWebcamBtn = document.getElementById('start-webcam');
    const stopWebcamBtn = document.getElementById('stop-webcam');
    const modelSelect = document.getElementById('realtime-model-select');
    const confidenceSlider = document.getElementById('realtime-confidence-slider');
    const confidenceValue = document.getElementById('realtime-confidence-value');
    const videoFeed = document.getElementById('webcam-video');
    const overlayCanvas = document.getElementById('overlay-canvas');
    const webcamStatus = document.getElementById('webcam-status');
    const ctx = overlayCanvas.getContext('2d');
    let stream;
    let isProcessing = false;

    confidenceSlider.addEventListener('input', () => {
        confidenceValue.textContent = `${Math.round(confidenceSlider.value * 100)}%`;
    });

    // Main processing loop using requestAnimationFrame for smoothness
    function processWebcam() {
        if (!isProcessing) return; // Stop the loop if flag is false

        if (videoFeed.readyState >= 2 && videoFeed.videoWidth > 0) {
            const canvas = document.createElement('canvas');
            canvas.width = videoFeed.videoWidth;
            canvas.height = videoFeed.videoHeight;
            canvas.getContext('2d').drawImage(videoFeed, 0, 0, canvas.width, canvas.height);
            const imageData = canvas.toDataURL('image/jpeg', 0.8);
            
            socket.emit('video_frame', {
                image_data: imageData,
                model: modelSelect.value,
                confidence: parseFloat(confidenceSlider.value)
            });
        }
        
        requestAnimationFrame(processWebcam);
    }

    startWebcamBtn.addEventListener('click', async () => {
        if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
            try {
                webcamStatus.textContent = "Requesting webcam access...";
                webcamStatus.style.display = 'block';
                stream = await navigator.mediaDevices.getUserMedia({ video: true });
                videoFeed.srcObject = stream;
                
                videoFeed.onloadedmetadata = () => {
                    webcamStatus.style.display = 'none';
                    videoFeed.style.display = 'block';
                    overlayCanvas.width = videoFeed.videoWidth;
                    overlayCanvas.height = videoFeed.videoHeight;
                    startWebcamBtn.disabled = true;
                    stopWebcamBtn.disabled = false;
                    isProcessing = true;
                    processWebcam();
                };

            } catch (err) {
                console.error("Error accessing webcam: ", err);
                webcamStatus.textContent = "Could not access webcam. Please check permissions.";
                alert("Could not access webcam. Please check browser permissions.");
            }
        }
    });

    stopWebcamBtn.addEventListener('click', () => {
        isProcessing = false;
        if (stream) {
            stream.getTracks().forEach(track => track.stop());
        }
        startWebcamBtn.disabled = false;
        stopWebcamBtn.disabled = true;
        videoFeed.srcObject = null;
        videoFeed.style.display = 'none';
        ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
        webcamStatus.textContent = 'Webcam stopped.';
        webcamStatus.style.display = 'block';
    });

    socket.on('response_frame', (data) => {
        ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
        
        data.boxes.forEach(box => {
            ctx.strokeStyle = '#9333ea';
            ctx.lineWidth = 2;
            ctx.strokeRect(box.x1, box.y1, box.x2 - box.x1, box.y2 - box.y1);
            
            ctx.fillStyle = '#9333ea';
            ctx.font = '14px Poppins';
            const label = box.label;
            const textWidth = ctx.measureText(label).width;
            ctx.fillRect(box.x1, box.y1 - 18, textWidth + 8, 18);
            ctx.fillStyle = '#fff';
            ctx.fillText(label, box.x1 + 4, box.y1 - 4);
        });
    });

    window.addEventListener('beforeunload', () => {
        isProcessing = false;
        if (stream) {
            stream.getTracks().forEach(track => track.stop());
        }
    });
}