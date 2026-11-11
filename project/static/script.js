const video = document.getElementById('cameraPreview');
const input = document.querySelector('input[name="camera_ip"]');

// Update video src when user types the camera IP
input.addEventListener('input', () => {
    if (input.value) {
        video.src = input.value;
    } else {
        video.src = '';
    }
});
