from flask import Flask, render_template, request, redirect, url_for
import os
import subprocess

app = Flask(__name__)

# Path to your camera URL file
CAMERA_FILE = r"D:\downloads\hackathon project\waste project\camera_url.txt"

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/camera', methods=['GET', 'POST'])
def camera():
    if request.method == 'POST':
        camera_ip = request.form.get('camera_ip')
        if camera_ip:
            # Save the camera IP to camera_url.txt
            with open(CAMERA_FILE, 'w') as f:
                f.write(camera_ip)

            # Start waste_detector_camera.py in a new process
            # (Optional: you may want to check if already running)
            subprocess.Popen(
                ['python', r'D:\downloads\hackathon project\waste project\waste_detector_camera.py']
            )

            return redirect(url_for('camera'))

    # Read last saved camera IP (if any) to show in input
    last_ip = ''
    if os.path.exists(CAMERA_FILE):
        with open(CAMERA_FILE, 'r') as f:
            last_ip = f.read().strip()

    return render_template('camera.html', camera_ip=last_ip)

if __name__ == '__main__':
    app.run(debug=True)
