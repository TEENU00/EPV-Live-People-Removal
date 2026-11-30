# EPV — Live People Removal

EPV is a real-time computer-vision application that detects people from a live webcam feed and replaces detected people with a previously captured clean background.

## Project Structure
```
EPV/
├── models/
│   ├── yolo26n/
│   │   └── yolo26n-seg.pt
│   └── yolo26s/
│       └── yolo26s-seg.pt
├── src/
│   ├── live_people_removal.py
│   └── stream_server.py
├── outputs/
│   └── background.jpg
└── README.md
```

## Requirements
- Windows
- Python 3.11
- Webcam
- NVIDIA GPU with CUDA support recommended
- Wi-Fi if viewing from another device

Tested with an NVIDIA RTX 3060.

## Setup

### 1. Clone and create a virtual environment
```powershell
git clone https://github.com/TEENU00/EPV-Live-People-Removal.git
cd EPV-Live-People-Removal
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version   # expect Python 3.11.x
```

### 2. Install dependencies
```powershell
python -m pip install --upgrade pip
pip install ultralytics opencv-python flask numpy
```

Check GPU support:
```powershell
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```
CUDA is recommended for real-time performance; CPU fallback works but is slower.

### 3. Model selection
EPV supports two YOLO segmentation models:

| Model | Use when |
|---|---|
| `models/yolo26n/yolo26n-seg.pt` (Nano) | Real-time FPS is the priority; lower GPU memory |
| `models/yolo26s/yolo26s-seg.pt` (Small) | Better segmentation on multiple/overlapping/small people; costs more compute |

Set `MODEL_PATH` in `src/live_people_removal.py` to either path and restart EPV. There's no universal winner — test both on your actual camera scene.

### 4. Run EPV
```powershell
python src\live_people_removal.py
```

### 5. Background calibration
On startup, step away from the camera (no person visible, stationary camera, stable lighting). EPV captures clean frames and writes `outputs/background.jpg`, used to replace detected people.

### 6. Pipeline
```
Webcam → YOLO segmentation → Person mask → Mask cleanup →
Mask smoothing → Background replacement → Processed live video
```
Press `Q` to stop.

### 7. Viewing the stream
- Same computer: open `http://127.0.0.1:5000` (or `/video`) in a browser or VLC.
- Another device (e.g. phone): connect to the same Wi-Fi, find your PC's IP with `ipconfig`, then open `http://<PC-IP>:5000/video`.

If another device can't connect, allow the port through Windows Firewall (Administrator PowerShell):
```powershell
New-NetFirewallRule -DisplayName "EPV Live Stream 5000" -Direction Inbound -Protocol TCP -LocalPort 5000 -Action Allow
```

## Known limitation
The background is captured once before live processing. It works best with a stationary camera and stable lighting — if the camera moves or the scene changes significantly, the captured background may no longer match.

## Testing checklist
Test both models with: one person, multiple people, people close together, fast movement, a person near the frame edge, and small/distant people. Watch for missing body parts, ghosting, flickering, holes, or incomplete removal.

## Troubleshooting
- **Camera won't open** — close other apps using the webcam and retry.
- **CUDA unavailable** — `python -c "import torch; print(torch.cuda.is_available())"`; if `False`, PyTorch isn't using CUDA (CPU fallback still works).
- **Remote device can't connect** — confirm same Wi-Fi, correct PC IP, EPV running, port 5000 open (`netstat -ano | findstr :5000`).

## Future improvements
- Better segmentation boundaries, improved multi-person handling
- Dynamic/automatic background updates, scene inpainting
- Lower latency, H.264/RTMP/SRT streaming, virtual camera output
- FPS and GPU monitoring

## License
MIT License — see [LICENSE](LICENSE).
