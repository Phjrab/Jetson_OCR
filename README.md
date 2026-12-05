# Jetson OCR for Jetson Orin Nano

Run PaddleOCR on live camera frames from a Jetson Orin Nano. The standalone program emits recognized text and coordinates over UDP. The Flask app serves a video stream and a JSON summary.

## What This Project Uses

- JetPack 6.0+ / Ubuntu 22.04
- Python virtual environment created with `--system-site-packages`
- JetPack-provided OpenCV and CUDA
- PaddleOCR with GPU acceleration enabled
- UTF-8-safe OCR overlays rendered through PIL with a Korean-capable font

## Files

- [setup_jetson_ocr.sh](setup_jetson_ocr.sh)
- [main.py](main.py) — PP-OCRv4 camera capture and UDP output
- [app.py](app.py) — PP-OCRv3 web stream and results API
- [requirements.txt](requirements.txt)

## Setup

Start at the root of a cloned checkout. The published wheel targets Linux AArch64, CPython 3.10 and Orin compute capability 8.7.

1. Make the setup script executable.

```bash
chmod +x setup_jetson_ocr.sh
```

2. Run the setup script from the project root:

```bash
./setup_jetson_ocr.sh
```

3. Install the Jetson-specific PaddlePaddle GPU wheel.

PaddlePaddle does not ship a single universal `paddlepaddle-gpu` wheel for Jetson on PyPI. You need the ARM64 / L4T build that matches your JetPack, CUDA, Python, and Ubuntu version.

**Option A: Pre-built Wheel from GitHub Releases (Recommended)**

Optimized wheel for Jetson Orin Nano (Compute Capability 8.7, CUDA 12.6, Python 3.10):

```bash
source .venv/bin/activate
wget https://github.com/Phjrab/Jetson_OCR/releases/download/v3.3.0-jetson-orin-nano-8.7/paddlepaddle_gpu-3.3.0.dev20251226-cp310-cp310-linux_aarch64.whl
echo 'f2b16ba15e776c1040b5b72177506de776357fffd4b6ca1033ef3175380d6f01  paddlepaddle_gpu-3.3.0.dev20251226-cp310-cp310-linux_aarch64.whl' | sha256sum -c -
python -m pip install ./paddlepaddle_gpu-3.3.0.dev20251226-cp310-cp310-linux_aarch64.whl
python -c "import paddle; paddle.utils.run_check()"
```

The [release asset](https://github.com/Phjrab/Jetson_OCR/releases/tag/v3.3.0-jetson-orin-nano-8.7) records the checksum above. Setup can finish after printing a warning when Paddle is missing, so run the Paddle check before opening the camera.

Alternatively, if the wheel is already in the project directory:

```bash
source .venv/bin/activate
pip install ./paddlepaddle_gpu-3.3.0.dev20251226-cp310-cp310-linux_aarch64.whl
```

**Option B: Manual Download**

Official install references:

- PaddlePaddle install guide: https://www.paddlepaddle.org.cn/install/quick
- PaddlePaddle documentation: https://www.paddlepaddle.org.cn/documentation/docs/en/install/quick_start.html

Set `PADDLE_WHEEL` to the downloaded wheel before running this command.

```bash
# Example: install the wheel you downloaded for Jetson/L4T
python -m pip install "$PADDLE_WHEEL"
```

If you already have the wheel file, you can also use the environment variable before running the setup script:

```bash
export PADDLE_WHEEL=/path/to/paddlepaddle_gpu-3.3.0.dev20251226-cp310-cp310-linux_aarch64.whl
./setup_jetson_ocr.sh
```

**Option C: Build from Source (Advanced)**

For custom optimizations or if pre-built wheels are unavailable, compile PaddlePaddle 3.3.0 directly on Jetson Orin Nano.

**Prerequisites:**
- 8+ GB free disk space
- Swap memory already configured
- CUDA 12.6 and cuDNN 9.3.0 installed

**Step 1: Prepare Build Environment**

```bash
# 1. Deactivate conda to avoid conflicts
conda deactivate

# 2. Install system dependencies for packaging
sudo apt-get update
sudo apt-get install -y patchelf libgl1 ninja-build

# 3. Set up Python virtual environment with pinned versions
source .venv/bin/activate
pip install --upgrade pip
pip install "setuptools==58.2.0" "numpy<2.0.0" wheel
```

**Step 2: Configure CMake (Orin Nano Optimized)**

```bash
cd ~/Paddle
mkdir -p build && cd build

cmake .. \
    -GNinja \
    -DCMAKE_BUILD_TYPE=Release \
    -DWITH_GPU=ON \
    -DWITH_TESTING=OFF \
    -DCUDA_ARCH_NAME=Manual \
    -DCUDA_ARCH_BIN="8.7" \
    -DWITH_ARM=ON \
    -DWITH_AVX=OFF \
    -DWITH_MKL=OFF \
    -DWITH_MKLDNN=OFF \
    -DWITH_TENSORRT=OFF \
    -DWITH_NCCL=OFF \
    -DWITH_DISTRIBUTE=OFF \
    -DWITH_NVJPEG=OFF \
    -DCMAKE_CUDA_FLAGS="-U__ARM_NEON -DEIGEN_DONT_VECTORIZE=1" \
    -DPYTHON_EXECUTABLE=$(which python3) \
    2>&1 | tee cmake_output.log
```

**Step 3: Compile (Adaptive Core Strategy)**

If the build runs out of memory, retry with fewer parallel jobs.

```bash
# Phase 1: Start with 6 cores for speed
ninja -j6 2>&1 | tee build_output.log

# Optional retry with fewer parallel jobs
ninja -j2 2>&1 | tee -a build_output.log
```

**Step 4: Verify and Install**

```bash
# 1. Confirm wheel generation
ls -lh ~/Paddle/build/python/dist/

# 2. Install the generated wheel
pip install ~/Paddle/build/python/dist/paddlepaddle_gpu-*.whl --force-reinstall

# 3. Validate GPU recognition
python3 -c "import paddle; paddle.utils.run_check()"
```

## Performance Tuning

On a Jetson, check the power profiles supported by your device before selecting a mode. `jetson_clocks` changes device-wide clocks.

```bash
sudo nvpmodel -q
sudo jetson_clocks --show
```

## Run

**Standalone UDP output**

```bash
source .venv/bin/activate
python main.py
```

**Flask web stream**

For SSH environments without X11 forwarding, use the Flask web server for real-time visualization in a browser:

```bash
source .venv/bin/activate
pip install -r requirements.txt  # Ensure Flask is installed
python app.py
```

The Flask server listens on all interfaces on port 5000. The browser requests MJPEG frames from `/video_feed` and the latest text and scores from `/ocr_results`. Open one of these addresses.

- **Local:** `http://127.0.0.1:5000`
- **Remote:** `http://<jetson-ip>:5000` (replace `<jetson-ip>` with your Jetson's IP address)

## Camera input and output

- `main.py` requests 1920×1080 frames at 30 FPS from camera 0 by default. It sends detections with a score above 0.6 as UTF-8 JSON containing text, center coordinates and score to `127.0.0.1:5005`. It also prints the payload to the terminal. Stop capture with Ctrl+C.
- `app.py` requests 640×480 frames from camera 0 and passes the captured frame to PP-OCRv3. The web view displays text with a score above 0.4. The camera feed and recognized text are visible to clients that can reach the Flask server.
- The web overlay uses a Korean-capable font. Install `fonts-nanum` if characters render as boxes.

## Accuracy-Oriented Model Guidance

The standalone program defaults to PP-OCRv4. Use `--det-model-dir` and `--rec-model-dir` to select compatible local model directories.

## Dependency Requirements

| Package | Version | Notes |
|---------|---------|-------|
| **paddlepaddle-gpu** | 3.0.0b1 ~ 3.3.0.dev | Use the matching Jetson GPU wheel from [GitHub Releases](https://github.com/Phjrab/Jetson_OCR/releases/tag/v3.3.0-jetson-orin-nano-8.7) or a compatible Jetson source build. |
| paddleocr | >=2.8.1 | OCR core library |
| **numpy** | >=1.23.0, <2.0.0 | The requirements file pins NumPy to the 1.x range. |
| **setuptools** | ==58.2.0 | **[IMPORTANT]** Latest versions cause distutils build errors on ARM. Pinned in setup script. |
| opencv-python | >=4.6.0 | Use standard version, not headless variant for Jetson. |
| Pillow | >=10.0.0 | Image processing and text overlay rendering. |
| shapely | >=2.0.0 | OCR bounding box operations. |
| pyclipper | >=1.3.0 | Text box expansion/contraction operations. |

## Troubleshooting

- **"ModuleNotFoundError: No module named 'paddle'"** → Wheel not installed. Download from [Releases](https://github.com/Phjrab/Jetson_OCR/releases) and run: `pip install ./paddlepaddle_gpu-3.3.0.dev20251226-cp310-cp310-linux_aarch64.whl`
- **"ImportError: numpy.*.so"** → NumPy 2.x detected. Run: `pip install 'numpy<2.0.0'` and reinstall paddle wheel.
- **"distutils not found"** → setuptools version mismatch. The setup script pins it to 58.2.0; if not applied, run: `pip install setuptools==58.2.0`
- **Korean text appears as boxes or garbled** → Install a Korean-capable font: `sudo apt-get install fonts-noto-cjk fonts-nanum`
- **Camera does not open** → Confirm `/dev/video0` exists and no other app is using it: `ls -l /dev/video0`

## Verification and branches

The hardware acceptance environment is a Jetson with a compatible GPU wheel, camera and Korean font. For this README update the setup script passed Bash syntax checking, both Python entry points passed syntax checks, and the published wheel's metadata was verified. Camera, GPU performance and OCR accuracy require a hardware run.

`main` is the base branch. Submit tested changes from a short-lived branch through a pull request.
