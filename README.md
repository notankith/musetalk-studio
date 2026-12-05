# MuseTalk Studio

A local web interface for MuseTalk 1.5 video lip-sync. The Studio provides uploads, a JSON-backed job queue, progress reporting, output preview/download, and MuseTalk inference.

Model checkpoints are downloaded separately and are never committed to Git. All checkpoint paths are relative to the bundled `MuseTalk/` directory.

## Supported environment

- Python **3.10.x** (64-bit on Windows)
- NVIDIA GPU with a working driver for GPU inference
- CUDA-enabled PyTorch **2.0.1 + CUDA 11.8** (torchvision 0.15.2, torchaudio 2.0.2)
- MuseTalk dependency versions pinned in `MuseTalk/requirements.txt`
- OpenMMLab: mmengine, mmcv 2.0.1, mmdet 3.1.0, mmpose 1.1.0
- FFmpeg and FFprobe available on PATH

Python 3.12 is not supported by this pinned environment. The installers intentionally do not upgrade Hugging Face Hub to an unpinned latest release: `huggingface_hub==0.30.2` is pinned alongside Transformers 4.39.2.

## Windows 10/11 NVIDIA setup

1. Install Python 3.10 x64, Git for Windows, and an up-to-date NVIDIA driver.
2. Install FFmpeg and reopen Command Prompt:
   ```bat
   winget install Gyan.FFmpeg
   ```
3. Clone the repository and enter its root:
   ```bat
   git clone https://github.com/notankith/musetalk-studio.git
   cd musetalk-studio
   ```
4. Run:
   ```bat
   setup_windows.bat
   ```
5. Set a private `LIPSYNC_PASSWORD` in `.env`.
6. Start:
   ```bat
   start_windows.bat
   ```
7. Open http://127.0.0.1:8890.

The Windows installer creates `.venv`, installs the pinned CUDA PyTorch and OpenMMLab stack, downloads all required checkpoints into `MuseTalk\models\`, and validates model sizes, Python modules, FFmpeg, and CUDA before declaring success.

## Ubuntu NVIDIA setup

On Ubuntu with an NVIDIA driver already installed:

```bash
sudo apt-get update
sudo apt-get install -y git curl python3.10 python3.10-venv ffmpeg
git clone https://github.com/notankith/musetalk-studio.git
cd musetalk-studio
chmod +x setup_gridshare.sh start_gridshare.sh stop_gridshare.sh
./setup_gridshare.sh
./start_gridshare.sh
```

The setup script installs the same pinned Python/CUDA/MuseTalk dependencies and downloads the same model manifest as Windows. It validates the GPU and every required checkpoint before completing. On a remote GPU host, expose port 8890 in the provider's firewall/proxy settings.

For GridShare, use the PyTorch + Jupyter template with an NVIDIA GPU, expose port 8890, and clone under `/workspace` if that is the persistent workspace.

## Model manifest and validation

The shared validator is `scripts/validate_install.py`. It checks the exact model paths under `MuseTalk/models/`, minimum file sizes, JSON configs, Python modules, FFmpeg/FFprobe, PyTorch, and CUDA. Both installers run it before reporting success; both launchers run it again before starting the server.

Required checkpoints:

- `MuseTalk/models/musetalkV15/unet.pth` and `musetalk.json`
- `MuseTalk/models/sd-vae/config.json` and `diffusion_pytorch_model.bin`
- `MuseTalk/models/whisper/config.json`, `pytorch_model.bin`, `preprocessor_config.json`
- `MuseTalk/models/dwpose/dw-ll_ucoco_384.pth`
- `MuseTalk/models/face-parse-bisent/79999_iter.pth`
- `MuseTalk/models/face-parse-bisent/resnet18-5c106cde.pth`

The SD VAE safetensors file is downloaded when available to avoid fallback warnings; the required BIN checkpoint remains the compatibility fallback.

## Runtime

- Windows binds to `127.0.0.1:8890`.
- Ubuntu launcher binds to `0.0.0.0:8890`; expose it only through a trusted network or secured proxy.
- Job data and uploads are stored under `data/`.
- Set `USE_CUDA=0` only when intentionally forcing CPU inference.
- Ubuntu logs: `tail -f logs/studio.log`; stop the app with `./stop_gridshare.sh`. Stopping the app does not stop a rented GPU instance.

## Troubleshooting

- **Missing face parser checkpoint:** rerun the platform setup script. Both face parser files are part of the mandatory model manifest.
- **`huggingface-cli` missing:** activate `.venv` and rerun the setup script; do not install an unpinned latest Hugging Face Hub.
- **CUDA unavailable:** check `nvidia-smi`, update the NVIDIA driver, then rerun setup validation.
- **MMCV installation fails on Windows:** compiled MMCV wheels are sensitive to the Python/PyTorch/CUDA tuple. Use the OpenMMLab wheel matching the pinned tuple; do not randomly upgrade torch or mmcv.
- **Incomplete downloads:** setup validates minimum checkpoint sizes and stops rather than allowing inference to fail later.

## Project layout

- `app/`: FastAPI backend and Studio UI
- `MuseTalk/`: upstream inference code, configs, and downloaded model weights
- `scripts/validate_install.py`: shared cross-platform environment/model validator
- `setup_windows.bat`, `start_windows.bat`: Windows installer and launcher
- `setup_gridshare.sh`, `start_gridshare.sh`: Ubuntu NVIDIA installer and launcher
- `data/`: runtime data, caches, uploads, jobs, and outputs (ignored by Git)

## Licensing

MuseTalk source is MIT-licensed. Third-party model checkpoints may have separate licenses and usage restrictions. Review the upstream model cards and notices before commercial use.

Upstream: https://github.com/TMElyralab/MuseTalk


## Cross-platform inference subprocess handling

The Studio worker launches MuseTalk with an argument list (never through a shell), sets the working directory to the MuseTalk source root, and forces UTF-8 Python standard streams using `PYTHONUTF8=1` and `PYTHONIOENCODING=utf-8`. Captured inference output is decoded as UTF-8 with replacement for malformed bytes, preventing Windows cp1252 encoding failures from crashing an otherwise successful inference. FFmpeg/FFprobe output uses the same safe decoding. Uploaded video and audio paths are checked before media processing; generated inference YAML is written as UTF-8 with Unicode enabled.

Both platform launchers set the UTF-8 environment variables as a second layer of protection. The same behavior is covered by the cross-platform CI contract tests.
