# MuseTalk Studio

A local web UI for MuseTalk 1.5 video lip-sync. This bundle includes the Studio upload UI, JSON-backed job queue, progress reporting, elapsed-time display, result preview/download and MuseTalk inference source. Job records are stored in `data/jobs.json`; no SQL database server or schema setup is required.

> Neural-network checkpoints are downloaded separately. They are intentionally not committed to Git.

## GridShare GPU deployment (manual)

This is a manual deployment workflow. You rent and stop the GPU yourself in the GridShare website; this repository does not call the GridShare API or manage rentals.

### Launch the GridShare machine

1. In GridShare, launch the **PyTorch + Jupyter** template with one NVIDIA GPU.
2. In the instance's exposed/public ports setting, include **8890** (Jupyter uses 8888; MuseTalk Studio uses 8890).
3. Open the machine's browser terminal or SSH terminal.
4. Clone the repository in `/workspace` so the project files are included in GridShare's workspace persistence:
   ```bash
   cd /workspace
   git clone https://github.com/notankith/musetalk-studio.git
   cd musetalk-studio
   ```
   If you already cloned it elsewhere on the current machine, you can update that clone with `git pull` instead.

### Install and start

Run these commands from the repository root:

```bash
chmod +x setup_gridshare.sh start_gridshare.sh stop_gridshare.sh
./setup_gridshare.sh
./start_gridshare.sh
```

The setup script creates an isolated Python 3.10 environment, installs the pinned CUDA 11.8 PyTorch 2.0.1 stack and MuseTalk/OpenMMLab dependencies, verifies that the assigned NVIDIA GPU is visible, downloads the required MuseTalk 1.5 model weights, and prompts you to create a Studio login. It does not install or configure the GridShare API.

The startup script runs the web app in the background on `0.0.0.0:8890`. It stores logs in `logs/studio.log`. Use `tail -f logs/studio.log` to inspect them and `./stop_gridshare.sh` to stop the app (this does not stop or terminate the GridShare rental).

### Open the public Studio link

GridShare port links use this format:

```
https://relay.gridshare.in/proxy/INSTANCE_ID/8890/
```

Replace `INSTANCE_ID` with the instance ID shown in the GridShare dashboard. Port **8890 must be exposed on the instance** or the proxy link will not work. Sign in using the username and password you created during setup.

### Notes

- The GridShare machine must have an NVIDIA GPU assigned and expose `nvidia-smi`.
- Python 3.10 is required for this pinned dependency stack.
- Model weights are downloaded onto the instance during setup. They are not committed to Git.
- Keep the repository under `/workspace` if you want its ordinary files to survive stopping/resuming the instance. GridShare's default workspace persistence may exclude large model files, so the setup script may need to download weights again on a fresh machine.
- When finished, run `./stop_gridshare.sh` and then stop the rented GPU from the GridShare website to stop billing.
- This is a test deployment. Do not treat the public proxy URL as a hardened production deployment.

## Windows NVIDIA GPU install

### Requirements
- Windows 10/11 64-bit
- NVIDIA GPU and a current NVIDIA driver
- Python 3.10.x 64-bit (this pinned dependency stack is not intended for Python 3.12)
- Git for Windows
- FFmpeg available in PATH
- Allow at least 15 GB free disk space for dependencies, weights, caches and jobs. More is useful.

### Install
1. Install Python 3.10 x64 and Git for Windows.
2. Install FFmpeg, for example: `winget install Gyan.FFmpeg`. Close and reopen Command Prompt afterwards.
3. Clone the repository:
   ```bat
   git clone https://github.com/notankith/musetalk-studio.git
   cd musetalk-studio
   ```
4. Run `setup_windows.bat`. It creates a virtual environment, installs CUDA-enabled PyTorch and the pinned MuseTalk dependencies, then attempts the MMLab compiled packages. If the MMCV step fails on that Windows/Python combination, use the official OpenMMLab wheel instructions for the exact installed PyTorch/CUDA/Python tuple; do not replace MMCV with a random version.
5. Edit `.env` and set a private `LIPSYNC_PASSWORD`.
6. Run `start_windows.bat`.
7. Open http://127.0.0.1:8890 and sign in using the username and password from `.env`.

### Verify GPU
The setup script prints the PyTorch version, CUDA availability and detected GPU. If CUDA is unavailable:
- update the NVIDIA driver;
- run `nvidia-smi` in Command Prompt;
- activate `.venv` and run `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.

The backend selects CUDA automatically when PyTorch detects it. Set `USE_CUDA=0` to force CPU.

## Usage
Upload a source video and replacement audio. The UI accepts video up to 250 MB and audio up to 60 MB. Each file must be no longer than 90 seconds. Jobs run sequentially; completed outputs can be previewed and downloaded from the job panel.

For best results, use a single clearly visible, front-facing person with a well-lit, unobstructed mouth.

## Pinned environment
The installer follows the upstream MuseTalk baseline: Python 3.10, PyTorch 2.0.1 / torchvision 0.15.2 / torchaudio 2.0.2 with CUDA 11.8 wheels, MuseTalk requirements, and MMLab (mmengine, mmcv 2.0.1, mmdet 3.1.0, mmpose 1.1.0). Upstream documents these versions, but Windows wheels for compiled MMCV can be platform-sensitive. The Windows installer has not been validated end-to-end on every RTX laptop. For RTX 50-series GPUs, the CUDA 11.8 / PyTorch 2.0.1 stack may not support the GPU architecture; use a newer upstream-supported PyTorch/CUDA combination and compatible OpenMMLab builds instead. See the upstream installation notes: https://github.com/TMElyralab/MuseTalk#installation.

## Project layout
- `app/`: FastAPI backend and Studio web UI
- `MuseTalk/`: MuseTalk inference code and configs
- `setup_windows.bat`: Windows CUDA installation and model setup
- `start_windows.bat`: start the local web UI
- `data/`: runtime uploads, jobs, outputs and JSON job store (created automatically, ignored by Git)

## Security and privacy
- The Windows launcher binds to `127.0.0.1`, so the UI is local to that PC by default.
- Change `LIPSYNC_PASSWORD` in `.env`.
- Do not expose the service to the public internet without TLS and stronger deployment hardening.
- Uploaded media and generated outputs stay in the local `data/` directory.

## Model weights and licensing
The checkpoint files are not committed. `MuseTalk/download_weights.bat` fetches them from their upstream publishers. Review the model cards, notices and licenses for all upstream models before commercial use. MuseTalk code is MIT-licensed, but third-party model weights can have separate terms.

## Upstream
MuseTalk: https://github.com/TMElyralab/MuseTalk
