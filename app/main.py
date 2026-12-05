import os
import re
import json
import time
import uuid
import queue
import shutil
import sys
import threading
import subprocess
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

import yaml
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from starlette.concurrency import run_in_threadpool
import secrets

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
MUSE_ROOT = Path(os.getenv("MUSE_TALK_ROOT", str(PROJECT_ROOT / "MuseTalk"))).resolve()
JOBS_ROOT = Path(os.getenv("JOBS_ROOT", str(PROJECT_ROOT / "data" / "jobs"))).resolve()
JOBS_FILE = Path(os.getenv("JOBS_FILE", str(PROJECT_ROOT / "data" / "jobs.json"))).resolve()
STORE_LOCK = threading.RLock()
USER = os.getenv("LIPSYNC_USER", "ankith")
PASSWORD = os.getenv("LIPSYNC_PASSWORD", "")
MAX_VIDEO_BYTES = 250 * 1024 * 1024
MAX_AUDIO_BYTES = 60 * 1024 * 1024
MAX_MEDIA_SECONDS = 90

JOBS_ROOT.mkdir(parents=True, exist_ok=True)
USE_CUDA = os.getenv("USE_CUDA", "auto").lower()
security = HTTPBasic()
app = FastAPI(title="MuseTalk Studio", docs_url=None, redoc_url=None)
job_queue: "queue.Queue[str]" = queue.Queue()
worker_started = False


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def elapsed_seconds(started_at: str, completed_at: str) -> int:
    start = datetime.fromisoformat(started_at)
    end = datetime.fromisoformat(completed_at)
    return max(0, int((end - start).total_seconds()))


def read_store():
    if not JOBS_FILE.exists():
        return []
    try:
        payload = json.loads(JOBS_FILE.read_text(encoding="utf-8"))
        rows = payload.get("jobs", []) if isinstance(payload, dict) else payload
        if not isinstance(rows, list):
            raise ValueError("jobs.json must contain a jobs array")
        return rows
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
        raise RuntimeError(f"Cannot read job store {JOBS_FILE}: {exc}") from exc


def write_store(rows):
    JOBS_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary = JOBS_FILE.with_suffix(JOBS_FILE.suffix + ".tmp")
    temporary.write_text(json.dumps({"version": 1, "jobs": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, JOBS_FILE)


def init_store():
    with STORE_LOCK:
        rows = read_store()
        now = utcnow()
        for row in rows:
            if row.get("status") == "processing":
                row.update({"status": "failed", "stage": "Worker restarted",
                    "error": "The server restarted during this job. Please submit it again.",
                    "completed_at": row.get("completed_at") or now, "updated_at": now})
        write_store(rows)
    for row in sorted(rows, key=lambda item: item.get("created_at", "")):
        if row.get("status") == "queued":
            job_queue.put(row["id"])


def get_job(job_id: str):
    with STORE_LOCK:
        return next((dict(row) for row in read_store() if row.get("id") == job_id), None)


def update_job(job_id: str, **fields):
    fields["updated_at"] = utcnow()
    allowed = {"status", "progress", "stage", "output_path", "error", "log",
        "started_at", "completed_at", "duration_seconds", "updated_at"}
    fields = {k: v for k, v in fields.items() if k in allowed}
    if not fields:
        return
    with STORE_LOCK:
        rows = read_store()
        for row in rows:
            if row.get("id") == job_id:
                row.update(fields); write_store(rows); return


def require_auth(credentials: HTTPBasicCredentials = Depends(security)):
    user_ok = secrets.compare_digest(credentials.username.encode(), USER.encode())
    pass_ok = secrets.compare_digest(credentials.password.encode(), PASSWORD.encode())
    if not (user_ok and pass_ok):
        from fastapi import status
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Basic"},
        )
    return credentials.username


def probe_media(path: Path):
    p = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30
    )
    if p.returncode != 0:
        raise ValueError("FFprobe could not read this media file.")
    try:
        return float(p.stdout.strip())
    except ValueError:
        raise ValueError("Could not determine media duration.")


def append_log(job_id: str, line: str):
    row = get_job(job_id)
    old = (row or {}).get("log") or ""
    new = (old + line.rstrip() + "\n")[-16000:]
    update_job(job_id, log=new)


def run_job(job_id: str):
    row = get_job(job_id)
    if not row:
        return
    started_at = utcnow()
    job_dir = JOBS_ROOT / job_id
    original_video = Path(row["video_path"])
    audio_path = Path(row["audio_path"])
    normalized_video = job_dir / "video_25fps_720p.mp4"
    result_dir = job_dir / "results"
    config_path = job_dir / "inference.yaml"
    output_path = result_dir / "v15" / "output.mp4"

    try:
        update_job(
            job_id, status="processing", progress=2, stage="Checking media", error=None,
            started_at=started_at, completed_at=None, duration_seconds=None,
        )
        if not original_video.is_file():
            raise FileNotFoundError(f"Uploaded video is missing: {original_video}")
        if not audio_path.is_file():
            raise FileNotFoundError(f"Uploaded audio is missing: {audio_path}")
        if not (MUSE_ROOT / "scripts" / "inference.py").is_file():
            raise RuntimeError(f"MuseTalk inference source is missing: {MUSE_ROOT / 'scripts' / 'inference.py'}")
        if not (MUSE_ROOT / "models" / "musetalkV15" / "unet.pth").is_file():
            raise RuntimeError("MuseTalk 1.5 weights are not installed yet. Run the platform setup script.")

        video_duration = probe_media(original_video)
        audio_duration = probe_media(audio_path)
        if video_duration > MAX_MEDIA_SECONDS or audio_duration > MAX_MEDIA_SECONDS:
            raise ValueError(f"Video and audio must each be {MAX_MEDIA_SECONDS} seconds or shorter.")
        if video_duration < 1 or audio_duration < 1:
            raise ValueError("Video and audio must each be at least one second.")

        update_job(job_id, progress=7, stage="Preparing 25 FPS video")
        vf = "fps=25,scale='if(gte(iw,ih),min(iw,1280),-2)':'if(gte(ih,iw),min(ih,1280),-2)'"
        prep = subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(original_video),
             "-vf", vf, "-an", "-c:v", "libx264", "-preset", "ultrafast",
             "-crf", "18", "-pix_fmt", "yuv420p", str(normalized_video)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300
        )
        if prep.returncode != 0 or not normalized_video.exists():
            raise RuntimeError("Video normalisation failed: " + (prep.stderr[-1200:] or "unknown FFmpeg error"))

        result_dir.mkdir(parents=True, exist_ok=True)
        config = {
            "job": {
                "video_path": str(normalized_video),
                "audio_path": str(audio_path),
                "result_name": "output.mp4"
            }
        }
        config_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")

        use_cuda = USE_CUDA == "1" or (USE_CUDA == "auto" and __import__("torch").cuda.is_available())
        device_label = "CUDA GPU" if use_cuda else "CPU"
        update_job(job_id, progress=12, stage=f"Loading MuseTalk 1.5 {device_label} models")
        command = [
            sys.executable, "-u", "-m", "scripts.inference",
            "--inference_config", str(config_path),
            "--result_dir", str(result_dir),
            "--unet_model_path", str(MUSE_ROOT / "models/musetalkV15/unet.pth"),
            "--unet_config", str(MUSE_ROOT / "models/musetalkV15/musetalk.json"),
            "--whisper_dir", str(MUSE_ROOT / "models/whisper"),
            "--version", "v15",
            "--batch_size", os.getenv("MUSE_BATCH_SIZE", "1"),
            "--fps", "25",
            "--extra_margin", "10",
            "--parsing_mode", "jaw",
        ]
        env = os.environ.copy()
        env.update({
            "CUDA_VISIBLE_DEVICES": "0" if use_cuda else "",
            "OMP_NUM_THREADS": os.getenv("OMP_NUM_THREADS", "4"),
            "MKL_NUM_THREADS": "3",
            "OPENBLAS_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
        })
        proc = subprocess.Popen(
            command, cwd=str(MUSE_ROOT), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1
        )
        last_log = 0.0
        for raw in proc.stdout:
            line = raw.strip()
            if not line:
                continue
            append_log(job_id, line)
            now = time.time()
            if "Extracting frames" in line:
                update_job(job_id, progress=18, stage="Extracting video frames")
            elif "Extracting audio features" in line:
                update_job(job_id, progress=23, stage="Extracting audio features")
            elif "Extracting landmarks" in line:
                update_job(job_id, progress=28, stage="Detecting and tracking face")
            elif line.startswith("MUSE_FACE_PROGRESS:"):
                match = re.search(r"MUSE_FACE_PROGRESS:(\d+)", line)
                if match:
                    update_job(job_id, progress=min(38, max(28, int(match.group(1)))), stage="Detecting and tracking face")
            elif line.startswith("MUSE_LATENT_PROGRESS:"):
                match = re.search(r"MUSE_LATENT_PROGRESS:(\d+)", line)
                if match:
                    update_job(job_id, progress=min(48, max(38, int(match.group(1)))), stage="Encoding face regions")
            elif "Number of frames" in line:
                update_job(job_id, progress=38, stage="Preparing face frames")
            elif "Encoding face latents" in line:
                update_job(job_id, progress=38, stage="Encoding face regions")
            elif "Starting inference" in line:
                update_job(job_id, progress=48, stage="Generating lip movements")
            elif line.startswith("MUSE_PROGRESS:"):
                match = re.search(r"MUSE_PROGRESS:(\d+)", line)
                if match:
                    pct = int(match.group(1))
                    update_job(job_id, progress=min(88, max(48, pct)), stage="Generating lip movements")
            elif "STAGE: Compositing generated mouth" in line:
                update_job(job_id, progress=88, stage="Compositing generated mouth")
            elif line.startswith("MUSE_COMPOSITE_PROGRESS:"):
                match = re.search(r"MUSE_COMPOSITE_PROGRESS:(\d+)", line)
                if match:
                    update_job(job_id, progress=min(94, max(88, int(match.group(1)))), stage="Compositing generated mouth")
            elif "Padding generated images" in line:
                update_job(job_id, progress=90, stage="Compositing generated mouth")
            elif "Video generation command" in line:
                update_job(job_id, progress=94, stage="Encoding output video")
            elif "Results saved to" in line:
                update_job(job_id, progress=98, stage="Finalising output")
            if now - last_log > 12:
                last_log = now
                update_job(job_id, stage=(get_job(job_id) or {}).get("stage", "Processing"))
        return_code = proc.wait()
        if return_code != 0:
            raise RuntimeError(f"MuseTalk inference exited with code {return_code}. Check job logs.")
        if not output_path.exists() or output_path.stat().st_size < 10000:
            raise RuntimeError("MuseTalk finished without producing a valid output MP4. Check job logs.")
        # Validate that the output is a readable MP4 before marking the job complete.
        probe_media(output_path)
        completed_at = utcnow()
        update_job(
            job_id, status="completed", progress=100, stage="Completed",
            output_path=str(output_path), error=None, completed_at=completed_at,
            duration_seconds=elapsed_seconds(started_at, completed_at),
        )
    except Exception as exc:
        completed_at = utcnow()
        update_job(
            job_id, status="failed", stage="Failed", error=str(exc)[:1500],
            completed_at=completed_at,
            duration_seconds=elapsed_seconds(started_at, completed_at),
        )
        append_log(job_id, "ERROR: " + str(exc))


def worker_loop():
    while True:
        job_id = job_queue.get()
        try:
            run_job(job_id)
        finally:
            job_queue.task_done()


@app.on_event("startup")
def startup():
    global worker_started
    init_store()
    if not worker_started:
        threading.Thread(target=worker_loop, daemon=True, name="musetalk-worker").start()
        worker_started = True


@app.get("/health")
def health():
    try:
        import torch
        cuda = torch.cuda.is_available()
        device = torch.cuda.get_device_name(0) if cuda else "cpu"
    except Exception:
        cuda, device = False, "cpu"
    return {"ok": True, "service": "musetalk-studio", "cuda": cuda, "device": device, "engine": "local_gpu" if cuda else "cpu_fallback"}


@app.get("/", response_class=HTMLResponse)
def home(_: str = Depends(require_auth)):
    return HTMLResponse((APP_DIR / "index.html").read_text(encoding="utf-8"))


@app.post("/api/jobs")
async def create_job(
    video: UploadFile = File(...),
    audio: UploadFile = File(...),
    _: str = Depends(require_auth)
):
    video_ext = Path(video.filename or "").suffix.lower()
    audio_ext = Path(audio.filename or "").suffix.lower()
    if video_ext not in {".mp4", ".mov", ".mkv", ".webm"}:
        raise HTTPException(400, "Video must be MP4, MOV, MKV or WEBM.")
    if audio_ext not in {".mp3", ".wav", ".m4a", ".aac", ".ogg"}:
        raise HTTPException(400, "Audio must be MP3, WAV, M4A, AAC or OGG.")

    job_id = "ms_" + uuid.uuid4().hex[:12]
    job_dir = JOBS_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=False)
    video_path = job_dir / ("source_video" + video_ext)
    audio_path = job_dir / ("source_audio" + audio_ext)

    async def save_upload(upload: UploadFile, destination: Path, max_bytes: int):
        total = 0
        with destination.open("wb") as out:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    destination.unlink(missing_ok=True)
                    raise HTTPException(413, f"{upload.filename} exceeds the upload limit.")
                out.write(chunk)
        if total == 0:
            raise HTTPException(400, f"{upload.filename} is empty.")

    try:
        await save_upload(video, video_path, MAX_VIDEO_BYTES)
        await save_upload(audio, audio_path, MAX_AUDIO_BYTES)
        # Validate file containers before queueing.
        await run_in_threadpool(probe_media, video_path)
        await run_in_threadpool(probe_media, audio_path)
    except Exception:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise

    now = utcnow()
    with STORE_LOCK:
        rows = read_store()
        rows.append({
            "id": job_id, "status": "queued", "progress": 0,
            "stage": "Waiting for processing worker",
            "video_name": Path(video.filename).name,
            "audio_name": Path(audio.filename).name,
            "video_path": str(video_path), "audio_path": str(audio_path),
            "output_path": None, "error": None, "log": "",
            "created_at": now, "updated_at": now,
            "started_at": None, "completed_at": None, "duration_seconds": None,
        })
        write_store(rows)
    job_queue.put(job_id)
    return {"id": job_id, "status": "queued", "progress": 0}


@app.get("/api/jobs")
def list_jobs(_: str = Depends(require_auth)):
    with STORE_LOCK:
        rows = sorted(read_store(), key=lambda item: item.get("created_at", ""), reverse=True)
        return [{key: row.get(key) for key in (
            "id", "status", "progress", "stage", "video_name", "audio_name",
            "output_path", "error", "created_at", "updated_at", "started_at",
            "completed_at", "duration_seconds",
        )} for row in rows[:50]]


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str, _: str = Depends(require_auth)):
    row = get_job(job_id)
    if not row:
        raise HTTPException(404, "Job not found.")
    return {
        "id": row["id"], "status": row["status"], "progress": row["progress"],
        "stage": row["stage"], "video_name": row["video_name"],
        "audio_name": row["audio_name"], "error": row["error"],
        "created_at": row["created_at"], "started_at": row["started_at"],
        "completed_at": row["completed_at"], "duration_seconds": row["duration_seconds"],
        "result_url": f"/api/jobs/{job_id}/result" if row["status"] == "completed" else None
    }


@app.get("/api/jobs/{job_id}/result")
def job_result(job_id: str, download: bool = False, _: str = Depends(require_auth)):
    row = get_job(job_id)
    if not row or row["status"] != "completed" or not row["output_path"]:
        raise HTTPException(404, "Result is not ready.")
    path = Path(row["output_path"])
    if not path.exists():
        raise HTTPException(404, "Output file is missing.")

    filename = f"{job_id}_lipsynced.mp4"
    # Keep inline playback available for the preview, but force a real attachment
    # when the user clicks the download link.
    return FileResponse(
        path,
        media_type="video/mp4",
        filename=filename,
        content_disposition_type="attachment" if download else "inline",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/api/jobs/{job_id}/logs")
def job_logs(job_id: str, _: str = Depends(require_auth)):
    row = get_job(job_id)
    if not row:
        raise HTTPException(404, "Job not found.")
    return {"log": row["log"] or ""}


@app.get("/favicon.ico")
def favicon():
    return JSONResponse({}, status_code=204)
