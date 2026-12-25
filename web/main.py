"""
Minimal FastAPI web UI server for MiniMax-H3 Fast C++.
Connects directly to the Modal `@app.server` GPU worker (`H3Server`) over persistent HTTP/2
framed binary streaming (zero base64) and forwards live progress to the browser via SSE.

Run locally:
  cp .env.example .env   # set H3_WORKER_URL and H3_WORKER_TOKEN
  pip install -r requirements.txt
  uvicorn main:app --host 127.0.0.1 --port 8080
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import secrets
import sqlite3
import struct
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from PIL import Image, ImageOps

APP_DIR = Path(__file__).resolve().parent
ENV_FILE = APP_DIR / ".env"
if ENV_FILE.exists():
    for raw in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())

DATA_DIR = Path(os.environ.get("H3_DATA_DIR", str(APP_DIR / "data")))
VIDEOS_DIR = DATA_DIR / "videos"
UPLOADS_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "jobs.db"

MODAL_APP_NAME = os.environ.get("H3_MODAL_APP", "minimax-h3-fast-worker")
MODAL_SERVER_NAME = os.environ.get("H3_MODAL_SERVER", "H3Server")
WARM_WINDOW_SECONDS = 42.0  # matches scaledown_window=45 on Modal

# Frame counts aligned to MiniMax-H3's 17n+5 temporal structure at 24 fps
DURATION_PRESETS = {
    "2s": 56,    # 2.33s
    "5s": 124,   # 5.17s
    "7s": 175,   # 7.29s
    "10s": 243,  # 10.13s
}

RES_AREA = {
    "480p": 864 * 480,
    "720p": 1280 * 704,
}

ASPECT_RATIOS = {
    "16:9": (16, 9),
    "9:16": (9, 16),
    "1:1": (1, 1),
    "4:3": (4, 3),
    "3:4": (3, 4),
}

_worker_url_lock = threading.Lock()
_cached_worker_url: str | None = os.environ.get("H3_WORKER_URL") or None
_worker_http_client = httpx.Client(
    http2=True,
    limits=httpx.Limits(max_connections=12, max_keepalive_connections=4, keepalive_expiry=120.0),
    timeout=httpx.Timeout(connect=30.0, read=600.0, write=60.0, pool=30.0),
)


def get_worker_url() -> str:
    global _cached_worker_url
    if _cached_worker_url:
        return _cached_worker_url.rstrip("/")
    with _worker_url_lock:
        if _cached_worker_url:
            return _cached_worker_url.rstrip("/")
        import modal

        srv = modal.Server.from_name(MODAL_APP_NAME, MODAL_SERVER_NAME)
        url = srv.get_url()
        if not url:
            raise RuntimeError(f"Could not resolve Modal Server URL for {MODAL_APP_NAME}/{MODAL_SERVER_NAME}.")
        _cached_worker_url = url.rstrip("/")
        return _cached_worker_url


def _worker_headers() -> dict[str, str]:
    tok = os.environ.get("H3_WORKER_TOKEN", "")
    return {"X-H3-Token": tok} if tok else {}


def _snap32(v: float, lo: int = 320, hi: int = 1344) -> int:
    iv = int(round(v / 32.0)) * 32
    return max(lo, min(hi, iv))


def compute_dimensions(resolution: str, aspect_ratio: str, img_size: tuple[int, int] | None) -> tuple[int, int]:
    area = RES_AREA.get(resolution, RES_AREA["480p"])
    if aspect_ratio == "auto":
        rw, rh = img_size if (img_size and img_size[0] > 0 and img_size[1] > 0) else (16, 9)
    else:
        rw, rh = ASPECT_RATIOS.get(aspect_ratio, (16, 9))
    ratio = max(0.45, min(2.2, rw / rh))
    h = (area / ratio) ** 0.5
    w = h * ratio
    return _snap32(w), _snap32(h)


def align_frames(requested: int) -> int:
    requested = max(5, min(362, int(requested)))
    if requested <= 5:
        return 5
    rem = (requested - 5) % 17
    return requested if rem == 0 else min(362, requested + (17 - rem))


# ---------------- SQLite persistence ----------------

_db_lock = threading.Lock()


def init_db() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    with _db_lock, sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                mode TEXT NOT NULL,
                prompt TEXT NOT NULL,
                negative_prompt TEXT NOT NULL DEFAULT '',
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                video_frames INTEGER NOT NULL,
                fps INTEGER NOT NULL DEFAULT 24,
                steps INTEGER NOT NULL,
                seed INTEGER NOT NULL DEFAULT -1,
                flow_shift REAL NOT NULL DEFAULT 12.0,
                sample_method TEXT NOT NULL DEFAULT 'euler',
                input_image TEXT,
                output_video TEXT,
                stage TEXT NOT NULL DEFAULT 'queued',
                label TEXT NOT NULL DEFAULT 'Queued...',
                percent INTEGER NOT NULL DEFAULT 0,
                step INTEGER NOT NULL DEFAULT 0,
                total_steps INTEGER NOT NULL DEFAULT 2,
                elapsed_s REAL NOT NULL DEFAULT 0,
                eta_s REAL,
                sec_per_step REAL,
                gen_seconds REAL,
                cold_start_seconds REAL,
                was_cold INTEGER DEFAULT 0,
                gpu TEXT,
                error TEXT,
                created_at REAL NOT NULL,
                completed_at REAL
            )
            """
        )
        conn.execute(
            """
            UPDATE jobs
            SET status = 'failed', stage = 'error',
                label = 'Interrupted by server restart',
                error = 'Server restarted while job was running',
                completed_at = ?
            WHERE status IN ('queued', 'running')
            """,
            (time.time(),),
        )
        conn.commit()


def db_insert_job(job: dict[str, Any]) -> None:
    cols = list(job.keys())
    with _db_lock, sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            f"INSERT INTO jobs ({','.join(cols)}) VALUES ({','.join('?' for _ in cols)})",
            [job[c] for c in cols],
        )
        conn.commit()


def db_update_job(job_id: str, **fields: Any) -> None:
    if not fields:
        return
    sets = ",".join(f"{k}=?" for k in fields)
    with _db_lock, sqlite3.connect(DB_PATH) as conn:
        conn.execute(f"UPDATE jobs SET {sets} WHERE id=?", list(fields.values()) + [job_id])
        conn.commit()


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["video_url"] = f"/media/videos/{d['output_video']}" if d.get("output_video") else None
    d["input_image_url"] = f"/media/uploads/{d['input_image']}" if d.get("input_image") else None
    d["duration_s"] = round(d["video_frames"] / max(1, d.get("fps") or 24), 1)
    return d


def db_get_job(job_id: str) -> dict[str, Any] | None:
    with _db_lock, sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return _row_to_dict(row) if row else None


def db_list_jobs(limit: int = 40) -> list[dict[str, Any]]:
    with _db_lock, sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [_row_to_dict(r) for r in rows]


def db_delete_job(job_id: str) -> dict[str, Any] | None:
    job = db_get_job(job_id)
    if not job:
        return None
    with _db_lock, sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM jobs WHERE id=?", (job_id,))
        conn.commit()
    return job


# ---------------- Live SSE pub/sub ----------------

_subscribers: dict[str, list[asyncio.Queue[dict[str, Any]]]] = {}
_main_loop: asyncio.AbstractEventLoop | None = None
_gpu_last_active: float = 0.0
_gpu_last_name: str = "NVIDIA RTX PRO 6000 Blackwell (96 GB)"
_gpu_warming: bool = False


def _publish(job_id: str, payload: dict[str, Any]) -> None:
    loop = _main_loop
    if loop is None:
        return

    def _deliver() -> None:
        for q in list(_subscribers.get(job_id, [])):
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                pass

    loop.call_soon_threadsafe(_deliver)


def _iter_framed_stream(response: httpx.Response):
    """Parse length-prefixed binary frames: [1B kind][4B uint32_be len][payload]."""
    buf = bytearray()
    for chunk in response.iter_bytes(chunk_size=65536):
        if not chunk:
            continue
        buf.extend(chunk)
        while len(buf) >= 5:
            kind = bytes(buf[0:1])
            plen = struct.unpack(">I", buf[1:5])[0]
            if len(buf) < 5 + plen:
                break
            payload = bytes(buf[5 : 5 + plen])
            del buf[: 5 + plen]
            yield kind, payload


def _wait_worker_ready(client: httpx.Client, worker_url: str, max_wait_s: float = 260.0) -> dict[str, Any]:
    deadline = time.monotonic() + max_wait_s
    last_err = "GPU worker unavailable"
    while time.monotonic() < deadline:
        try:
            r = client.get(f"{worker_url}/v1/health", headers=_worker_headers(), timeout=15.0)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (502, 503, 504):
                last_err = f"HTTP {r.status_code}: {r.text[:120]}"
            else:
                raise RuntimeError(f"Worker health HTTP {r.status_code}: {r.text[:300]}")
        except httpx.HTTPError as exc:
            last_err = str(exc)
        time.sleep(1.5)
    raise RuntimeError(f"Timed out waiting for GPU worker ({max_wait_s:.0f}s): {last_err}")


def _run_worker_job_thread(
    job_id: str,
    prompt: str,
    negative_prompt: str,
    init_image_b64: str | None,
    width: int,
    height: int,
    video_frames: int,
    steps: int,
    seed: int,
    flow_shift: float,
    sample_method: str,
    no_audio: bool,
) -> None:
    global _gpu_last_active, _gpu_last_name

    t_start = time.monotonic()
    first_event_received = threading.Event()
    stop_heartbeat = threading.Event()

    def _cold_start_heartbeat() -> None:
        likely_warm = (time.time() - _gpu_last_active) < WARM_WINDOW_SECONDS
        while not first_event_received.is_set() and not stop_heartbeat.is_set():
            el = round(time.monotonic() - t_start, 1)
            if likely_warm and el < 6:
                label = f"Connecting to warm GPU ({el:.0f}s)..."
                pct = min(8, 2 + int(el))
            elif el < 15:
                label = f"Waking up RTX PRO 6000 ({el:.0f}s)..."
                pct = min(8, 2 + int(el * 0.4))
            else:
                label = f"Restoring GPU Memory Snapshot ({el:.0f}s)..."
                pct = min(14, 6 + int((el - 15) * 0.25))
            db_update_job(job_id, status="running", stage="booting", label=label, percent=pct, elapsed_s=el)
            _publish(
                job_id,
                {
                    "type": "progress",
                    "job_id": job_id,
                    "status": "running",
                    "stage": "booting",
                    "label": label,
                    "percent": pct,
                    "step": 0,
                    "total_steps": steps,
                    "elapsed_s": el,
                    "eta_s": None,
                    "sec_per_step": None,
                    "gpu": _gpu_last_name,
                },
            )
            stop_heartbeat.wait(1.0)

    threading.Thread(target=_cold_start_heartbeat, daemon=True).start()

    try:
        worker_url = get_worker_url()
        req_body: dict[str, Any] = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "init_image_b64": init_image_b64,
            "width": width,
            "height": height,
            "video_frames": video_frames,
            "steps": steps,
            "seed": seed,
            "flow_shift": flow_shift,
            "sample_method": sample_method,
            "no_audio": no_audio,
        }

        mp4_bytes: bytes = b""
        got_done = False
        client = _worker_http_client

        if (time.time() - _gpu_last_active) >= WARM_WINDOW_SECONDS:
            hinfo = _wait_worker_ready(client, worker_url)
            if hinfo.get("gpu"):
                _gpu_last_name = hinfo["gpu"]
            _gpu_last_active = time.time()

        for attempt in range(2):
            with client.stream("POST", f"{worker_url}/v1/generate", headers=_worker_headers(), json=req_body) as resp:
                if resp.status_code in (502, 503, 504) and attempt == 0:
                    _ = resp.read()
                    hinfo = _wait_worker_ready(client, worker_url)
                    if hinfo.get("gpu"):
                        _gpu_last_name = hinfo["gpu"]
                    _gpu_last_active = time.time()
                    continue
                if resp.status_code != 200:
                    err_body = resp.read().decode("utf-8", errors="replace")[:1000]
                    raise RuntimeError(f"Worker HTTP {resp.status_code}: {err_body}")

                for kind, payload in _iter_framed_stream(resp):
                    first_event_received.set()
                    total_el = round(time.monotonic() - t_start, 1)
                    _gpu_last_active = time.time()

                    if kind == b"P":
                        ev = json.loads(payload.decode("utf-8"))
                        if ev.get("gpu"):
                            _gpu_last_name = ev["gpu"]
                        db_update_job(
                            job_id,
                            status="running",
                            stage=ev.get("stage", "running"),
                            label=ev.get("label", "Generating..."),
                            percent=int(ev.get("percent", 10)),
                            step=int(ev.get("step", 0)),
                            total_steps=int(ev.get("total_steps", steps)),
                            elapsed_s=total_el,
                            eta_s=ev.get("eta_s"),
                            sec_per_step=ev.get("sec_per_step"),
                            gpu=ev.get("gpu", _gpu_last_name),
                            was_cold=1 if ev.get("was_cold") else 0,
                            cold_start_seconds=ev.get("cold_start_seconds") or 0.0,
                        )
                        _publish(
                            job_id,
                            {
                                "type": "progress",
                                "job_id": job_id,
                                "status": "running",
                                "stage": ev.get("stage", "running"),
                                "label": ev.get("label", ""),
                                "percent": int(ev.get("percent", 10)),
                                "step": int(ev.get("step", 0)),
                                "total_steps": int(ev.get("total_steps", steps)),
                                "elapsed_s": total_el,
                                "eta_s": ev.get("eta_s"),
                                "sec_per_step": ev.get("sec_per_step"),
                                "gpu": ev.get("gpu", _gpu_last_name),
                                "was_cold": bool(ev.get("was_cold")),
                            },
                        )
                    elif kind == b"V":
                        mp4_bytes = payload
                    elif kind == b"D":
                        got_done = True
                        meta = json.loads(payload.decode("utf-8"))
                        if not mp4_bytes:
                            raise RuntimeError("Worker returned an empty video payload.")

                        out_name = f"{job_id}.mp4"
                        out_path = VIDEOS_DIR / out_name
                        tmp_path = VIDEOS_DIR / f".{job_id}.mp4.tmp"
                        tmp_path.write_bytes(mp4_bytes)
                        tmp_path.replace(out_path)

                        gen_s = float(meta.get("gen_seconds") or total_el)
                        cold_s = float(meta.get("cold_start_seconds") or 0.0)
                        if meta.get("gpu"):
                            _gpu_last_name = meta["gpu"]

                        db_update_job(
                            job_id,
                            status="completed",
                            output_video=out_name,
                            width=int(meta.get("width") or width),
                            height=int(meta.get("height") or height),
                            video_frames=int(meta.get("frame_count") or video_frames),
                            fps=int(meta.get("fps") or 24),
                            stage="done",
                            label=f"Done in {gen_s:.1f}s ({len(mp4_bytes) / 1e6:.1f} MB)",
                            percent=100,
                            step=steps,
                            total_steps=steps,
                            elapsed_s=total_el,
                            eta_s=0.0,
                            gen_seconds=gen_s,
                            cold_start_seconds=cold_s,
                            was_cold=1 if meta.get("was_cold") else 0,
                            gpu=_gpu_last_name,
                            completed_at=time.time(),
                        )
                        job_dict = db_get_job(job_id) or {}
                        _publish(
                            job_id,
                            {
                                "type": "done",
                                "job_id": job_id,
                                "status": "completed",
                                "stage": "done",
                                "label": job_dict.get("label", "Done"),
                                "percent": 100,
                                "elapsed_s": total_el,
                                "gen_seconds": gen_s,
                                "cold_start_seconds": cold_s,
                                "video_url": f"/media/videos/{out_name}",
                                "job": job_dict,
                            },
                        )
                        break
                    elif kind == b"E":
                        err = json.loads(payload.decode("utf-8"))
                        raise RuntimeError(err.get("error") or "Unknown GPU worker error")
                break

        if not got_done:
            raise RuntimeError("Worker HTTP stream closed before completion.")

    except Exception as exc:
        err_msg = str(exc)
        el = round(time.monotonic() - t_start, 1)
        db_update_job(
            job_id,
            status="failed",
            stage="error",
            label="Generation failed",
            error=err_msg[:2000],
            elapsed_s=el,
            completed_at=time.time(),
        )
        _publish(
            job_id,
            {
                "type": "error",
                "job_id": job_id,
                "status": "failed",
                "stage": "error",
                "label": "Generation failed",
                "error": err_msg[:1500],
                "elapsed_s": el,
            },
        )
    finally:
        stop_heartbeat.set()


# ---------------- FastAPI application ----------------


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _main_loop
    _main_loop = asyncio.get_running_loop()
    init_db()
    yield


app = FastAPI(title="MiniMax-H3 Fast C++ Studio", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    html_path = APP_DIR / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"), headers={"Cache-Control": "no-cache"})


@app.get("/api/info")
async def api_info() -> dict[str, Any]:
    warm_age = time.time() - _gpu_last_active if _gpu_last_active > 0 else None
    return {
        "ok": True,
        "engine": "stable-diffusion.cpp (CUTLASS INT8 ConvRot + Sol-Attn + Fused Sol-VAE QKV/INT8 + 37ms BigVGAN + Parallel Streams)",
        "model": "MiniMax-H3 20B + Lakonik/pi-H3 1.5 (2-step)",
        "gpu": _gpu_last_name,
        "gpu_likely_warm": warm_age is not None and warm_age < WARM_WINDOW_SECONDS,
        "gpu_warming": _gpu_warming,
        "gpu_last_active_s_ago": round(warm_age, 1) if warm_age is not None else None,
        "durations": DURATION_PRESETS,
    }


@app.post("/api/warmup")
async def api_warmup() -> dict[str, Any]:
    global _gpu_warming
    if _gpu_warming:
        return {"ok": True, "status": "warming"}

    def _do_warm() -> None:
        global _gpu_last_active, _gpu_last_name, _gpu_warming
        try:
            url = get_worker_url()
            res = _wait_worker_ready(_worker_http_client, url, max_wait_s=260.0)
            _gpu_last_active = time.time()
            if res.get("gpu"):
                _gpu_last_name = res["gpu"]
        except Exception as exc:
            print(f"[warmup] error: {exc}", flush=True)
        finally:
            _gpu_warming = False

    _gpu_warming = True
    threading.Thread(target=_do_warm, daemon=True).start()
    return {"ok": True, "status": "warming"}


@app.post("/api/generate")
async def api_generate(
    prompt: str = Form(...),
    negative_prompt: str = Form(""),
    duration: str = Form("5s"),
    resolution: str = Form("480p"),
    aspect_ratio: str = Form("auto"),
    steps: int = Form(2),
    seed: int = Form(-1),
    flow_shift: float = Form(12.0),
    sample_method: str = Form("euler"),
    no_audio: str = Form("0"),
    image: UploadFile | None = File(None),
) -> JSONResponse:
    prompt_clean = prompt.strip()
    if not prompt_clean:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    steps = max(2, min(20, int(steps)))
    if sample_method not in ("euler", "lcm", "euler_a", "dpm++2m"):
        sample_method = "euler"
    skip_audio = str(no_audio).strip().lower() in ("1", "true", "yes", "on")

    if duration in DURATION_PRESETS:
        video_frames = DURATION_PRESETS[duration]
    else:
        try:
            video_frames = align_frames(int(float(duration) * 24))
        except Exception:
            video_frames = DURATION_PRESETS["5s"]

    job_id = time.strftime("%Y%m%d_%H%M%S_") + secrets.token_hex(4)

    init_image_b64: str | None = None
    saved_upload_name: str | None = None

    if image is not None and image.filename:
        raw_bytes = await image.read()
        if len(raw_bytes) > 25 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="Image too large (max 25 MB).")
        try:
            im = Image.open(io.BytesIO(raw_bytes))
            im = ImageOps.exif_transpose(im).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image: {exc}")

        width, height = compute_dimensions(resolution, aspect_ratio, im.size)
        im_fitted = ImageOps.fit(im, (width, height), method=Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im_fitted.save(buf, format="PNG")
        png_bytes = buf.getvalue()

        saved_upload_name = f"{job_id}.png"
        (UPLOADS_DIR / saved_upload_name).write_bytes(png_bytes)
        init_image_b64 = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
        mode = "i2va"
    else:
        mode = "t2va"
        width, height = compute_dimensions(resolution, aspect_ratio, None)

    job_row = {
        "id": job_id,
        "status": "queued",
        "mode": mode,
        "prompt": prompt_clean,
        "negative_prompt": negative_prompt.strip(),
        "width": width,
        "height": height,
        "video_frames": video_frames,
        "fps": 24,
        "steps": steps,
        "seed": int(seed),
        "flow_shift": float(flow_shift),
        "sample_method": sample_method,
        "input_image": saved_upload_name,
        "output_video": None,
        "stage": "queued",
        "label": "Starting generation...",
        "percent": 1,
        "step": 0,
        "total_steps": steps,
        "elapsed_s": 0.0,
        "eta_s": None,
        "sec_per_step": None,
        "gen_seconds": None,
        "cold_start_seconds": None,
        "was_cold": 0,
        "gpu": _gpu_last_name,
        "error": None,
        "created_at": time.time(),
        "completed_at": None,
    }
    db_insert_job(job_row)

    threading.Thread(
        target=_run_worker_job_thread,
        args=(
            job_id,
            prompt_clean,
            negative_prompt.strip(),
            init_image_b64,
            width,
            height,
            video_frames,
            steps,
            int(seed),
            float(flow_shift),
            sample_method,
            skip_audio,
        ),
        daemon=True,
    ).start()

    return JSONResponse({"job_id": job_id, "job": db_get_job(job_id)})


@app.get("/api/jobs")
async def api_jobs(limit: int = 40) -> dict[str, Any]:
    return {"jobs": db_list_jobs(limit=max(1, min(100, limit)))}


@app.get("/api/jobs/{job_id}")
async def api_job(job_id: str) -> dict[str, Any]:
    job = db_get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"job": job}


@app.delete("/api/jobs/{job_id}")
async def api_delete_job(job_id: str) -> dict[str, Any]:
    job = db_delete_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.get("output_video"):
        (VIDEOS_DIR / job["output_video"]).unlink(missing_ok=True)
    if job.get("input_image"):
        (UPLOADS_DIR / job["input_image"]).unlink(missing_ok=True)
    return {"ok": True}


@app.get("/api/jobs/{job_id}/events")
async def api_job_events(job_id: str, request: Request) -> StreamingResponse:
    job = db_get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    async def event_stream():
        current = db_get_job(job_id)
        if not current:
            return
        if current["status"] == "completed":
            yield f"data: {json.dumps({'type': 'done', 'job_id': job_id, 'status': 'completed', 'stage': 'done', 'label': current['label'], 'percent': 100, 'video_url': current['video_url'], 'job': current})}\n\n"
            return
        if current["status"] == "failed":
            yield f"data: {json.dumps({'type': 'error', 'job_id': job_id, 'status': 'failed', 'stage': 'error', 'label': current['label'], 'error': current['error']})}\n\n"
            return

        yield f"data: {json.dumps({'type': 'progress', 'job_id': job_id, 'status': current['status'], 'stage': current['stage'], 'label': current['label'], 'percent': current['percent'], 'step': current['step'], 'total_steps': current['total_steps'], 'elapsed_s': current['elapsed_s'], 'eta_s': current['eta_s'], 'sec_per_step': current['sec_per_step'], 'gpu': current['gpu']})}\n\n"

        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=64)
        _subscribers.setdefault(job_id, []).append(q)
        try:
            while True:
                if await request.is_disconnected():
                    break
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield f"data: {json.dumps(ev)}\n\n"
                    if ev.get("type") in ("done", "error"):
                        break
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    fresh = db_get_job(job_id)
                    if fresh and fresh["status"] in ("completed", "failed"):
                        if fresh["status"] == "completed":
                            yield f"data: {json.dumps({'type': 'done', 'job_id': job_id, 'status': 'completed', 'video_url': fresh['video_url'], 'job': fresh})}\n\n"
                        else:
                            yield f"data: {json.dumps({'type': 'error', 'job_id': job_id, 'status': 'failed', 'error': fresh['error']})}\n\n"
                        break
        finally:
            subs = _subscribers.get(job_id)
            if subs and q in subs:
                subs.remove(q)
            if subs == []:
                _subscribers.pop(job_id, None)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


@app.get("/media/videos/{filename}")
async def media_video(filename: str) -> FileResponse:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    p = VIDEOS_DIR / filename
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Video not found")
    return FileResponse(p, media_type="video/mp4", filename=filename)


@app.get("/media/uploads/{filename}")
async def media_upload(filename: str) -> FileResponse:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    p = UPLOADS_DIR / filename
    if not p.is_file():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(p, media_type="image/png")
