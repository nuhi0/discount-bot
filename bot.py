import os, time, base64, subprocess, requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from fastapi import FastAPI, Request, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from apify_client import ApifyClient
from google import genai
from google.genai import types

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
APIFY_TOKEN = os.getenv("APIFY_API_TOKEN")
APIFY_ACTOR = os.getenv("APIFY_ACTOR_ID", "clockworks~tiktok-scraper")
LOVABLE_URL = os.getenv("LOVABLE_CALLBACK_URL")
WORKER_SECRET = os.getenv("WORKER_SECRET")

ai = genai.Client(api_key=GEMINI_API_KEY)
apify = ApifyClient(APIFY_TOKEN)
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class ClipChoice(BaseModel):
    clip_index: int
    has_text: bool
    is_talking_head: bool
    best_beat: int
    start_sec: float

class FastEditPlan(BaseModel):
    choices: list[ClipChoice]

def notify_lovable(payload: dict):
    headers = {"Content-Type": "application/json", "x-worker-secret": WORKER_SECRET, "Authorization": f"Bearer {WORKER_SECRET}"}
    try:
        r = requests.post(LOVABLE_URL, json=payload, headers=headers, timeout=60)
        print(f"[Lovable Callback {payload.get('job_id','')[:8]}] {r.status_code}")
    except Exception as e:
        print(f"[Lovable Callback Error] {e}")

def download_single_item(args):
    idx, item, kv_store_id, work_dir = args
    vid_url = item.get("videoUrl") or (item.get("mediaUrls") or [None])[0]
    local_mp4 = work_dir / f"raw_{idx}.mp4"
    downloaded = False

    if vid_url and str(vid_url).startswith("http"):
        try:
            resp = requests.get(vid_url, timeout=20)
            if resp.status_code == 200 and len(resp.content) > 50_000:
                local_mp4.write_bytes(resp.content)
                downloaded = True
        except Exception:
            pass

    if not downloaded and kv_store_id:
        for k in [f"video-{item.get('id')}.mp4", f"{item.get('id')}.mp4"]:
            try:
                rec = apify.key_value_store(kv_store_id).get_record(k)
                if rec and rec.get("value"):
                    local_mp4.write_bytes(rec["value"])
                    vid_url = item.get("webVideoUrl") or k
                    downloaded = True
                    break
            except Exception:
                pass

    if not downloaded:
        return None

    jpgs = []
    for sec in [1.0, 3.0]:
        jpg = work_dir / f"f_{idx}_{int(sec)}.jpg"
        subprocess.run(["ffmpeg", "-y", "-ss", str(sec), "-i", str(local_mp4), "-vframes", "1", "-vf", "scale=360:-1", "-q:v", "6", str(jpg)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if jpg.exists():
            jpgs.append((sec, jpg.read_bytes()))
    return (idx, local_mp4, str(vid_url), jpgs)
def audit_clips_with_gemini(raw_files: list[Path], frame_parts: list, product: str, store: str, job_id: str) -> list[ClipChoice]:
    prompt = (
        f'Inspect preview frames from {len(raw_files)} clips (0 to {len(raw_files)-1}) for "{product}" at "{store}". '
        f'Clips WITH text ARE ALLOWED (use has_text only as tie-breaker to prefer clean clips first). '
        f'Set is_talking_head=true ONLY if purely a face in bedroom/car with zero store/product footage. '
        f'Set best_beat: 1=walking into/inside {store}, 2={product} on store shelf, 3={product} different angle, 4=unboxing {product}. '
        f'Set start_sec for best 1.6s action shot.'
    )
    response = None
    for m in ["gemini-3.5-flash-lite", "gemini-3.8-flash"]:
        try:
            response = ai.models.generate_content(model=m, contents=[*frame_parts, prompt], config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=FastEditPlan))
            break
        except Exception as err:
            print(f"[{job_id}] {m} retry: {err}")
            time.sleep(2)
    if response is None:
        return [ClipChoice(clip_index=i, has_text=True, is_talking_head=False, best_beat=(i % 4) + 1, start_sec=0.5) for i in range(len(raw_files))]
    plan = FastEditPlan.model_validate_json(response.text)
    usable = sorted(plan.choices, key=lambda c: (c.is_talking_head, c.has_text))
    return usable or [ClipChoice(clip_index=i, has_text=True, is_talking_head=False, best_beat=(i % 4) + 1, start_sec=0.5) for i in range(len(raw_files))]

def render_variation(raw_files: list[Path], usable: list[ClipChoice], work_dir: Path, var_idx: int, target_dur: int) -> Path:
    pool_by_beat = {1: [], 2: [], 3: [], 4: []}
    for c in usable:
        pool_by_beat[c.best_beat if c.best_beat in pool_by_beat else ((c.clip_index % 4) + 1)].append(c)

    ordered, used = [], set()
    for beat in [1, 2, 3, 4]:
        cands = [c for c in pool_by_beat[beat] if c.clip_index not in used] or [c for c in usable if c.clip_index not in used]
        if cands:
            pick = cands[var_idx % len(cands)]
            used.add(pick.clip_index)
        else:
            pick = usable[(var_idx + beat) % len(usable)]
        offset = (var_idx // max(1, len(usable))) * 1.6
        ordered.append(ClipChoice(clip_index=pick.clip_index, has_text=pick.has_text, is_talking_head=pick.is_talking_head, best_beat=beat, start_sec=round(pick.start_sec + offset, 2)))

    seg_dur = round(max(1.5, target_dur / 4.0), 2)
    part_files = []
    for i, seg in enumerate(ordered[:4]):
        src = raw_files[min(seg.clip_index, len(raw_files) - 1)]
        out_part = work_dir / f"v{var_idx}_part_{i}.mp4"
        subprocess.run(["ffmpeg", "-y", "-ss", str(seg.start_sec), "-t", str(seg_dur), "-i", str(src), "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-an", str(out_part)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        part_files.append(out_part)

    concat_txt = work_dir / f"v{var_idx}_concat.txt"
    concat_txt.write_text("\n".join([f"file '{p.name}'" for p in part_files]), encoding="utf-8")
    final_mp4 = work_dir / f"final_v{var_idx}.mp4"
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(final_mp4)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return final_mp4

def run_single_or_variations_pipeline(job: dict):
    t0 = time.time()
    job_id = job["id"]
    product = (job.get("product_name") or "product").strip()
    store = (job.get("store_name") or "Target").strip()
    target_dur = int(job.get("duration_seconds", 6))
    batch_count = max(1, min(10, int(job.get("batch_count", 1))))
    variation_job_ids = job.get("variation_job_ids") or [job_id]
    work_dir = Path(f"jobs/{job_id}"); work_dir.mkdir(parents=True, exist_ok=True)

    try:
        for jid in variation_job_ids:
            notify_lovable({"job_id": jid, "status": "processing"})
        per_query = 2 if batch_count == 1 else (4 if batch_count <= 5 else 6)
        max_pool = 6 if batch_count == 1 else (12 if batch_count <= 5 else 18)
        queries = [f"walking into {store}", f"{product} {store}", f"{product} unboxing"]
        print(f"[{job_id}] Scraping {batch_count}x pool via Apify ({queries})...")

        run = apify.actor(APIFY_ACTOR).call(run_input={"searchQueries": queries, "resultsPerPage": per_query, "shouldDownloadVideos": True, "shouldDownloadCovers": False})
        dataset_id = getattr(run, "default_dataset_id", None) or run["defaultDatasetId"]
        kv_store_id = getattr(run, "default_key_value_store_id", None) or run.get("defaultKeyValueStoreId")
        items = list(apify.dataset(dataset_id).iterate_items())[:max_pool + 4]
        tasks = [(i, item, kv_store_id, work_dir) for i, item in enumerate(items)]

        raw_files, raw_urls, frame_parts = [], [], []
        with ThreadPoolExecutor(max_workers=8) as ex:
            for res in ex.map(download_single_item, tasks):
                if res is None: continue
                _, mp4_path, url_str, jpgs = res
                c_idx = len(raw_files)
                raw_files.append(mp4_path); raw_urls.append(url_str)
                for sec, jpg_bytes in jpgs:
                    frame_parts.extend([f"CLIP {c_idx} @ {sec}s:", types.Part.from_bytes(data=jpg_bytes, mime_type="image/jpeg")])
                if len(raw_files) >= max_pool: break

        if not raw_files:
            raise RuntimeError("No downloadable clips returned from Apify.")

        usable = audit_clips_with_gemini(raw_files, frame_parts, product, store, job_id)
        for v in range(batch_count):
            target_jid = variation_job_ids[v] if v < len(variation_job_ids) else job_id
            final_mp4 = render_variation(raw_files, usable, work_dir, v, target_dur)
            notify_lovable({"job_id": target_jid, "status": "done", "raw_clip_urls": raw_urls, "video_base64": base64.b64encode(final_mp4.read_bytes()).decode("utf-8"), "filename": f"{target_jid}_v{v+1}.mp4"})
            print(f"[{target_jid}] Variation {v+1}/{batch_count} DONE ({round(time.time()-t0, 1)}s)")
    except Exception as e:
        print(f"[{job_id}] ERROR ({round(time.time()-t0, 1)}s):", e)
        for jid in variation_job_ids:
            notify_lovable({"job_id": jid, "status": "failed"})

def run_multi_product_batch_pipeline(jobs: list[dict]):
    t0 = time.time()
    batch_id = f"batch_{int(t0)}"
    work_dir = Path(f"jobs/{batch_id}"); work_dir.mkdir(parents=True, exist_ok=True)
    try:
        query_set = []
        for j in jobs:
            notify_lovable({"job_id": j["id"], "status": "processing"})
            st, pr = (j.get("store_name") or "Target").strip(), (j.get("product_name") or "product").strip()
            for q in [f"walking into {st}", f"{pr} {st}", f"{pr} unboxing"]:
                if q not in query_set: query_set.append(q)

        run = apify.actor(APIFY_ACTOR).call(run_input={"searchQueries": query_set, "resultsPerPage": 2, "shouldDownloadVideos": True, "shouldDownloadCovers": False})
        dataset_id = getattr(run, "default_dataset_id", None) or run["defaultDatasetId"]
        kv_store_id = getattr(run, "default_key_value_store_id", None) or run.get("defaultKeyValueStoreId")
        items = list(apify.dataset(dataset_id).iterate_items())
        tasks = [(i, item, kv_store_id, work_dir) for i, item in enumerate(items)]

        by_query = {}
        with ThreadPoolExecutor(max_workers=8) as ex:
            for (_, item, _, _), res in zip(tasks, ex.map(download_single_item, tasks)):
                if res is not None:
                    by_query.setdefault((item.get("searchQuery") or item.get("input") or "").lower(), []).append(res)

        all_dl = [r for grp in by_query.values() for r in grp]
        if not all_dl:
            raise RuntimeError("Bulk Apify run returned 0 downloadable clips.")

        def process_one(idx_j):
            j_idx, j = idx_j
            jid, st, pr, dur = j["id"], (j.get("store_name") or "Target").strip(), (j.get("product_name") or "product").strip(), int(j.get("duration_seconds", 6))
            wanted = [f"walking into {st}".lower(), f"{pr} {st}".lower(), f"{pr} unboxing".lower()]
            matched = [m for qk, grp in by_query.items() if any(w in qk for w in wanted) for m in grp] or all_dl[:6]
            raw_files, raw_urls, frame_parts = [m[1] for m in matched[:6]], [m[2] for m in matched[:6]], []
            for c_i, m in enumerate(matched[:6]):
                for sec, jb in m[3]:
                    frame_parts.extend([f"CLIP {c_i} @ {sec}s:", types.Part.from_bytes(data=jb, mime_type="image/jpeg")])
            usable = audit_clips_with_gemini(raw_files, frame_parts, pr, st, jid)
            j_dir = work_dir / f"job_{j_idx}"; j_dir.mkdir(exist_ok=True)
            final_mp4 = render_variation(raw_files, usable, j_dir, 0, dur)
            notify_lovable({"job_id": jid, "status": "done", "raw_clip_urls": raw_urls, "video_base64": base64.b64encode(final_mp4.read_bytes()).decode("utf-8"), "filename": f"{jid}.mp4"})
            print(f"[{jid}] Bulk {j_idx+1}/{len(jobs)} DONE ({round(time.time()-t0, 1)}s)")

        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(process_one, enumerate(jobs)))
    except Exception as e:
        print(f"[{batch_id}] BULK ERROR:", e)
        for j in jobs:
            notify_lovable({"job_id": j["id"], "status": "failed"})

@app.post("/webhook")
async def receive_job(request: Request, bg: BackgroundTasks):
    data = await request.json()
    if isinstance(data.get("jobs"), list):
        bg.add_task(run_multi_product_batch_pipeline, data["jobs"])
        return {"ok": True, "batch_size": len(data["jobs"])}
    job = data.get("record") or data
    bg.add_task(run_single_or_variations_pipeline, job)
    return {"ok": True, "job_id": job.get("id")}

if __name__ == "__main__":
    import uvicorn; uvicorn.run(app, host="0.0.0.0", port=8000)
def audit_clips_with_gemini(raw_files: list[Path], frame_parts: list, product: str, store: str, job_id: str) -> list[ClipChoice]:
    prompt = (
        f'Inspect preview frames from {len(raw_files)} clips (0 to {len(raw_files)-1}) for "{product}" at "{store}". '
        f'Clips WITH text ARE ALLOWED (use has_text only as tie-breaker to prefer clean clips first). '
        f'Set is_talking_head=true ONLY if purely a face in bedroom/car with zero store/product footage. '
        f'Set best_beat: 1=walking into/inside {store}, 2={product} on store shelf, 3={product} different angle, 4=unboxing {product}. '
        f'Set start_sec for best 1.6s action shot.'
    )
    response = None
    for m in ["gemini-3.5-flash-lite", "gemini-3.8-flash"]:
        try:
            response = ai.models.generate_content(model=m, contents=[*frame_parts, prompt], config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=FastEditPlan))
            break
        except Exception as err:
            print(f"[{job_id}] {m} retry: {err}")
            time.sleep(2)
    if response is None:
        return [ClipChoice(clip_index=i, has_text=True, is_talking_head=False, best_beat=(i % 4) + 1, start_sec=0.5) for i in range(len(raw_files))]
    plan = FastEditPlan.model_validate_json(response.text)
    usable = sorted(plan.choices, key=lambda c: (c.is_talking_head, c.has_text))
    return usable or [ClipChoice(clip_index=i, has_text=True, is_talking_head=False, best_beat=(i % 4) + 1, start_sec=0.5) for i in range(len(raw_files))]

def render_variation(raw_files: list[Path], usable: list[ClipChoice], work_dir: Path, var_idx: int, target_dur: int) -> Path:
    pool_by_beat = {1: [], 2: [], 3: [], 4: []}
    for c in usable:
        pool_by_beat[c.best_beat if c.best_beat in pool_by_beat else ((c.clip_index % 4) + 1)].append(c)

    ordered, used = [], set()
    for beat in [1, 2, 3, 4]:
        cands = [c for c in pool_by_beat[beat] if c.clip_index not in used] or [c for c in usable if c.clip_index not in used]
        if cands:
            pick = cands[var_idx % len(cands)]
            used.add(pick.clip_index)
        else:
            pick = usable[(var_idx + beat) % len(usable)]
        offset = (var_idx // max(1, len(usable))) * 1.6
        ordered.append(ClipChoice(clip_index=pick.clip_index, has_text=pick.has_text, is_talking_head=pick.is_talking_head, best_beat=beat, start_sec=round(pick.start_sec + offset, 2)))

    seg_dur = round(max(1.5, target_dur / 4.0), 2)
    part_files = []
    for i, seg in enumerate(ordered[:4]):
        src = raw_files[min(seg.clip_index, len(raw_files) - 1)]
        out_part = work_dir / f"v{var_idx}_part_{i}.mp4"
        subprocess.run(["ffmpeg", "-y", "-ss", str(seg.start_sec), "-t", str(seg_dur), "-i", str(src), "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-an", str(out_part)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        part_files.append(out_part)

    concat_txt = work_dir / f"v{var_idx}_concat.txt"
    concat_txt.write_text("\n".join([f"file '{p.name}'" for p in part_files]), encoding="utf-8")
    final_mp4 = work_dir / f"final_v{var_idx}.mp4"
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(final_mp4)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return final_mp4

def run_single_or_variations_pipeline(job: dict):
    t0 = time.time()
    job_id = job["id"]
    product = (job.get("product_name") or "product").strip()
    store = (job.get("store_name") or "Target").strip()
    target_dur = int(job.get("duration_seconds", 6))
    batch_count = max(1, min(10, int(job.get("batch_count", 1))))
    variation_job_ids = job.get("variation_job_ids") or [job_id]
    work_dir = Path(f"jobs/{job_id}"); work_dir.mkdir(parents=True, exist_ok=True)

    try:
        for jid in variation_job_ids:
            notify_lovable({"job_id": jid, "status": "processing"})
        per_query = 2 if batch_count == 1 else (4 if batch_count <= 5 else 6)
        max_pool = 6 if batch_count == 1 else (12 if batch_count <= 5 else 18)
        queries = [f"walking into {store}", f"{product} {store}", f"{product} unboxing"]
        print(f"[{job_id}] Scraping {batch_count}x pool via Apify ({queries})...")

        run = apify.actor(APIFY_ACTOR).call(run_input={"searchQueries": queries, "resultsPerPage": per_query, "shouldDownloadVideos": True, "shouldDownloadCovers": False})
        dataset_id = getattr(run, "default_dataset_id", None) or run["defaultDatasetId"]
        kv_store_id = getattr(run, "default_key_value_store_id", None) or run.get("defaultKeyValueStoreId")
        items = list(apify.dataset(dataset_id).iterate_items())[:max_pool + 4]
        tasks = [(i, item, kv_store_id, work_dir) for i, item in enumerate(items)]

        raw_files, raw_urls, frame_parts = [], [], []
        with ThreadPoolExecutor(max_workers=8) as ex:
            for res in ex.map(download_single_item, tasks):
                if res is None: continue
                _, mp4_path, url_str, jpgs = res
                c_idx = len(raw_files)
                raw_files.append(mp4_path); raw_urls.append(url_str)
                for sec, jpg_bytes in jpgs:
                    frame_parts.extend([f"CLIP {c_idx} @ {sec}s:", types.Part.from_bytes(data=jpg_bytes, mime_type="image/jpeg")])
                if len(raw_files) >= max_pool: break

        if not raw_files:
            raise RuntimeError("No downloadable clips returned from Apify.")

        usable = audit_clips_with_gemini(raw_files, frame_parts, product, store, job_id)
        for v in range(batch_count):
            target_jid = variation_job_ids[v] if v < len(variation_job_ids) else job_id
            final_mp4 = render_variation(raw_files, usable, work_dir, v, target_dur)
            notify_lovable({"job_id": target_jid, "status": "done", "raw_clip_urls": raw_urls, "video_base64": base64.b64encode(final_mp4.read_bytes()).decode("utf-8"), "filename": f"{target_jid}_v{v+1}.mp4"})
            print(f"[{target_jid}] Variation {v+1}/{batch_count} DONE ({round(time.time()-t0, 1)}s)")
    except Exception as e:
        print(f"[{job_id}] ERROR ({round(time.time()-t0, 1)}s):", e)
        for jid in variation_job_ids:
            notify_lovable({"job_id": jid, "status": "failed"})

def run_multi_product_batch_pipeline(jobs: list[dict]):
    t0 = time.time()
    batch_id = f"batch_{int(t0)}"
    work_dir = Path(f"jobs/{batch_id}"); work_dir.mkdir(parents=True, exist_ok=True)
    try:
        query_set = []
        for j in jobs:
            notify_lovable({"job_id": j["id"], "status": "processing"})
            st, pr = (j.get("store_name") or "Target").strip(), (j.get("product_name") or "product").strip()
            for q in [f"walking into {st}", f"{pr} {st}", f"{pr} unboxing"]:
                if q not in query_set: query_set.append(q)

        run = apify.actor(APIFY_ACTOR).call(run_input={"searchQueries": query_set, "resultsPerPage": 2, "shouldDownloadVideos": True, "shouldDownloadCovers": False})
        dataset_id = getattr(run, "default_dataset_id", None) or run["defaultDatasetId"]
        kv_store_id = getattr(run, "default_key_value_store_id", None) or run.get("defaultKeyValueStoreId")
        items = list(apify.dataset(dataset_id).iterate_items())
        tasks = [(i, item, kv_store_id, work_dir) for i, item in enumerate(items)]

        by_query = {}
        with ThreadPoolExecutor(max_workers=8) as ex:
            for (_, item, _, _), res in zip(tasks, ex.map(download_single_item, tasks)):
                if res is not None:
                    by_query.setdefault((item.get("searchQuery") or item.get("input") or "").lower(), []).append(res)

        all_dl = [r for grp in by_query.values() for r in grp]
        if not all_dl:
            raise RuntimeError("Bulk Apify run returned 0 downloadable clips.")

        def process_one(idx_j):
            j_idx, j = idx_j
            jid, st, pr, dur = j["id"], (j.get("store_name") or "Target").strip(), (j.get("product_name") or "product").strip(), int(j.get("duration_seconds", 6))
            wanted = [f"walking into {st}".lower(), f"{pr} {st}".lower(), f"{pr} unboxing".lower()]
            matched = [m for qk, grp in by_query.items() if any(w in qk for w in wanted) for m in grp] or all_dl[:6]
            raw_files, raw_urls, frame_parts = [m[1] for m in matched[:6]], [m[2] for m in matched[:6]], []
            for c_i, m in enumerate(matched[:6]):
                for sec, jb in m[3]:
                    frame_parts.extend([f"CLIP {c_i} @ {sec}s:", types.Part.from_bytes(data=jb, mime_type="image/jpeg")])
            usable = audit_clips_with_gemini(raw_files, frame_parts, pr, st, jid)
            j_dir = work_dir / f"job_{j_idx}"; j_dir.mkdir(exist_ok=True)
            final_mp4 = render_variation(raw_files, usable, j_dir, 0, dur)
            notify_lovable({"job_id": jid, "status": "done", "raw_clip_urls": raw_urls, "video_base64": base64.b64encode(final_mp4.read_bytes()).decode("utf-8"), "filename": f"{jid}.mp4"})
            print(f"[{jid}] Bulk {j_idx+1}/{len(jobs)} DONE ({round(time.time()-t0, 1)}s)")

        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(process_one, enumerate(jobs)))
    except Exception as e:
        print(f"[{batch_id}] BULK ERROR:", e)
        for j in jobs:
            notify_lovable({"job_id": j["id"], "status": "failed"})

@app.post("/webhook")
async def receive_job(request: Request, bg: BackgroundTasks):
    data = await request.json()
    if isinstance(data.get("jobs"), list):
        bg.add_task(run_multi_product_batch_pipeline, data["jobs"])
        return {"ok": True, "batch_size": len(data["jobs"])}
    job = data.get("record") or data
    bg.add_task(run_single_or_variations_pipeline, job)
    return {"ok": True, "job_id": job.get("id")}

if __name__ == "__main__":
    import uvicorn; uvicorn.run(app, host="0.0.0.0", port=8000)
