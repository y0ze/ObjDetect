import os
import glob


def _enable_cuda_dlls():
    """Adaugă folderele CUDA 13 + cuDNN 9 în PATH ca onnxruntime-gpu să le găsească."""
    patterns = [
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13*\bin\x64",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13*\bin",
        r"C:\Program Files\NVIDIA\CUDNN\v9*\bin\13*\x64",
    ]
    dirs = []
    for pat in patterns:
        dirs.extend(sorted(glob.glob(pat)))
    if dirs:
        os.environ["PATH"] = os.pathsep.join(dirs) + os.pathsep + os.environ.get("PATH", "")
        for d in dirs:
            try: os.add_dll_directory(d)
            except Exception: pass

_enable_cuda_dlls()

import tkinter as tk
from tkinter import ttk, messagebox
import threading
import queue
import time
import datetime
import urllib.request
import json
from collections import deque
import cv2
import numpy as np
from PIL import Image, ImageTk

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
MP_MODEL_DIR = os.path.join(SCRIPT_DIR, "mp_models")
FACES_FILE   = os.path.join(SCRIPT_DIR, "faces.json")
SAVE_DIR     = os.path.join(os.path.expanduser("~"), "Desktop")
os.makedirs(MP_MODEL_DIR, exist_ok=True)

MP_MODEL_URLS = {
    "Pose":      ("pose_landmarker_full.task",
                  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"),
    "Face Mesh": ("face_landmarker.task",
                  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"),
    "Hands":     ("hand_landmarker.task",
                  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"),
}

COCO_CLASSES = [
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
    "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
    "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack",
    "umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball",
    "kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
    "bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
    "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair",
    "couch","potted plant","bed","dining table","toilet","tv","laptop","mouse",
    "remote","keyboard","cell phone","microwave","oven","toaster","sink",
    "refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush",
]

RESOLUTIONS  = {"480p": (640,480), "720p": (1280,720), "1080p": (1920,1080)}
YOLO_SIZES   = ["n","s","m","l","x"]
YOLO_TASKS   = ["detect","seg","pose"]
RF_DET_SIZES = ["Nano","Small","Medium","Base","Large"]
RF_SEG_SIZES = ["Nano","Small","Medium","Large","XLarge","2XLarge"]
RF_TASKS     = ["detect","seg"]
MP_TASKS     = ["Pose","Face Mesh","Hands"]
DF_ACTIONS   = ["Age & Gen","Detectie fete","Age & Gen + Detectie"]
DETECTORS    = ["YOLO","RF-DETR","MediaPipe","FaceAnalysis"]

THEMES = {
    "dark":  dict(BG="#0f0f17", PBG="#13131d", CBG="#1a1a28",
                  AC="#e2e8ff", DIM="#4a4a6a", BR="#2a2a40",
                  FG_BTN="#0a1a0f", PH="#222233"),
    "light": dict(BG="#f4f4fb", PBG="#eaeaf4", CBG="#ffffff",
                  AC="#1a1a2e", DIM="#9090bb", BR="#d0d0e8",
                  FG_BTN="#0a1a0f", PH="#bbbbcc"),
}
theme_key = "dark"
def T(key): return THEMES[theme_key][key]

GREEN = "#3ddc84"; GREEN_HV = "#2fc070"
RED   = "#ff4f6d"; RED_HV   = "#e63d5a"
REC   = "#ff3030"; REC_HV   = "#cc2020"

CONFIDENCE     = 0.5
running        = False
recording      = False
video_writer   = None
writer_lock    = threading.Lock()
worker_thread  = None
last_frame_pil = None
frame_q        = queue.Queue(maxsize=1)   # ținem doar cel mai recent frame
ui_q           = queue.Queue()            # mesaje worker → UI (status, butoane)
model_cache    = {}                       # (key) → model încărcat
_photo         = None
_photo_size    = (0, 0)

# ── Recunoaștere facială + blur (Etapa 1) ────────────────────
RECOGNIZE      = False      # afișează numele persoanelor cunoscute
BLUR_FACES     = False      # anonimizare: blur peste fețe
RECOG_THRESH   = 0.40       # prag similaritate cosinus (normed embedding)
enroll_request = None       # numele cu care se înregistrează fața curentă
face_db        = {}         # nume → embedding (np.float32)

# ── Linie de numărare in/out (Etapa 2) ───────────────────────
LINE_ENABLED = False
LINE_ORIENT  = "Orizontală"   # "Orizontală" | "Verticală"
LINE_POS     = 0.50           # poziție 0..1 din lățime/înălțime

# ── Gesturi + cădere (Etapa 3) ───────────────────────────────
GESTURE_ENABLED = False       # control prin gesturi (MediaPipe Hands)
FALL_ENABLED    = False       # detectare cădere (MediaPipe Pose)
_gesture_cd     = 0.0         # cooldown gesturi (timestamp)
_fall_count     = 0           # frame-uri consecutive în poziție orizontală

# ── Heatmap + alerte (Etapa 4) ───────────────────────────────
HEATMAP_ENABLED = False       # hartă de căldură a prezenței
ALERT_CLASS     = "—"         # clasa urmărită pt. alertă ("—" = dezactivat)

def load_faces():
    if os.path.exists(FACES_FILE):
        try:
            with open(FACES_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            for nm, emb in data.items():
                face_db[nm] = np.asarray(emb, dtype=np.float32)
        except Exception:
            pass

def save_faces():
    try:
        with open(FACES_FILE, "w", encoding="utf-8") as f:
            json.dump({nm: emb.tolist() for nm, emb in face_db.items()}, f)
    except Exception:
        pass

def recognize_face(emb):
    """Întoarce (nume, scor) sau (None, scor) dacă sub prag."""
    if not face_db:
        return None, 0.0
    best_name, best = None, -1.0
    for nm, db_emb in face_db.items():
        s = float(np.dot(emb, db_emb))
        if s > best:
            best, best_name = s, nm
    return (best_name, best) if best >= RECOG_THRESH else (None, best)

load_faces()


def ts(): return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


# ── Detecție hardware ─────────────────────────────────────────
def has_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False

def onnx_providers():
    providers = ["CPUExecutionProvider"]
    try:
        import onnxruntime as ort
        if "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    except Exception:
        pass
    return providers

GPU = has_cuda()


def detect_cameras(n=6):
    found = []
    for i in range(n):
        c = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        c.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 500)
        if c.isOpened(): found.append(i)
        c.release()
    return found or [0]

def download_mp_model(task):
    fname, url = MP_MODEL_URLS[task]
    path = os.path.join(MP_MODEL_DIR, fname)
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path)
    return path


# ── Model loaders (cu cache) ─────────────────────────────────
def _build_yolo(size, task):
    from ultralytics import YOLO
    suffix = "" if task == "detect" else f"-{task}"
    m = YOLO(f"yolo26{size}{suffix}.pt")
    if GPU:
        try: m.to("cuda")
        except Exception: pass
    return m

def _build_rfdetr(size, task):
    import rfdetr as rf
    dm = {"Nano":rf.RFDETRNano,"Small":rf.RFDETRSmall,"Medium":rf.RFDETRMedium,
          "Base":rf.RFDETRBase,"Large":rf.RFDETRLarge}
    sm = {"Nano":rf.RFDETRSegNano,"Small":rf.RFDETRSegSmall,"Medium":rf.RFDETRSegMedium,
          "Large":rf.RFDETRSegLarge,"XLarge":rf.RFDETRSegXLarge,"2XLarge":rf.RFDETRSeg2XLarge}
    cls = (dm if task=="detect" else sm).get(size)
    if not cls: raise ValueError(f"RF-DETR {size}/{task} indisponibil")
    return cls()

def _build_mediapipe(task):
    import mediapipe as mp
    path = download_mp_model(task)
    BO = mp.tasks.BaseOptions; V = mp.tasks.vision
    if task == "Pose":
        return V.PoseLandmarker.create_from_options(
            V.PoseLandmarkerOptions(base_options=BO(model_asset_path=path),
                                    running_mode=V.RunningMode.IMAGE, num_poses=4))
    if task == "Face Mesh":
        return V.FaceLandmarker.create_from_options(
            V.FaceLandmarkerOptions(base_options=BO(model_asset_path=path),
                                    running_mode=V.RunningMode.IMAGE, num_faces=4))
    if task == "Hands":
        return V.HandLandmarker.create_from_options(
            V.HandLandmarkerOptions(base_options=BO(model_asset_path=path),
                                    running_mode=V.RunningMode.IMAGE, num_hands=4))

_iapp = None
def _build_insight():
    global _iapp
    if _iapp is None:
        from insightface.app import FaceAnalysis
        _iapp = FaceAnalysis(providers=onnx_providers())
        _iapp.prepare(ctx_id=0 if GPU else -1, det_size=(640,640))
    return _iapp

def get_model(backend, p1, p2):
    """Întoarce modelul din cache sau îl construiește o singură dată."""
    key = (backend, p1, p2)
    if key in model_cache:
        return model_cache[key]
    if backend == "yolo":        m = _build_yolo(p1, p2)
    elif backend == "rfdetr":    m = _build_rfdetr(p1, p2)
    elif backend == "mediapipe": m = _build_mediapipe(p1)
    elif backend == "insightface": m = _build_insight()
    else: raise ValueError(backend)
    model_cache[key] = m
    return m


# ── Annotation ───────────────────────────────────────────────
POSE_CONNS = [(0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),
              (11,12),(11,13),(13,15),(12,14),(14,16),
              (11,23),(12,24),(23,24),(23,25),(24,26),(25,27),(26,28)]
HAND_CONNS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
              (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
              (13,17),(17,18),(18,19),(19,20),(0,17)]

def draw_lm(frame, lms, conns, color):
    h, w = frame.shape[:2]
    pts = [(int(l.x*w), int(l.y*h)) for l in lms]
    if conns:
        for a,b in conns:
            if a<len(pts) and b<len(pts):
                cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for x,y in pts:
        cv2.circle(frame, (x,y), 3, (255,255,255), -1, cv2.LINE_AA)

def _count_fingers(lms):
    up = 0
    for tip, pip in ((8,6),(12,10),(16,14),(20,18)):
        if lms[tip].y < lms[pip].y: up += 1
    return up

def _is_pinch(lms):
    import math
    d = math.hypot(lms[4].x-lms[8].x, lms[4].y-lms[8].y)
    scale = math.hypot(lms[0].x-lms[9].x, lms[0].y-lms[9].y) + 1e-6
    return d / scale < 0.35

def detect_gesture(frame, hands):
    """Mapează gesturi → acțiuni UI (cu cooldown)."""
    global _gesture_cd
    if not hands: return
    lms = hands[0]
    if _is_pinch(lms):
        g, label = "record", "🤏 pinch → Rec"
    else:
        f = _count_fingers(lms)
        if   f >= 4: g, label = "screenshot", "✋ palmă → Screenshot"
        elif f == 0: g, label = "stop", "✊ pumn → Stop"
        else:        g, label = None, None
    if g and time.perf_counter() >= _gesture_cd:
        ui_q.put(("action", g))
        _gesture_cd = time.perf_counter() + 1.5
    if g:
        cv2.putText(frame, label, (frame.shape[1]//2 - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2, cv2.LINE_AA)

def detect_fall(frame, poses):
    """Marchează cădere dacă trunchiul e mai orizontal decât vertical."""
    global _fall_count
    horizontal = False
    for p in poses:
        sh_x=(p[11].x+p[12].x)/2; sh_y=(p[11].y+p[12].y)/2
        hp_x=(p[23].x+p[24].x)/2; hp_y=(p[23].y+p[24].y)/2
        if abs(sh_x-hp_x) > abs(sh_y-hp_y):
            horizontal = True; break
    if horizontal:
        _fall_count += 1
    else:
        _fall_count = 0
    if _fall_count >= 5:
        H, W = frame.shape[:2]
        cv2.rectangle(frame, (0,0), (W,H), (0,0,255), 8)
        cv2.putText(frame, "CADERE DETECTATA", (W//2-200, H//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0,0,255), 3, cv2.LINE_AA)
        if _fall_count == 5:
            ui_q.put(("alert", "Cădere detectată!"))

def annotate_mp(frame, model_obj, task, mp_image_cls, mp_fmt):
    img = mp_image_cls(image_format=mp_fmt,
                       data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    res = model_obj.detect(img)
    if task=="Pose":
        poses = res.pose_landmarks or []
        for p in poses: draw_lm(frame, p, POSE_CONNS, (61,220,132))
        if FALL_ENABLED: detect_fall(frame, poses)
    elif task=="Face Mesh":
        for f in (res.face_landmarks or []): draw_lm(frame, f, None, (0,200,255))
    elif task=="Hands":
        hands = res.hand_landmarks or []
        for h in hands: draw_lm(frame, h, HAND_CONNS, (255,160,40))
        if GESTURE_ENABLED: detect_gesture(frame, hands)
    return frame

def annotate_insight(frame, model_obj, mode):
    global enroll_request
    n = 0
    try:
        faces = model_obj.get(frame)
    except Exception:
        faces = []

    # Înregistrare: ia fața cea mai mare și salvează embedding-ul
    if enroll_request and faces:
        big = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
        emb = getattr(big, "normed_embedding", None)
        if emb is not None:
            face_db[enroll_request] = np.asarray(emb, dtype=np.float32)
            save_faces()
            ui_q.put(("status", f"Față înregistrată: {enroll_request}"))
            ui_q.put(("faces_n", len(face_db)))
        enroll_request = None

    for face in faces:
        n += 1
        x1,y1,x2,y2 = face.bbox.astype(int)

        if BLUR_FACES:
            xa, ya = max(0,x1), max(0,y1)
            roi = frame[ya:y2, xa:x2]
            if roi.size:
                k = max(15, (roi.shape[0]//3)|1)
                frame[ya:y2, xa:x2] = cv2.GaussianBlur(roi, (k,k), 0)
            continue

        parts = []
        color = (0,200,255)
        if RECOGNIZE:
            emb = getattr(face, "normed_embedding", None)
            if emb is not None:
                nm, _ = recognize_face(np.asarray(emb, dtype=np.float32))
                if nm:
                    parts.append(nm); color = (0,255,120)
                else:
                    parts.append("Necunoscut"); color = (80,80,255)
        if mode in ("Age & Gen","Age & Gen + Detectie"):
            age = int(face.age) if getattr(face,"age",None) else "?"
            gen = ("M" if face.gender==1 else "F") if hasattr(face,"gender") else "?"
            parts.append(f"{age} {gen}")

        cv2.rectangle(frame,(x1,y1),(x2,y2),color,2,cv2.LINE_AA)
        if parts:
            cv2.putText(frame," ".join(parts),(x1,y1-8),
                        cv2.FONT_HERSHEY_SIMPLEX,0.6,color,2,cv2.LINE_AA)

    draw_counter(frame, {"fete": n} if n else {})
    return frame

def draw_counter(frame, counts):
    """Afișează contorul de obiecte în colțul dreapta-sus."""
    if not counts: return
    total = sum(counts.values())
    items = sorted(counts.items(), key=lambda x: -x[1])
    W = frame.shape[1]
    y = 24
    head = f"Total: {total}"
    (tw, _), _ = cv2.getTextSize(head, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.putText(frame, head, (W - tw - 8, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,255,120), 2, cv2.LINE_AA)
    y += 24
    for name, n in items[:10]:
        txt = f"{name}: {n}"
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.putText(frame, txt, (W - tw - 8, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,220,255), 1, cv2.LINE_AA)
        y += 20

def update_line_counter(frame, result, track_prev, counts):
    """Desenează linia virtuală și numără trecerile. counts = [in, out]."""
    H, W = frame.shape[:2]
    horiz = (LINE_ORIENT == "Orizontală")
    if horiz:
        lp = int(LINE_POS * H)
        cv2.line(frame, (0,lp), (W,lp), (255,255,0), 2, cv2.LINE_AA)
    else:
        lp = int(LINE_POS * W)
        cv2.line(frame, (lp,0), (lp,H), (255,255,0), 2, cv2.LINE_AA)

    if result.boxes is not None and result.boxes.id is not None:
        ids  = result.boxes.id.int().tolist()
        xywh = result.boxes.xywh.tolist()
        for tid, (cx, cy, _, _) in zip(ids, xywh):
            cur  = cy if horiz else cx
            prev = track_prev.get(tid)
            if prev is not None:
                if prev < lp <= cur:   counts[0] += 1   # in
                elif prev > lp >= cur: counts[1] += 1   # out
            track_prev[tid] = cur

    cv2.putText(frame, f"IN:  {counts[0]}", (10, H-40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,120), 2, cv2.LINE_AA)
    cv2.putText(frame, f"OUT: {counts[1]}", (10, H-14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80,120,255), 2, cv2.LINE_AA)

def apply_heatmap(frame, boxes, heat):
    """Acumulează prezența în zone și suprapune o hartă de căldură."""
    H, W = frame.shape[:2]
    if heat is None or heat.shape != (H, W):
        heat = np.zeros((H, W), np.float32)
    heat *= 0.92                              # decădere în timp
    for x1,y1,x2,y2 in boxes:
        x1,y1 = max(0,x1), max(0,y1)
        x2,y2 = min(W,x2), min(H,y2)
        if x2 > x1 and y2 > y1:
            heat[y1:y2, x1:x2] += 1.5
    norm = heat / (heat.max() + 1e-6)
    cm = cv2.applyColorMap((norm*255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = np.clip(norm, 0, 0.75)[..., None]
    out = (frame*(1-alpha) + cm*alpha).astype(np.uint8)
    return out, heat


# ── Worker thread: încarcă model + buclă inferență ───────────
def worker(backend, p1, p2, cam_id, res, mirror, yolo_classes, tracking):
    global running, recording, video_writer

    # 1) Încărcare model (aici, ca să nu blocheze UI-ul)
    ui_q.put(("status", "Se încarcă modelul…"))
    try:
        model_obj = get_model(backend, p1, p2)
    except Exception as e:
        ui_q.put(("error", str(e)))
        running = False
        frame_q.put(None)
        return

    task = p2 if backend in ("yolo","rfdetr") else p1
    if backend == "insightface":
        task = p1

    # Import-uri specifice o singură dată
    box_ann = lbl_ann = rf_classes = None
    if backend == "rfdetr":
        import supervision as sv
        from rfdetr.assets.coco_classes import COCO_CLASSES as CC
        box_ann, lbl_ann, rf_classes = sv.BoxAnnotator(), sv.LabelAnnotator(), CC
    mp_image_cls = mp_fmt = None
    if backend == "mediapipe":
        import mediapipe as mp
        mp_image_cls, mp_fmt = mp.Image, mp.ImageFormat.SRGB

    # 2) Deschidere cameră — MSMF e mult mai rapid ca DSHOW pe Windows
    # (DSHOW plafona camera la ~10-15 fps; MSMF livreaza 30 fps)
    w, h = RESOLUTIONS[res]
    cap = cv2.VideoCapture(cam_id, cv2.CAP_MSMF)
    if not cap.isOpened():
        cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)   # fallback
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        ui_q.put(("error", f"Camera {cam_id} nu s-a putut deschide."))
        running = False
        frame_q.put(None)
        return

    ui_q.put(("running", backend))
    fps_buf = deque(maxlen=15)
    prev_t  = time.perf_counter()
    track_prev  = {}          # id → poziție anterioară (pt. linie)
    line_counts = [0, 0]      # [in, out]
    heat        = None        # acumulator heatmap
    last_alert  = 0.0         # throttle alerte

    def check_alert(counts, last):
        if ALERT_CLASS != "—" and counts.get(ALERT_CLASS) and \
           time.perf_counter() - last > 3.0:
            ui_q.put(("alert", f"Detectat: {ALERT_CLASS}"))
            return time.perf_counter()
        return last

    while running:
        cap.grab()
        ret, frame = cap.retrieve()
        if not ret: break
        if mirror: frame = cv2.flip(frame, 1)

        try:
            if backend == "yolo":
                kw = dict(conf=CONFIDENCE, verbose=False)
                if yolo_classes: kw["classes"] = yolo_classes
                if GPU: kw["device"] = 0
                if tracking:
                    result = model_obj.track(frame, persist=True,
                                             tracker="bytetrack.yaml", **kw)[0]
                else:
                    result = model_obj(frame, **kw)[0]
                frame = result.plot(boxes=True, masks=(task=="seg"),
                                    labels=True, conf=True)
                counts = {}
                if result.boxes is not None and result.boxes.cls is not None:
                    for c in result.boxes.cls.tolist():
                        nm = result.names[int(c)]
                        counts[nm] = counts.get(nm, 0) + 1
                if HEATMAP_ENABLED and result.boxes is not None:
                    bxs = [tuple(map(int,b)) for b in result.boxes.xyxy.tolist()]
                    frame, heat = apply_heatmap(frame, bxs, heat)
                draw_counter(frame, counts)
                if tracking and LINE_ENABLED:
                    update_line_counter(frame, result, track_prev, line_counts)
                last_alert = check_alert(counts, last_alert)
            elif backend == "rfdetr":
                rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                dets = model_obj.predict(rgb, threshold=CONFIDENCE)
                counts = {}
                if len(dets.class_id):
                    labels = [rf_classes[c] for c in dets.class_id]
                    frame  = box_ann.annotate(frame, dets)
                    frame  = lbl_ann.annotate(frame, dets, labels)
                    for c in dets.class_id:
                        nm = rf_classes[c]
                        counts[nm] = counts.get(nm, 0) + 1
                if HEATMAP_ENABLED and len(dets.xyxy):
                    bxs = [tuple(map(int,b)) for b in dets.xyxy.tolist()]
                    frame, heat = apply_heatmap(frame, bxs, heat)
                draw_counter(frame, counts)
                last_alert = check_alert(counts, last_alert)
            elif backend == "mediapipe":
                frame = annotate_mp(frame, model_obj, task, mp_image_cls, mp_fmt)
            elif backend == "insightface":
                frame = annotate_insight(frame, model_obj, task)
        except Exception: pass

        now = time.perf_counter()
        fps_buf.append(1.0 / max(now - prev_t, 1e-6))
        prev_t = now
        fps = sum(fps_buf) / len(fps_buf)
        cv2.putText(frame, f"{fps:.0f} fps", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,255,120), 2, cv2.LINE_AA)

        with writer_lock:
            if recording:
                if video_writer is None:
                    fh, fw = frame.shape[:2]
                    path = os.path.join(SAVE_DIR, f"rec_{ts()}.mp4")
                    video_writer = cv2.VideoWriter(
                        path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (fw, fh))
                video_writer.write(frame)
            elif video_writer is not None:
                video_writer.release(); video_writer = None

        try: frame_q.get_nowait()
        except queue.Empty: pass
        frame_q.put(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    with writer_lock:
        if video_writer: video_writer.release(); video_writer = None
    cap.release()
    frame_q.put(None)


# ── Pump UI (mereu activ) ────────────────────────────────────
def pump():
    global last_frame_pil, _photo, _photo_size

    # Mesaje de la worker
    try:
        while True:
            kind, payload = ui_q.get_nowait()
            if kind == "status":
                status_var.set(payload)
                loading_sub.config(text=payload)
            elif kind == "faces_n":
                faces_count_lbl.config(text=f"{payload} fețe salvate")
            elif kind == "action":
                if   payload == "screenshot": take_screenshot()
                elif payload == "record":     toggle_record()
                elif payload == "stop":       stop_detection()
            elif kind == "alert":
                status_var.set(f"⚠ {payload}")
                try:
                    import winsound; winsound.MessageBeep(-1)
                except Exception: pass
            elif kind == "running":
                btn_stop.config(state="normal"); btn_rec.config(state="normal")
                status_var.set(f"Rulează  ·  {payload}"
                               + ("   (GPU)" if GPU else ""))
            elif kind == "error":
                hide_loading()
                messagebox.showerror("Eroare", payload)
                status_var.set("Eroare")
                btn_start.config(state="normal")
                btn_stop.config(state="disabled")
                btn_rec.config(state="disabled", text="⏺  Rec", bg=REC)
    except queue.Empty:
        pass

    # Frame nou
    try:
        item = frame_q.get_nowait()
    except queue.Empty:
        item = False

    if item is None:                      # sentinel oprire
        hide_loading()
        cam_label.config(image=""); cam_label.imgtk = None
        _photo = None; _photo_size = (0, 0)
        placeholder.lift()
        status_var.set("Oprit")
        btn_start.config(state="normal")
        btn_stop.config(state="disabled")
        btn_rec.config(state="disabled", text="⏺  Rec", bg=REC)
    elif item is not False:
        hide_loading()                     # primul frame → ascunde loading
        lw, lh = cam_label.winfo_width(), cam_label.winfo_height()
        img = Image.fromarray(item)
        if lw > 1 and lh > 1:
            img = img.resize((lw, lh), Image.BILINEAR)
        last_frame_pil = img
        # Reutilizăm obiectul PhotoImage (paste) în loc să-l realocăm
        if _photo is None or _photo_size != img.size:
            _photo = ImageTk.PhotoImage(image=img)
            _photo_size = img.size
            cam_label.config(image=_photo)
            cam_label.imgtk = _photo
        else:
            _photo.paste(img)
        placeholder.lower()

    got_frame = item is not False and item is not None
    root.after(8 if got_frame else 25, pump)


# ── Controls ─────────────────────────────────────────────────
def start_detection():
    global running, worker_thread, CONFIDENCE
    if running: return

    CONFIDENCE = conf_var.get()
    det    = detector_var.get()
    cam_id = int(camera_var.get().split()[1])
    res    = res_var.get()
    mirror = mirror_var.get()

    tracking = False
    if det == "YOLO":
        backend, p1, p2 = "yolo", size_var.get(), task_var.get()
        yolo_classes = [COCO_CLASSES.index(n) for n in selected_class_names()]
        tracking = track_var.get()
    elif det == "RF-DETR":
        backend, p1, p2 = "rfdetr", rf_size_var.get(), rf_task_var.get()
        yolo_classes = []
    elif det == "MediaPipe":
        backend, p1, p2 = "mediapipe", mp_task_var.get(), None
        yolo_classes = []
    else:
        backend, p1, p2 = "insightface", df_action_var.get(), None
        yolo_classes = []

    # Așteaptă thread-ul vechi să elibereze camera
    if worker_thread and worker_thread.is_alive():
        running = False
        worker_thread.join(timeout=2)
    try: frame_q.get_nowait()
    except queue.Empty: pass

    running = True
    btn_start.config(state="disabled")
    status_var.set("Se inițializează…")
    placeholder.lower()
    show_loading(sub="prima rulare poate dura mai mult")
    worker_thread = threading.Thread(
        target=worker,
        args=(backend, p1, p2, cam_id, res, mirror, yolo_classes, tracking),
        daemon=True)
    worker_thread.start()

def stop_detection():
    global running, recording
    running = False; recording = False
    btn_stop.config(state="disabled")
    btn_rec.config(state="disabled", text="⏺  Rec", bg=REC)
    status_var.set("Se oprește…")

def toggle_record():
    global recording
    if not running: return
    recording = not recording
    if recording:
        btn_rec.config(text="⏹  Stop Rec", bg=REC_HV)
        status_var.set("Înregistrare activă…")
    else:
        btn_rec.config(text="⏺  Rec", bg=REC)
        status_var.set(f"Rulează  ·  {detector_var.get()}")

def take_screenshot():
    if last_frame_pil is None: return
    path = os.path.join(SAVE_DIR, f"capture_{ts()}.png")
    last_frame_pil.save(path)
    status_var.set(f"Salvat: {os.path.basename(path)}")

_fullscreen = False
def toggle_fullscreen(event=None):
    global _fullscreen
    _fullscreen = not _fullscreen
    root.attributes("-fullscreen", _fullscreen)
    btn_fs.config(text="⛶ Exit FS" if _fullscreen else "⛶ Fullscreen")

def exit_fullscreen(event=None):
    global _fullscreen
    if _fullscreen:
        _fullscreen = False
        root.attributes("-fullscreen", False)
        btn_fs.config(text="⛶ Fullscreen")

def on_detector_change(*_):
    det = detector_var.get()
    for name, frm in option_frames.items():
        (frm.pack(fill="x") if name==det else frm.pack_forget())
    show_extra = det in ("YOLO","RF-DETR")
    conf_section.pack(fill="x") if show_extra else conf_section.pack_forget()
    extra_section.pack(fill="x") if show_extra else extra_section.pack_forget()

def update_rf_sizes(*_):
    sizes = RF_DET_SIZES if rf_task_var.get()=="detect" else RF_SEG_SIZES
    rf_size_menu.config(values=sizes)
    if rf_size_var.get() not in sizes: rf_size_var.set("Large")

def refresh_cameras():
    opts = [f"Camera {i}" for i in detect_cameras()]
    cam_combo.config(values=opts)
    if camera_var.get() not in opts: camera_var.set(opts[0])

def toggle_theme():
    global theme_key
    theme_key = "light" if theme_key=="dark" else "dark"
    apply_theme()
    btn_theme.config(text="☀ Light" if theme_key=="dark" else "🌙 Dark")

_theme_widgets = []
def treg(widget, role):
    _theme_widgets.append((widget, role)); return widget

def apply_theme():
    for widget, role in _theme_widgets:
        try:
            if role == "bg":            widget.config(bg=T("BG"))
            elif role == "panel":       widget.config(bg=T("PBG"))
            elif role == "card":        widget.config(bg=T("CBG"))
            elif role == "dim":         widget.config(bg=T("PBG"), fg=T("DIM"))
            elif role == "accent":      widget.config(bg=T("PBG"), fg=T("AC"))
            elif role == "accent_card": widget.config(bg=T("CBG"), fg=T("AC"))
            elif role == "dim_card":    widget.config(bg=T("CBG"), fg=T("DIM"))
            elif role == "sep":         widget.config(bg=T("BR"))
            elif role == "scale":       widget.config(bg=T("CBG"), troughcolor=T("BR"), fg=T("DIM"))
            elif role == "canvas":      widget.config(bg=T("CBG"))
            elif role == "entry":       widget.config(bg=T("PBG"), fg=T("AC"),
                                                      insertbackground=T("AC"),
                                                      highlightbackground=T("BR"),
                                                      highlightcolor=T("AC"))
            elif role == "ph":          widget.config(bg="#000", fg=T("PH"))
            # checkbutton/radiobutton: actualizează și culoarea casuței
            if role in ("accent","accent_card") and widget.winfo_class() in ("Checkbutton","Radiobutton"):
                widget.config(selectcolor=T("PBG"),
                              activebackground=widget.cget("bg"),
                              activeforeground=T("AC"))
        except Exception: pass
    style.configure("TCombobox",
        fieldbackground=T("CBG"), background=T("CBG"),
        foreground=T("AC"), arrowcolor=T("DIM"),
        bordercolor=T("BR"), lightcolor=T("CBG"), darkcolor=T("CBG"),
        selectbackground=T("CBG"), selectforeground=T("AC"))
    style.configure("Vertical.TScrollbar",
        background=T("CBG"), troughcolor=T("PBG"), arrowcolor=T("DIM"))

def on_close():
    global running
    running = False
    if worker_thread and worker_thread.is_alive():
        worker_thread.join(timeout=1)
    root.destroy()


# ── Window ───────────────────────────────────────────────────
root = tk.Tk()
root.title("Detectare")
root.configure(bg=T("BG"))
root.resizable(True, True)
root.protocol("WM_DELETE_WINDOW", on_close)
root.bind("<Escape>", exit_fullscreen)
root.bind("<F11>", toggle_fullscreen)
W, H = 1240, 720
sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
root.geometry(f"{W}x{H}+{(sw-W)//2}+{(sh-H)//2}")

style = ttk.Style(); style.theme_use("clam")
style.configure("TCombobox",
    fieldbackground=T("CBG"), background=T("CBG"),
    foreground=T("AC"), arrowcolor=T("DIM"),
    bordercolor=T("BR"), lightcolor=T("CBG"), darkcolor=T("CBG"),
    selectbackground=T("CBG"), selectforeground=T("AC"))
style.map("TCombobox", fieldbackground=[("readonly",T("CBG"))])
style.configure("Vertical.TScrollbar",
    background=T("CBG"), troughcolor=T("PBG"), arrowcolor=T("DIM"))

# ── Layout ───────────────────────────────────────────────────
panel = treg(tk.Frame(root, bg=T("PBG"), width=260), "panel")
panel.pack(side="left", fill="y"); panel.pack_propagate(False)

feed_area = tk.Frame(root, bg="#000")
feed_area.pack(side="left", fill="both", expand=True)

placeholder = treg(tk.Label(feed_area,
    text="Selectează un detector\nși apasă Start",
    font=("Segoe UI",13), bg="#000", fg=T("PH"), justify="center"), "ph")
placeholder.place(relx=0.5, rely=0.5, anchor="center")

cam_label = tk.Label(feed_area, bg="#000")
cam_label.place(relx=0, rely=0, relwidth=1, relheight=1)

# ── Overlay de loading (text + spinner) ──────────────────────
style.configure("Load.Horizontal.TProgressbar",
                troughcolor="#111", background=GREEN, bordercolor="#111",
                lightcolor=GREEN, darkcolor=GREEN)
loading_frame = tk.Frame(feed_area, bg="#000")
loading_title = tk.Label(loading_frame, text="Se încarcă modelul…",
    font=("Segoe UI",14,"bold"), bg="#000", fg="#e2e8ff")
loading_title.pack(pady=(0,4))
loading_sub = tk.Label(loading_frame, text="",
    font=("Segoe UI",9), bg="#000", fg="#6c7086")
loading_sub.pack(pady=(0,14))
loading_bar = ttk.Progressbar(loading_frame, mode="indeterminate",
    length=240, style="Load.Horizontal.TProgressbar")
loading_bar.pack()

def show_loading(text="Se încarcă modelul…", sub="prima rulare poate dura mai mult"):
    loading_title.config(text=text)
    loading_sub.config(text=sub)
    loading_frame.place(relx=0.5, rely=0.5, anchor="center")
    loading_frame.lift()
    loading_bar.start(12)

def hide_loading():
    loading_bar.stop()
    loading_frame.place_forget()


# ── Panel helpers ────────────────────────────────────────────
def psep():
    treg(tk.Frame(panel, bg=T("BR"), height=1), "sep").pack(fill="x", padx=14, pady=7)

def section_label(text):
    treg(tk.Label(panel, text=text, font=("Segoe UI",7,"bold"),
                  bg=T("PBG"), fg=T("DIM")), "dim").pack(anchor="w", padx=16, pady=(4,3))

def mk_card(parent=None):
    f = treg(tk.Frame(parent or panel, bg=T("CBG")), "card")
    f.pack(fill="x", padx=14, pady=(0,5)); return f

def card_label(card, text):
    treg(tk.Label(card, text=text, font=("Segoe UI",8),
                  bg=T("CBG"), fg=T("AC")), "accent_card").pack(fill="x", padx=11, pady=(6,1))

def mk_combo(parent, var, values):
    cb = ttk.Combobox(parent, textvariable=var, values=values,
                      state="readonly", font=("Segoe UI",9))
    cb.pack(fill="x", padx=11, pady=(0,7)); return cb

def spacer(h=8):
    tk.Frame(panel, bg=T("PBG"), height=h).pack()


# ── Panel content ────────────────────────────────────────────
spacer(14)
treg(tk.Label(panel, text="Detectare",
     font=("Segoe UI",13,"bold"), bg=T("PBG"), fg=T("AC")), "accent").pack(anchor="w",padx=16)
treg(tk.Label(panel, text=("Detectie video în timp real" + ("  ·  GPU" if GPU else "  ·  CPU")),
     font=("Segoe UI",8), bg=T("PBG"), fg=T("DIM")), "dim").pack(anchor="w",padx=16)
spacer(6); psep()

# Cameră
section_label("CAMERA")
cam_card = mk_card()
cam_row = treg(tk.Frame(cam_card, bg=T("CBG")), "card")
cam_row.pack(fill="x", padx=11, pady=(5,7))
available_cameras = detect_cameras()
camera_var = tk.StringVar(value=f"Camera {available_cameras[0]}")
cam_combo = ttk.Combobox(cam_row, textvariable=camera_var,
                          values=[f"Camera {i}" for i in available_cameras],
                          state="readonly", font=("Segoe UI",9))
cam_combo.pack(side="left", fill="x", expand=True)
treg(tk.Button(cam_row, text="↺", font=("Segoe UI",10), bg=T("CBG"), fg=T("AC"),
               activebackground=T("BR"), activeforeground=T("AC"),
               relief="flat", cursor="hand2", padx=6,
               command=refresh_cameras), "accent_card").pack(side="left", padx=(5,0))

# Rezoluție + Mirror
res_mir = mk_card()
top = treg(tk.Frame(res_mir, bg=T("CBG")), "card"); top.pack(fill="x",padx=11,pady=(6,2))
treg(tk.Label(top, text="Rezoluție", font=("Segoe UI",8), bg=T("CBG"), fg=T("AC")), "accent_card").pack(side="left")
res_var = tk.StringVar(value="720p")
ttk.Combobox(top, textvariable=res_var, values=list(RESOLUTIONS.keys()),
             state="readonly", font=("Segoe UI",9), width=7).pack(side="right")
mir_row = treg(tk.Frame(res_mir, bg=T("CBG")), "card"); mir_row.pack(fill="x",padx=11,pady=(0,7))
mirror_var = tk.BooleanVar(value=False)
treg(tk.Checkbutton(mir_row, text="Mirror (oglindire)", variable=mirror_var,
                     font=("Segoe UI",8), bg=T("CBG"), fg=T("AC"),
                     selectcolor=T("PBG"), activebackground=T("CBG"),
                     activeforeground=T("AC")), "accent_card").pack(anchor="w")

psep()

# Detector
section_label("DETECTOR")
det_frame = treg(tk.Frame(panel, bg=T("PBG")), "panel")
det_frame.pack(fill="x", padx=14, pady=(0,4))
detector_var = tk.StringVar(value="YOLO")
for i, d in enumerate(DETECTORS):
    treg(tk.Radiobutton(det_frame, text=d, variable=detector_var, value=d,
         command=on_detector_change, bg=T("PBG"), fg=T("AC"),
         selectcolor=T("CBG"), activebackground=T("PBG"), activeforeground=T("AC"),
         font=("Segoe UI",9)), "accent").grid(row=i//2, column=i%2, sticky="w", padx=6, pady=2)

psep()

# ── Option frames ────────────────────────────────────────────
option_frames = {}

# YOLO
yf = treg(tk.Frame(panel, bg=T("PBG")), "panel"); option_frames["YOLO"] = yf
c = mk_card(yf); card_label(c,"Mărime")
size_var = tk.StringVar(value="m"); size_menu = mk_combo(c, size_var, YOLO_SIZES)
c = mk_card(yf); card_label(c,"Task")
task_var = tk.StringVar(value="pose"); task_menu = mk_combo(c, task_var, YOLO_TASKS)

# Tracking cu ID-uri persistente (doar pe task "detect")
tc = mk_card(yf)
track_var = tk.BooleanVar(value=False)
track_cb = treg(tk.Checkbutton(tc, text="Tracking (ID-uri persistente)", variable=track_var,
                     font=("Segoe UI",8), bg=T("CBG"), fg=T("AC"),
                     selectcolor=T("PBG"), activebackground=T("CBG"),
                     activeforeground=T("AC"), disabledforeground=T("DIM")), "accent_card")
track_cb.pack(anchor="w", padx=9, pady=6)

def update_tracking_state(*_):
    if task_var.get() == "detect":
        track_cb.config(state="normal")
    else:
        track_var.set(False)
        track_cb.config(state="disabled")

task_var.trace_add("write", update_tracking_state)
update_tracking_state()

# ── Linie de numărare in/out ─────────────────────────────────
lc = mk_card(yf)
line_var = tk.BooleanVar(value=False)

def _on_line():
    global LINE_ENABLED
    LINE_ENABLED = line_var.get()
    if LINE_ENABLED and task_var.get() == "detect":
        track_var.set(True)        # numărarea are nevoie de tracking
    state = "normal" if LINE_ENABLED else "disabled"
    line_orient_menu.config(state="readonly" if LINE_ENABLED else "disabled")
    line_pos_scale.config(state=state)

line_cb = treg(tk.Checkbutton(lc, text="Linie numărare (in/out)", variable=line_var,
                command=_on_line, font=("Segoe UI",8), bg=T("CBG"), fg=T("AC"),
                selectcolor=T("PBG"), activebackground=T("CBG"),
                activeforeground=T("AC")), "accent_card")
line_cb.pack(anchor="w", padx=9, pady=(6,2))

line_orient_var = tk.StringVar(value="Orizontală")
def _on_orient(*_):
    global LINE_ORIENT; LINE_ORIENT = line_orient_var.get()
line_orient_var.trace_add("write", _on_orient)
line_orient_menu = ttk.Combobox(lc, textvariable=line_orient_var,
                values=["Orizontală","Verticală"], state="disabled",
                font=("Segoe UI",9))
line_orient_menu.pack(fill="x", padx=11, pady=(0,4))

line_pos_var = tk.DoubleVar(value=0.5)
def _on_pos(v):
    global LINE_POS; LINE_POS = float(v)
line_pos_scale = treg(tk.Scale(lc, variable=line_pos_var, from_=0.05, to=0.95,
                resolution=0.01, orient="horizontal", command=_on_pos,
                bg=T("CBG"), fg=T("DIM"), troughcolor=T("BR"),
                highlightthickness=0, showvalue=False, activebackground=T("AC"),
                bd=0, state="disabled"), "scale")
line_pos_scale.pack(fill="x", padx=10, pady=(0,7))

# ── Filtrare clase: checkbox-uri + căutare (nimic bifat = toate) ──
cf = mk_card(yf)
top_cf = treg(tk.Frame(cf, bg=T("CBG")), "card"); top_cf.pack(fill="x",padx=11,pady=(6,2))
treg(tk.Label(top_cf, text="Clase de detectat", font=("Segoe UI",8),
     bg=T("CBG"), fg=T("AC")), "accent_card").pack(side="left")
class_count_lbl = treg(tk.Label(top_cf, text="toate", font=("Segoe UI",7),
     bg=T("CBG"), fg=T("DIM")), "dim_card"); class_count_lbl.pack(side="right")

class_vars = {name: tk.BooleanVar(value=False) for name in COCO_CLASSES}

def selected_class_names():
    return [n for n, v in class_vars.items() if v.get()]

def update_class_count(*_):
    k = len(selected_class_names())
    class_count_lbl.config(text="toate" if k == 0 else f"{k} selectate")
for v in class_vars.values():
    v.trace_add("write", update_class_count)

# Bara de căutare
search_var = tk.StringVar()
search_entry = treg(tk.Entry(cf, textvariable=search_var, font=("Segoe UI",8),
                         bg=T("PBG"), fg=T("AC"), insertbackground=T("AC"),
                         relief="flat", highlightthickness=1,
                         highlightbackground=T("BR"), highlightcolor=T("AC")), "entry")
search_entry.pack(fill="x", padx=11, pady=(2,4), ipady=3)
def _ph_clear(e):
    if search_entry.get() == "Caută clasă…":
        search_entry.delete(0, "end"); search_entry.config(fg=T("AC"))
search_entry.insert(0, "Caută clasă…"); search_entry.config(fg=T("DIM"))
search_entry.bind("<FocusIn>", _ph_clear)

# Listă scrollabilă cu checkbox-uri
list_wrap = treg(tk.Frame(cf, bg=T("CBG")), "card"); list_wrap.pack(fill="x", padx=11, pady=(0,4))
class_canvas = treg(tk.Canvas(list_wrap, bg=T("CBG"), height=120,
                          highlightthickness=0, bd=0), "canvas")
class_sb = ttk.Scrollbar(list_wrap, orient="vertical", command=class_canvas.yview)
class_inner = treg(tk.Frame(class_canvas, bg=T("CBG")), "card")
class_inner.bind("<Configure>",
    lambda e: class_canvas.configure(scrollregion=class_canvas.bbox("all")))
_inner_id = class_canvas.create_window((0,0), window=class_inner, anchor="nw")
class_canvas.bind("<Configure>",
    lambda e: class_canvas.itemconfig(_inner_id, width=e.width))
class_canvas.configure(yscrollcommand=class_sb.set)
class_canvas.pack(side="left", fill="x", expand=True)
class_sb.pack(side="right", fill="y")

def _wheel(e):
    class_canvas.yview_scroll(int(-e.delta/120), "units")
class_canvas.bind("<Enter>", lambda e: class_canvas.bind_all("<MouseWheel>", _wheel))
class_canvas.bind("<Leave>", lambda e: class_canvas.unbind_all("<MouseWheel>"))

class_checks = {}
for name in COCO_CLASSES:
    cbtn = treg(tk.Checkbutton(class_inner, text=name, variable=class_vars[name],
                          font=("Segoe UI",8), bg=T("CBG"), fg=T("AC"),
                          selectcolor=T("PBG"), activebackground=T("CBG"),
                          activeforeground=T("AC"), anchor="w"), "accent_card")
    class_checks[name] = cbtn

def rebuild_class_list(*_):
    q = search_var.get().strip().lower()
    if q in ("", "caută clasă…"): q = ""
    for name, cbtn in class_checks.items():
        cbtn.pack_forget()
    for name, cbtn in class_checks.items():
        if q in name.lower():
            cbtn.pack(fill="x", anchor="w")
    class_canvas.yview_moveto(0)
search_var.trace_add("write", rebuild_class_list)
rebuild_class_list()

# Buton de golire
treg(tk.Button(cf, text="Curăță (= toate clasele)", font=("Segoe UI",7),
               bg=T("PBG"), fg=T("DIM"), relief="flat", cursor="hand2",
               command=lambda: [v.set(False) for v in class_vars.values()]),
     "dim").pack(fill="x", padx=11, pady=(0,6))

# RF-DETR
rf = treg(tk.Frame(panel, bg=T("PBG")), "panel"); option_frames["RF-DETR"] = rf
c = mk_card(rf); card_label(c,"Task")
rf_task_var = tk.StringVar(value="seg"); rf_task_menu = mk_combo(c, rf_task_var, RF_TASKS)
rf_task_var.trace_add("write", update_rf_sizes)
c = mk_card(rf); card_label(c,"Mărime")
rf_size_var = tk.StringVar(value="Large"); rf_size_menu = mk_combo(c, rf_size_var, RF_SEG_SIZES)

# MediaPipe
mf = treg(tk.Frame(panel, bg=T("PBG")), "panel"); option_frames["MediaPipe"] = mf
c = mk_card(mf); card_label(c,"Mod")
mp_task_var = tk.StringVar(value="Pose"); mp_task_menu = mk_combo(c, mp_task_var, MP_TASKS)

# Gesturi (Hands) + cădere (Pose)
mpx = mk_card(mf)
gesture_var = tk.BooleanVar(value=False)
fall_cb_var = tk.BooleanVar(value=False)

def _on_gesture():
    global GESTURE_ENABLED; GESTURE_ENABLED = gesture_var.get()
def _on_fall():
    global FALL_ENABLED; FALL_ENABLED = fall_cb_var.get()

gesture_cb = treg(tk.Checkbutton(mpx, text="Control prin gesturi", variable=gesture_var,
                command=_on_gesture, font=("Segoe UI",8), bg=T("CBG"), fg=T("AC"),
                selectcolor=T("PBG"), activebackground=T("CBG"),
                activeforeground=T("AC"), disabledforeground=T("DIM")), "accent_card")
gesture_cb.pack(anchor="w", padx=9, pady=(6,0))
fall_cb = treg(tk.Checkbutton(mpx, text="Detectare cădere", variable=fall_cb_var,
                command=_on_fall, font=("Segoe UI",8), bg=T("CBG"), fg=T("AC"),
                selectcolor=T("PBG"), activebackground=T("CBG"),
                activeforeground=T("AC"), disabledforeground=T("DIM")), "accent_card")
fall_cb.pack(anchor="w", padx=9, pady=(0,4))
mp_hint = treg(tk.Label(mpx, text="palmă→shot · pumn→stop · pinch→rec",
                font=("Segoe UI",7), bg=T("CBG"), fg=T("DIM")), "dim_card")
mp_hint.pack(anchor="w", padx=11, pady=(0,6))

def update_mp_options(*_):
    t = mp_task_var.get()
    gesture_cb.config(state="normal" if t == "Hands" else "disabled")
    fall_cb.config(state="normal" if t == "Pose" else "disabled")
    if t != "Hands": gesture_var.set(False); _on_gesture()
    if t != "Pose":  fall_cb_var.set(False); _on_fall()
mp_task_var.trace_add("write", update_mp_options)
update_mp_options()

# FaceAnalysis
ff = treg(tk.Frame(panel, bg=T("PBG")), "panel"); option_frames["FaceAnalysis"] = ff
c = mk_card(ff); card_label(c,"Analiză")
df_action_var = tk.StringVar(value="Age & Gen"); df_action_menu = mk_combo(c, df_action_var, DF_ACTIONS)

# Recunoaștere + blur
fopt = mk_card(ff)
recog_var = tk.BooleanVar(value=False)
blur_var  = tk.BooleanVar(value=False)

def _on_recog():
    global RECOGNIZE; RECOGNIZE = recog_var.get()
def _on_blur():
    global BLUR_FACES; BLUR_FACES = blur_var.get()

treg(tk.Checkbutton(fopt, text="Recunoaștere (nume)", variable=recog_var,
                     command=_on_recog, font=("Segoe UI",8), bg=T("CBG"), fg=T("AC"),
                     selectcolor=T("PBG"), activebackground=T("CBG"),
                     activeforeground=T("AC")), "accent_card").pack(anchor="w", padx=9, pady=(6,0))
treg(tk.Checkbutton(fopt, text="Blur fețe (anonimizare)", variable=blur_var,
                     command=_on_blur, font=("Segoe UI",8), bg=T("CBG"), fg=T("AC"),
                     selectcolor=T("PBG"), activebackground=T("CBG"),
                     activeforeground=T("AC")), "accent_card").pack(anchor="w", padx=9, pady=(0,6))

# Înregistrare față
enr = mk_card(ff)
card_label(enr, "Înregistrează față")
enroll_name = tk.StringVar()
enr_entry = treg(tk.Entry(enr, textvariable=enroll_name, font=("Segoe UI",9),
                     bg=T("PBG"), fg=T("AC"), insertbackground=T("AC"),
                     relief="flat", highlightthickness=1,
                     highlightbackground=T("BR"), highlightcolor=T("AC")), "entry")
enr_entry.pack(fill="x", padx=11, pady=(0,5), ipady=3)
faces_count_lbl = treg(tk.Label(enr, text=f"{len(face_db)} fețe salvate",
     font=("Segoe UI",7), bg=T("CBG"), fg=T("DIM")), "dim_card")
faces_count_lbl.pack(anchor="w", padx=11)

def do_enroll():
    global enroll_request
    name = enroll_name.get().strip()
    if not running or detector_var.get() != "FaceAnalysis":
        status_var.set("Pornește FaceAnalysis întâi"); return
    if not name:
        status_var.set("Scrie un nume pentru față"); return
    enroll_request = name
    status_var.set(f"Se înregistrează: {name}…")
    enroll_name.set("")

treg(tk.Button(enr, text="＋ Înregistrează", font=("Segoe UI",8,"bold"),
               bg=T("CBG"), fg=GREEN, activebackground=T("BR"),
               relief="flat", cursor="hand2", command=do_enroll),
     "accent_card").pack(fill="x", padx=11, pady=(0,4))

def clear_faces():
    face_db.clear(); save_faces()
    faces_count_lbl.config(text="0 fețe salvate")
    status_var.set("Bază de fețe golită")
treg(tk.Button(enr, text="Șterge toate fețele", font=("Segoe UI",7),
               bg=T("PBG"), fg=T("DIM"), relief="flat", cursor="hand2",
               command=clear_faces), "dim").pack(fill="x", padx=11, pady=(0,6))

for name, frm in option_frames.items():
    (frm.pack(fill="x") if name=="YOLO" else frm.pack_forget())

# Confidence
conf_section = treg(tk.Frame(panel, bg=T("PBG")), "panel")
conf_section.pack(fill="x")
treg(tk.Frame(conf_section, bg=T("BR"), height=1), "sep").pack(fill="x",padx=14,pady=7)
cc = mk_card(conf_section)
conf_var = tk.DoubleVar(value=CONFIDENCE)
conf_row = treg(tk.Frame(cc, bg=T("CBG")), "card"); conf_row.pack(fill="x",padx=11,pady=(6,2))
treg(tk.Label(conf_row, text="Confidence", font=("Segoe UI",8),
     bg=T("CBG"), fg=T("AC")), "accent_card").pack(side="left")
conf_val = treg(tk.Label(conf_row, text=f"{CONFIDENCE:.2f}", font=("Segoe UI",8,"bold"),
                bg=T("CBG"), fg=T("AC")), "accent_card"); conf_val.pack(side="right")
def on_conf(v): conf_val.config(text=f"{float(v):.2f}")
treg(tk.Scale(cc, variable=conf_var, from_=0.05, to=1.0, resolution=0.05,
     orient="horizontal", command=on_conf, bg=T("CBG"), fg=T("DIM"),
     troughcolor=T("BR"), highlightthickness=0, showvalue=False,
     activebackground=T("AC"), bd=0), "scale").pack(fill="x",padx=10,pady=(0,7))

# Confidence live → actualizează variabila globală fără restart
def on_conf_commit(*_):
    global CONFIDENCE; CONFIDENCE = conf_var.get()
conf_var.trace_add("write", on_conf_commit)

# ── Heatmap + Alerte (YOLO / RF-DETR) ────────────────────────
extra_section = treg(tk.Frame(panel, bg=T("PBG")), "panel")
extra_section.pack(fill="x")   # YOLO e default → vizibil de la start
treg(tk.Frame(extra_section, bg=T("BR"), height=1), "sep").pack(fill="x",padx=14,pady=7)

ex = mk_card(extra_section)
heatmap_var = tk.BooleanVar(value=False)
def _on_heatmap():
    global HEATMAP_ENABLED; HEATMAP_ENABLED = heatmap_var.get()
treg(tk.Checkbutton(ex, text="Heatmap prezență", variable=heatmap_var,
                command=_on_heatmap, font=("Segoe UI",8), bg=T("CBG"), fg=T("AC"),
                selectcolor=T("PBG"), activebackground=T("CBG"),
                activeforeground=T("AC")), "accent_card").pack(anchor="w", padx=9, pady=(6,4))

card_label(ex, "Alertă la clasă")
alert_var = tk.StringVar(value="—")
def _on_alert(*_):
    global ALERT_CLASS; ALERT_CLASS = alert_var.get()
alert_var.trace_add("write", _on_alert)
ttk.Combobox(ex, textvariable=alert_var, values=["—"]+COCO_CLASSES,
             state="readonly", font=("Segoe UI",9)).pack(fill="x", padx=11, pady=(0,7))

psep()

# ── Butoane principale ───────────────────────────────────────
btn_start = tk.Button(panel, text="▶  Start",
    font=("Segoe UI",10,"bold"), bg=GREEN, fg=T("FG_BTN"),
    activebackground=GREEN_HV, relief="flat", cursor="hand2",
    pady=9, command=start_detection)
btn_start.pack(fill="x", padx=14, pady=(0,5))

btn_stop = tk.Button(panel, text="⏹  Stop",
    font=("Segoe UI",10,"bold"), bg=RED, fg="#fff",
    activebackground=RED_HV, relief="flat", cursor="hand2",
    pady=9, state="disabled", command=stop_detection)
btn_stop.pack(fill="x", padx=14, pady=(0,5))

# ── Butoane secundare ────────────────────────────────────────
sec_row = treg(tk.Frame(panel, bg=T("PBG")), "panel")
sec_row.pack(fill="x", padx=14, pady=(0,5))

btn_rec = tk.Button(sec_row, text="⏺  Rec",
    font=("Segoe UI",8,"bold"), bg=REC, fg="#fff",
    activebackground=REC_HV, relief="flat", cursor="hand2",
    pady=6, state="disabled", command=toggle_record)
btn_rec.pack(side="left", fill="x", expand=True, padx=(0,4))

btn_shot = treg(tk.Button(sec_row, text="📷",
    font=("Segoe UI",10), bg=T("CBG"), fg=T("AC"),
    activebackground=T("BR"), relief="flat", cursor="hand2",
    pady=6, command=take_screenshot), "accent_card")
btn_shot.pack(side="left", padx=(0,4))

btn_fs = treg(tk.Button(sec_row, text="⛶ Fullscreen",
    font=("Segoe UI",8), bg=T("CBG"), fg=T("AC"),
    activebackground=T("BR"), relief="flat", cursor="hand2",
    pady=6, command=toggle_fullscreen), "accent_card")
btn_fs.pack(side="left", fill="x", expand=True)

btn_theme = treg(tk.Button(panel, text="☀ Light",
    font=("Segoe UI",8), bg=T("CBG"), fg=T("AC"),
    activebackground=T("BR"), relief="flat", cursor="hand2",
    pady=5, command=toggle_theme), "accent_card")
btn_theme.pack(fill="x", padx=14, pady=(0,5))

psep()
status_var = tk.StringVar(value="Inactiv")
treg(tk.Label(panel, textvariable=status_var, font=("Segoe UI",8),
     bg=T("PBG"), fg=T("DIM"), wraplength=230, justify="left"), "dim").pack(padx=16, anchor="w")

pump()              # pornește pompa UI (mereu activă)
root.mainloop()
