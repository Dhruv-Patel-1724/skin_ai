"""AI pipeline
face -> photo-quality gate -> skin type (whole face + 5 skin zones, flip-TTA)
     -> lesion detector (whole face + 4 zoomed tiles) -> false-detection filter (ear, jewellery, eyes)
     -> split lesions into  ACNE (comedones: blackhead/whitehead)  and  PIMPLES (inflamed: papule/pustule/nodule)
"""
import ast
from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageOps

SKIN_MODEL_ID = "dima806/skin_types_image_detection"        # oily / dry / normal
ACNE_REPO, ACNE_FILE = "mufasabrownie/glowlytics-skin-models", "acne_detector.onnx"

ACNE_CONF, ACNE_NMS = 0.25, 0.45   # higher conf = fewer false spots, lower = more spots
W_FULL = 0.5                       # weight of whole-face prediction (rest = skin-zone prediction)
MAX_LESION_FRAC = 0.12             # a lesion box can be at most 12% of face width
RING_SKIN_MIN = 0.60               # area around a lesion must be >= 60% skin colour (rejects ear/jewellery/hair)
COMBO_TZONE_OILY, COMBO_CHEEK_OILY = 50, 35
RED_PIMPLE_CONTRAST = 7           # spot redder than the skin around it by this much (Lab a*) -> counted as PIMPLE; set 999 to switch off

DEFAULT_NAMES = ["comedone", "papule", "pustule", "nodule"]
ACNE_WORDS = ("comed", "blackhead", "whitehead", "milia")
PIMPLE_WORDS = ("papul", "pustul", "nodul", "cyst", "pimple", "inflam")

# zones as fractions of the detected face box (x: of width, y: of height)
ZONES = {
    "Forehead": (0.25, -0.14, 0.75, 0.10),
    "Nose": (0.40, 0.35, 0.60, 0.62),
    "Left cheek": (0.08, 0.52, 0.32, 0.78),
    "Right cheek": (0.68, 0.52, 0.92, 0.78),
    "Chin": (0.35, 0.82, 0.65, 0.98),
}

TIPS = {
    "oily": ["Use a gentle gel/foaming cleanser twice a day.",
             "Choose oil-free, non-comedogenic moisturiser and sunscreen.",
             "Niacinamide or salicylic-acid products may help (patch-test first)."],
    "dry": ["Use a mild, creamy cleanser; avoid very hot water.",
            "Moisturise right after washing (ceramides / hyaluronic acid).",
            "Use sunscreen daily and drink enough water."],
    "normal": ["Keep a simple routine: cleanse, moisturise, sunscreen.",
               "Re-check your skin when the season changes."],
    "combination": ["Treat zones differently: light gel on the oily T-zone, richer cream on dry cheeks.",
                    "Use a gentle cleanser and non-comedogenic sunscreen."],
}


@dataclass
class Result:
    error: str = ""
    warnings: list = field(default_factory=list)
    skin: dict = field(default_factory=dict)          # oily/dry/normal %
    skin_type: str = ""                                # oily / dry / normal / combination
    confidence: float = 0.0
    zones: list = field(default_factory=list)
    lesions: list = field(default_factory=list)        # dicts: box, conf, type, group
    type_counts: dict = field(default_factory=dict)
    acne_count: int = 0
    pimple_count: int = 0
    total: int = 0
    acne_index: float = 0.0
    pimple_index: float = 0.0
    acne_share: float = 0.0
    pimple_share: float = 0.0
    level: str = "Clear"
    ignored: int = 0
    class_names: list = field(default_factory=list)
    img_acne: np.ndarray = None
    img_pimple: np.ndarray = None
    quality: str = ""


# ---------------------------------------------------------------- helpers
def load_image(file, max_w=1280) -> np.ndarray:
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    if img.width > max_w:
        img = img.resize((max_w, int(img.height * max_w / img.width)))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def letterbox(img, size):
    h, w = size
    r = min(h / img.shape[0], w / img.shape[1])
    nh, nw = int(round(img.shape[0] * r)), int(round(img.shape[1] * r))
    res = cv2.resize(img, (nw, nh))
    canvas = np.full((h, w, 3), 114, np.uint8)
    dh, dw = (h - nh) // 2, (w - nw) // 2
    canvas[dh:dh + nh, dw:dw + nw] = res
    return canvas, r, dw, dh


def decode_yolo(out, ratio, dw, dh, conf_thr, nms_thr, max_w, max_h):
    """YOLOv8 raw output (1, 4+nc, N) -> [(x1,y1,x2,y2,conf,class_id)] in image pixels."""
    pred = np.squeeze(out)
    if pred.ndim != 2:
        return []
    if pred.shape[0] < pred.shape[1]:
        pred = pred.T
    scores = pred[:, 4:]
    conf, cls = scores.max(1), scores.argmax(1)
    keep = conf >= conf_thr
    pred, conf, cls = pred[keep], conf[keep], cls[keep]
    if len(pred) == 0:
        return []
    cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    x1, y1 = (cx - w / 2 - dw) / ratio, (cy - h / 2 - dh) / ratio
    bw, bh = w / ratio, h / ratio
    boxes = [[float(a), float(b), float(c), float(d)] for a, b, c, d in zip(x1, y1, bw, bh)]
    idx = np.array(cv2.dnn.NMSBoxes(boxes, conf.tolist(), conf_thr, nms_thr)).flatten()
    res = []
    for i in idx:
        x, y, bw_, bh_ = boxes[i]
        res.append((max(0, int(x)), max(0, int(y)), min(max_w, int(x + bw_)),
                    min(max_h, int(y + bh_)), float(conf[i]), int(cls[i])))
    return res


def merge_boxes(cands, nms_thr):
    if not cands:
        return []
    boxes = [[a, b, c - a, d - b] for a, b, c, d, *_ in cands]
    confs = [float(x[4]) for x in cands]
    idx = np.array(cv2.dnn.NMSBoxes(boxes, confs, 0.0, nms_thr)).flatten()
    return [cands[i] for i in idx]


def skin_mask(bgr):
    return cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb), (0, 133, 77), (255, 173, 127)) > 0


def face_ellipse(rel):
    rx, ry, w, h = rel
    return (rx + w / 2, ry + 0.42 * h, 0.52 * w, 0.62 * h)      # (cx, cy, semi-x, semi-y) incl. forehead


def keep_lesion(box, face_w, ellipse, mask, eyes):
    """False-detection filter: size, face oval (drops ears), eyes, and skin colour around the box (drops jewellery/hair)."""
    a, b, c, d = box[:4]
    bw, bh = c - a, d - b
    if bw < 4 or bh < 4 or bw > MAX_LESION_FRAC * face_w or bh > MAX_LESION_FRAC * face_w:
        return False
    if not 0.4 < bw / max(bh, 1) < 2.5:
        return False
    cx, cy = (a + c) / 2, (b + d) / 2
    ex, ey, ax, ay = ellipse
    if ((cx - ex) / ax) ** 2 + ((cy - ey) / ay) ** 2 > 1:
        return False
    for (x, y, w, h) in eyes:
        if x - 0.2 * w <= cx <= x + 1.2 * w and y - 0.3 * h <= cy <= y + 1.3 * h:
            return False
    if mask is not None:
        H, W = mask.shape
        pad = int(max(bw, bh) * 0.8)
        reg = mask[max(b - pad, 0):min(d + pad, H), max(a - pad, 0):min(c + pad, W)]
        if reg.size and reg.mean() < RING_SKIN_MIN:
            return False
    return True


def read_class_names(sess):
    try:
        raw = (sess.get_modelmeta().custom_metadata_map or {}).get("names")
        d = ast.literal_eval(raw)
        return [str(d[i]) for i in sorted(d)]
    except Exception:
        return list(DEFAULT_NAMES)


def redness_contrast(face, box):
    """How much redder (Lab a*) the CORE of the spot is than the skin right around it."""
    a, b, c, d = box[:4]
    lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB)[:, :, 1].astype(np.float32)
    pad = max(c - a, d - b)
    inner = lab[b:d, a:c]
    outer = lab[max(b - pad, 0):d + pad, max(a - pad, 0):c + pad]
    if inner.size == 0 or outer.size <= inner.size:
        return 0.0
    mx, my = int((c - a) * 0.25), int((d - b) * 0.25)         # core = middle 50% (box edges are mostly plain skin)
    core = lab[b + my:d - my, a + mx:c - mx]
    if core.size == 0:
        core = inner
    ring = (outer.sum() - inner.sum()) / (outer.size - inner.size)
    return float(core.mean() - ring)


def lesion_group(face, box, name):
    """-> (group, source, redness). 'acne' = non-inflamed comedones, 'pimple' = inflamed spots.
    The model's class name decides first; a clearly red spot is promoted to 'pimple'."""
    red = redness_contrast(face, box)
    n = name.lower()
    if any(k in n for k in PIMPLE_WORDS):
        return "pimple", "model", red
    if any(k in n for k in ACNE_WORDS):
        return ("pimple", "redness", red) if red >= RED_PIMPLE_CONTRAST else ("acne", "model", red)
    return ("pimple" if red >= RED_PIMPLE_CONTRAST else "acne"), "redness", red     # unknown class name


def draw_boxes(face, items, color):
    img = face.copy()
    for i, l in enumerate(items, 1):
        a, b, c, d = l["box"]
        cv2.rectangle(img, (a, b), (c, d), color, 2)
        cv2.putText(img, str(i), (a, max(b - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def quality_check(face):
    g = cv2.cvtColor(cv2.resize(face, (256, 256)), cv2.COLOR_BGR2GRAY)
    blur, bright = cv2.Laplacian(g, cv2.CV_64F).var(), float(g.mean())
    msgs, block = [], False
    if blur < 25:
        msgs.append("Photo is too blurry – hold the camera steady and retake."); block = True
    elif blur < 60:
        msgs.append("Photo is slightly blurry; results may be less accurate.")
    if bright < 50:
        msgs.append("Too dark – face the light and retake."); block = True
    elif bright > 225:
        msgs.append("Too bright / overexposed – avoid direct flash and retake."); block = True
    if face.shape[1] < 120:
        msgs.append("Face is small in the photo; move closer for better accuracy.")
    return (not block), msgs, f"blur={blur:.0f};brightness={bright:.0f}"


# ---------------------------------------------------------------- analyzer
class Analyzer:
    def __init__(self):
        import onnxruntime as ort
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import pipeline

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.skin_pipe = pipeline("image-classification", model=SKIN_MODEL_ID,
                                  device=0 if self.device == "cuda" else -1)
        prov = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                if p in ort.get_available_providers()]
        self.acne_sess = ort.InferenceSession(hf_hub_download(ACNE_REPO, ACNE_FILE), providers=prov)
        self.names = read_class_names(self.acne_sess)
        self.cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
        try:  # warm-up: first real user does not wait for GPU / ONNX initialisation
            self.skin_pipe(Image.new("RGB", (224, 224), (180, 140, 120)))
            self.detect_lesions(np.full((320, 320, 3), 150, np.uint8))
        except Exception:
            pass

    # -- face ------------------------------------------------------------
    def detect_face(self, bgr):
        gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        faces = self.cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))
        if len(faces) == 0:
            return None, None, None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        x0, y0 = max(int(x - 0.1 * w), 0), max(int(y - 0.15 * h), 0)
        x1, y1 = min(int(x + 1.1 * w), bgr.shape[1]), min(int(y + 1.1 * h), bgr.shape[0])
        return bgr[y0:y1, x0:x1], (x0, y0), (int(x), int(y), int(w), int(h))

    def find_eyes(self, face, rel):
        try:
            if self.eye_cascade.empty():
                return []
            rx, ry, w, h = rel
            roi = cv2.cvtColor(face[ry:ry + int(0.6 * h), rx:rx + w], cv2.COLOR_BGR2GRAY)
            eyes = self.eye_cascade.detectMultiScale(roi, 1.1, 6, minSize=(max(w // 10, 12),) * 2)
            return [(rx + int(x), ry + int(y), int(a), int(b)) for x, y, a, b in eyes]
        except Exception:
            return []

    # -- skin type -------------------------------------------------------
    def _classify(self, pil_images):
        outs = self.skin_pipe(pil_images, top_k=3, batch_size=8)
        if outs and isinstance(outs[0], dict):
            outs = [outs]
        res = []
        for o in outs:
            d = {"oily": 0.0, "dry": 0.0, "normal": 0.0}
            for it in o:
                k = it["label"].strip().lower()
                if k in d:
                    d[k] += it["score"]
            s = sum(d.values()) or 1.0
            res.append({k: v / s * 100 for k, v in d.items()})
        return res

    def skin_analysis(self, face, rel, mask):
        rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        a, b = self._classify([Image.fromarray(rgb), Image.fromarray(np.ascontiguousarray(rgb[:, ::-1]))])
        full = {k: (a[k] + b[k]) / 2 for k in a}                      # flip test-time augmentation
        rx, ry, w, h = rel
        patches, names = [], []
        for name, (fx0, fy0, fx1, fy1) in ZONES.items():
            x0, x1 = max(int(rx + fx0 * w), 0), min(int(rx + fx1 * w), face.shape[1])
            y0, y1 = max(int(ry + fy0 * h), 0), min(int(ry + fy1 * h), face.shape[0])
            if x1 - x0 < 40 or y1 - y0 < 40:
                continue
            if mask is not None and mask[y0:y1, x0:x1].mean() < 0.55:   # hair / glasses -> skip zone
                continue
            patches.append(Image.fromarray(cv2.cvtColor(face[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)))
            names.append(name)
        zones = [{"name": n, **p} for n, p in zip(names, self._classify(patches))] if patches else []
        zavg = {k: float(np.mean([z[k] for z in zones])) for k in full} if zones else None
        skin = {k: W_FULL * full[k] + (1 - W_FULL) * zavg[k] for k in full} if zavg else dict(full)
        return {"full": full, "zavg": zavg, "skin": skin, "zones": zones}

    # -- lesions ---------------------------------------------------------
    def _lesions_single(self, img):
        inp = self.acne_sess.get_inputs()[0]
        sh = inp.shape
        H = sh[2] if isinstance(sh[2], int) else 640
        W = sh[3] if isinstance(sh[3], int) else 640
        im, r, dw, dh = letterbox(img, (H, W))
        blob = np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1))[None].astype(np.float32) / 255.0
        out = self.acne_sess.run(None, {inp.name: blob})[0]
        return decode_yolo(out, r, dw, dh, ACNE_CONF, ACNE_NMS, img.shape[1], img.shape[0])

    def detect_lesions(self, face):
        """Whole face + four overlapping zoomed tiles (small spots look bigger), merged with NMS."""
        h, w = face.shape[:2]
        cands = list(self._lesions_single(face))
        th, tw = int(h * 0.6), int(w * 0.6)
        for y0 in (0, h - th):
            for x0 in (0, w - tw):
                for (a, b, c, d, cf, k) in self._lesions_single(face[y0:y0 + th, x0:x0 + tw]):
                    cands.append((a + x0, b + y0, c + x0, d + y0, cf, k))
        return merge_boxes(cands, ACNE_NMS)

    # -- full pipeline ---------------------------------------------------
    def run(self, bgr, progress=lambda msg, p: None) -> Result:
        progress("🧑 Detecting face…", 8)
        face, origin, box = self.detect_face(bgr)
        if face is None:
            return Result(error="Face not detected. Use a clear, front-facing photo in good light.")
        rel = (box[0] - origin[0], box[1] - origin[1], box[2], box[3])
        rx, ry, w, h = rel

        progress("💡 Checking photo quality…", 20)
        ok, msgs, qtxt = quality_check(face)
        if not ok:
            return Result(error=" ".join(msgs))
        mask = skin_mask(face)
        if mask[ry:ry + h, rx:rx + w].mean() < 0.30:        # skin colour not reliable -> skip colour-based filters
            mask = None

        progress("🧬 Analysing skin type (face + 5 zones)…", 40)
        sk = self.skin_analysis(face, rel, mask)
        skin, zones = sk["skin"], sk["zones"]
        top = max(skin, key=skin.get)
        conf = skin[top]
        tz = [z["oily"] for z in zones if z["name"] in ("Forehead", "Nose")]
        ch = [z["oily"] for z in zones if "cheek" in z["name"]]
        if tz and ch and np.mean(tz) >= COMBO_TZONE_OILY and np.mean(ch) < COMBO_CHEEK_OILY:
            top, conf = "combination", float(np.mean(tz))

        progress("🔬 Detecting acne & pimples…", 68)
        cands = self.detect_lesions(face)

        progress("🧹 Removing false detections (ear, jewellery, eyes)…", 88)
        eyes, ell = self.find_eyes(face, rel), face_ellipse(rel)
        kept = [c for c in cands if keep_lesion(c, w, ell, mask, eyes)]
        lesions = []
        for (a, b, c, d, cf, k) in kept:
            name = self.names[k] if k < len(self.names) else "lesion"
            grp, src, red = lesion_group(face, (a, b, c, d), name)
            lesions.append({"box": (a, b, c, d), "conf": cf, "type": name.title(), "group": grp,
                            "source": src, "red": round(red, 1)})
        acne = [l for l in lesions if l["group"] == "acne"]
        pim = [l for l in lesions if l["group"] == "pimple"]
        total = len(lesions)
        level = "Clear" if total == 0 else "Mild" if total < 5 else "Moderate" if total < 13 else "Severe"

        warnings = list(msgs)
        if top != "combination" and conf < 50:
            warnings.append("The AI is not very sure about the skin type; retake in natural light.")
        return Result(
            warnings=warnings, skin=skin, skin_type=top, confidence=conf, zones=zones, lesions=lesions,
            type_counts=dict(Counter(l["type"] for l in lesions)),
            acne_count=len(acne), pimple_count=len(pim), total=total,
            acne_index=min(100.0, len(acne) / 10 * 100), pimple_index=min(100.0, len(pim) / 10 * 100),
            acne_share=len(acne) / total * 100 if total else 0.0,
            pimple_share=len(pim) / total * 100 if total else 0.0,
            level=level, ignored=len(cands) - len(kept), class_names=list(self.names),
            img_acne=draw_boxes(face, acne, (255, 170, 0)),
            img_pimple=draw_boxes(face, pim, (60, 60, 255)), quality=qtxt)
