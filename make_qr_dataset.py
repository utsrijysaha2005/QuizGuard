"""
FINAL QR dataset builder for qr7_1.py  (works for a fresh build AND for appending to the extracted zip).

Layout written (what qr7_1.py reads; it auto-discovers every version_<V> folder):
    <ROOT>/version_<V>/<benign|malicious>/<class>_version_<V>_<urlid>.png   (clean render)
    <ROOT>/version_<V>/<benign|malicious>/<class>_version_<V>_<urlid>.jpg   (real-world-style render)

Safety rules
  * NEVER deletes or overwrites anything (asserts before every write).
  * New URL ids start after the highest existing id -> no id collisions with the zip's images.
  * Existing images are decoded with the SAME robust decoder + payload cleaning as qr7_1.py (the zip's payloads
    carry a pandas row index that is stripped there); any CSV URL already present is skipped, so no URL is in the
    dataset twice and qr7_1's URL-grouped split stays leak-free.
  * Payload = the bare URL only. Every image is decode-checked with the same decoder qr7_1.py uses.
  * V = TRUE QR version (modules = 17 + 4V), chosen by the qrcode library = smallest version that fits the URL.
    All versions 1..40 are accepted; versions above ~18 are essentially never produced from real URLs.

Usage (run in the folder with the extracted dataset + dataset_phishing.csv):
    python make_qr_dataset_final.py
    python make_qr_dataset_final.py --per-class 1500 --root "Multi-version QR codes dataset"
Needs: pip install qrcode pillow opencv-python pandas numpy   (OpenCV >= 4.8 recommended)
"""
import os, re, sys, glob, random
import numpy as np, pandas as pd, cv2, qrcode
from qrcode.constants import ERROR_CORRECT_L, ERROR_CORRECT_M, ERROR_CORRECT_Q

def _arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default

CSV_CANDIDATES   = ["dataset_phishing_clean.csv", "dataset_phishing.csv"]
ROOT_NAME        = _arg("--root", "Multi-version QR codes dataset")
PER_CLASS        = int(_arg("--per-class", 1000))     # NEW unique URLs per class to add
MAX_URL_LEN      = 500                                # keeps 99.8% of the CSV; covers QR versions up to ~18
ALLOWED_VERSIONS = set(range(1, 41))
SEED             = 42
random.seed(SEED); np.random.seed(SEED)

# ---- identical to qr7_1.py -------------------------------------------------------------------------------------
def _qr_detectors():
    dets = [cv2.QRCodeDetector()]
    if hasattr(cv2, "QRCodeDetectorAruco"): dets.append(cv2.QRCodeDetectorAruco())
    return dets
_DETS = _qr_detectors()

def clean_payload(p):
    p = (p or "").strip()
    m = re.search(r"(?i)\b(?:https?|ftp)://[^\s]+", p)
    if m: return re.sub(r"(?i)^(?:https?|ftp)://(?:www\.)?", "https://", m.group(0))
    p = re.sub(r"\n?Name:.*dtype:.*$", "", p, flags=re.S).strip()
    return re.sub(r"^\d+\s{2,}", "", p)

def decode_qr(img_gray):
    pad = cv2.copyMakeBorder(img_gray, 80, 80, 80, 80, cv2.BORDER_CONSTANT, value=255)
    cands = [img_gray, pad] + [cv2.resize(pad, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) for sc in (0.5, 0.35, 0.25)]
    for det in _DETS:
        for c in cands:
            try: d, _, _ = det.detectAndDecode(c)
            except Exception: continue
            if d and len(d) > 3: return clean_payload(d)
    return ""
# ----------------------------------------------------------------------------------------------------------------

def norm(u):
    u = (u or "").strip().lower()
    u = re.sub(r"^(?:https?|ftp)://", "", u); u = re.sub(r"^www\.", "", u)
    return u.rstrip("/")

def find_root():
    if os.path.isdir(ROOT_NAME): return ROOT_NAME
    base = os.getcwd()
    for r, dirs, _ in os.walk(base):
        if any(re.fullmatch(r"version_\d+", d) for d in dirs): return r
        if r.count(os.sep) - base.count(os.sep) > 4: dirs[:] = []
    return ROOT_NAME                                   # fresh build

OUT = find_root(); os.makedirs(OUT, exist_ok=True)
print("Dataset root:", OUT)
csv = next((c for c in CSV_CANDIDATES if os.path.exists(c)), None)
if csv is None: sys.exit("Put dataset_phishing.csv next to this script.")

FN = re.compile(r"^([a-zA-Z]+)_version_(\d+)_(\d+)\.\w+$")
paths = []
for ext in ("png", "jpg", "jpeg", "bmp"):
    paths += glob.glob(os.path.join(OUT, "version_*", "*", f"*.{ext}"))
max_id = max([int(FN.match(os.path.basename(p)).group(3)) for p in paths if FN.match(os.path.basename(p))], default=-1)
print(f"Existing images: {len(paths)} | highest URL id: {max_id}")

cache = "existing_decoded_urls.txt"
existing = None
if os.path.exists(cache):
    lines = open(cache, encoding="utf-8").read().split("\n")
    if lines and lines[0] == f"#n_images={len(paths)}":
        existing = set(lines[1:]) - {""}; print(f"Loaded {len(existing)} decoded URLs from {cache}")
if existing is None:
    existing = set()
    if paths: print("Decoding existing images once (robust decoder) to avoid duplicate URLs ...")
    for i, p in enumerate(paths):
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if g is not None:
            d = decode_qr(g)
            if d: existing.add(norm(d))
        if i % 500 == 0 and i: print(f"  {i}/{len(paths)}")
    open(cache, "w", encoding="utf-8").write(f"#n_images={len(paths)}\n" + "\n".join(sorted(existing)))
    print(f"  {len(existing)} distinct existing URLs cached.")

df = pd.read_csv(csv, usecols=["url", "status"])
df["url"] = df["url"].astype(str).str.strip()
df = df[(df.url.str.len() <= MAX_URL_LEN) & df.url.str.match(r"^https?://", case=False)]
df["key"] = df.url.map(norm); df = df.drop_duplicates("key")
n0 = len(df); df = df[~df.key.isin(existing)]
print(f"CSV URLs usable: {n0} | not yet in the dataset: {len(df)}")
parts = []
for status, cls in (("legitimate", "benign"), ("phishing", "malicious")):
    s = df[df.status.str.lower() == status]
    parts.append(s.sample(min(PER_CLASS, len(s)), random_state=SEED).assign(cls=cls))
data = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
data["urlid"] = np.arange(max_id + 1, max_id + 1 + len(data))
print("New URLs to render:", data.cls.value_counts().to_dict())

def decodes(img, want):                      # same decoder + cleaning as qr7_1.py
    return decode_qr(img) == clean_payload(want)

def make_qr(url, ec, box, border):
    qr = qrcode.QRCode(version=None, error_correction=ec, box_size=box, border=border)
    qr.add_data(url); qr.make(fit=True); return qr

def render_clean(url):
    qr = make_qr(url, ERROR_CORRECT_M, 10, 2)
    return qr.version, np.array(qr.make_image(fill_color="black", back_color="white").convert("L"))

def render_real(url):
    ec = random.choice([ERROR_CORRECT_L, ERROR_CORRECT_M, ERROR_CORRECT_Q])
    qr = make_qr(url, ec, random.randint(6, 14), random.choice([2, 3, 4]))
    fg = random.choice([(0,0,0),(20,20,20),(10,30,90),(60,20,20),(0,70,40)])
    bg = random.choice([(255,255,255),(250,250,245),(240,245,255)])
    rgb = np.array(qr.make_image(fill_color=fg, back_color=bg).convert("RGB"))
    h, w = rgb.shape[:2]
    if random.random() < 0.35:
        cv2.putText(rgb, random.choice(["TQRCG","QR","scan me","qrgen"]), (int(w*.62), h-max(4,int(h*.015))),
                    cv2.FONT_HERSHEY_SIMPLEX, max(.3, w/900), (90,90,90), 1, cv2.LINE_AA)
    s = random.uniform(.55, 1.4)
    rgb = cv2.resize(rgb, None, fx=s, fy=s, interpolation=random.choice([cv2.INTER_AREA, cv2.INTER_LINEAR]))
    if random.random() < .5: rgb = cv2.GaussianBlur(rgb, (3,3), 0)
    ok, buf = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, random.randint(55, 92)])
    return qr.version, cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY), buf

n_png = n_jpg = skip_dec = skip_ver = 0
rows = []
for i, r in data.iterrows():
    url, cls, uid = r.url, r.cls, int(r.urlid); wrote = False
    v, img = render_clean(url)
    if v not in ALLOWED_VERSIONS: skip_ver += 1
    elif decodes(img, url):
        d = os.path.join(OUT, f"version_{v}", cls); os.makedirs(d, exist_ok=True)
        p = os.path.join(d, f"{cls}_version_{v}_{uid}.png"); assert not os.path.exists(p), p
        cv2.imwrite(p, img); n_png += 1; wrote = True
    else: skip_dec += 1
    for _ in range(3):
        v2, g, buf = render_real(url)
        if v2 in ALLOWED_VERSIONS and decodes(g, url):
            d2 = os.path.join(OUT, f"version_{v2}", cls); os.makedirs(d2, exist_ok=True)
            p2 = os.path.join(d2, f"{cls}_version_{v2}_{uid}.jpg"); assert not os.path.exists(p2), p2
            open(p2, "wb").write(buf.tobytes()); n_jpg += 1; wrote = True; break
    if wrote: rows.append((uid, cls, url))
    if i % 200 == 0: print(f"  {i}/{len(data)}")

lab = pd.DataFrame(rows, columns=["urlid", "cls", "url"]); lab.to_csv("qr_dataset_labels_appended.csv", index=False)
print(f"\nAdded {n_png} PNG + {n_jpg} JPG for {len(lab)} new URLs "
      f"(clean renders skipped: {skip_ver} version, {skip_dec} undecodable).")
print("Added class counts:", lab.cls.value_counts().to_dict())
print("Version folders now:", sorted(int(x.split('_')[1]) for x in os.listdir(OUT) if re.fullmatch(r'version_\d+', x)))
print("Next: run qr7_1.py (it auto-discovers all version folders), then app.py.")