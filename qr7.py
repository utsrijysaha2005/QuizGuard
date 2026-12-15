"""
=============================================================================
QR CODE MALICIOUS-URL CLASSIFICATION — ML vs DL vs HYBRID  (LEAKAGE-AUDITED, rev. 4)
=============================================================================
Research question: on the SAME real QR dataset / split / environment, does a Hybrid
(ML + DL representations) outperform stand-alone ML and stand-alone DL?
This script does NOT assume the answer; if Hybrid does not win, that is the result.

PROTOCOL (every decision uses TRAINING data only; the test set is touched once)
  1. ONE outer URL-grouped 80/20 split -> TRAIN / TEST. Groups = URL IDs, additionally merged when two IDs
     decode to the same (normalised) URL text, so no URL can sit on both sides of ANY split.
  2. TRAIN is cross-validated with K URL-grouped folds. ALL tiers are scored with the SAME model-selection
     metric: mean (± sample-std) over the SAME K folds of Balanced Accuracy at the fixed threshold 0.5.
     Pooled-OOF BalAcc is printed only as a diagnostic.
  3. Scalers (and every other fitted preprocessing step) are fitted inside each training portion only.
  4. Early stopping uses a URL-group-disjoint slice carved from the TRAINING portion (never the CV
     validation fold, never Meta-Train).
  5. Hybrid-Stack (OOF stacking over all training rows) is evaluated with NESTED CV and is the DEPLOYABLE
     Hybrid. Hybrid-Holdout (embedding stacking on a 25% Meta-Train split) is kept as an ABLATION: its CV
     uses far less data, so it is not comparable with ML/DL CV and cannot be selected for deployment.
  6. Deployed tier = argmax of the CV scores of {ML, DL, Hybrid-Stack}. Test predictions are computed only
     after that choice is frozen.
  7. Statistics: URL-cluster paired bootstrap CI of the metric DIFFERENCE + paired group permutation test
     (+ group-level McNemar). The "CIs do not overlap" rule is NOT used.

MODEL DESCRIPTIONS (exactly what the code builds)
  tabular_dnn   : Dense128-BN-Dense64-BN-Dense32('pen')-Softmax on 178 scaled engineered features.
  image_cnn     : 64x64x1 QR bitmap -> MobileNetV2-based transfer learning with a FROZEN ImageNet backbone
                  (only the Dense32 'pen' + Softmax head is trained). If ImageNet weights cannot be
                  loaded the code falls back to a small depthwise-separable CNN trained from scratch and
                  reports which one was used (arch_used).
  url_text_model: FastText-style hashed char-n-gram model: Embedding(mask_zero)->GlobalAveragePooling1D->Dense16('pen')
                  ->Dropout->Softmax. It contains NO Conv1D and NO LSTM and must not be described as CNN+LSTM.
QR version feature: see QR_VERSION_MODE below and the diagnostics printed at run time.
REVISION 4 ADDITIONS (the leakage protocol above is unchanged and still applies to every new model)
  * ML tier: 22 algorithms from 11 families (linear, discriminant/Bayes, kernel, instance, MLP, trees, bagged trees, boosting,
    XGBoost, LightGBM, CatBoost, voting). DL tier: many more architectures (see the DL section for the exact list).
  * Hybrid-Stack members = the best model of EACH algorithm family (chosen from outer-CV scores only), so every kind of
    algorithm that works on this data is combined; heads: LogReg, LogReg(C=0.1), LightGBM, XGBoost, XGBoost(regularized), CatBoost.
  * Every ML / DL / Hybrid model is reported separately with Accuracy, Precision, Recall (+F1, BalAcc, AUCs): CV mean±std (what
    selection used) next to held-out TEST numbers (report only). Full tables are saved as CSV in the output folder.
  * No selection step ever looks at the test set; if the best Hybrid does not win in CV, it is NOT deployed.
Determinism: seeds fixed and TF op-determinism requested; bit-exact reproducibility is NOT guaranteed.
=============================================================================
"""
import warnings, os, time, pickle, glob, re, json, random, platform, hashlib
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import pandas as pd
import cv2
import sklearn
from collections import Counter
from itertools import combinations
from urllib.parse import urlparse
from tabulate import tabulate

from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
                              recall_score, f1_score, roc_auc_score, average_precision_score,
                              matthews_corrcoef, confusion_matrix, roc_curve, precision_recall_curve)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, AdaBoostClassifier, BaggingClassifier, VotingClassifier)
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import SGDClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from scipy.stats import binomtest, chi2_contingency

import xgboost as xgb
import lightgbm as lgb
import catboost
from catboost import CatBoostClassifier

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical
try:
    from tensorflow.keras.optimizers import AdamW
except ImportError:
    from tensorflow.keras.optimizers.experimental import AdamW

# =============================================================================
# CONFIGURATION
# =============================================================================
# =============================================================================
# ROBUST QR DECODER (same logic as app.py so training and serving see identical payloads).
# The plain cv2.QRCodeDetector fails on almost every version-30/40 image; QRCodeDetectorAruco (OpenCV >= 4.8)
# plus padding/downscaling decodes them.
# =============================================================================
def _qr_detectors():
    dets = [cv2.QRCodeDetector()]
    if hasattr(cv2, "QRCodeDetectorAruco"):
        dets.append(cv2.QRCodeDetectorAruco())
    return dets

def clean_payload(p):
    """The dataset's QR codes encode a pandas printout ("100000    https://...\nName: url, dtype: object") whose leading
    ROW INDEX separates the classes perfectly (benign 100000-100049, malicious 416254-416303) -> label leak.
    Keep ONLY the URL (or, for non-URL payloads, the text with those artefacts stripped)."""
    p = (p or "").strip()
    m = re.search(r"(?i)\b(?:https?|ftp)://[^\s]+", p)
    if m:
        # SECOND DATASET SHORTCUT: every benign URL is "https://www.*" while ~85% of malicious ones are not (a scheme/www
        # rule alone scores 94%). Canonicalise the prefix so the models must judge host + path, and so a legitimate
        # "http://shop.com" or "https://bank.com" (no www) is not flagged merely for lacking "www.".
        return re.sub(r"(?i)^(?:https?|ftp)://(?:www\.)?", "https://", m.group(0))
    p = re.sub(r"\n?Name:.*dtype:.*$", "", p, flags=re.S).strip()
    p = re.sub(r"^\d+\s{2,}", "", p)
    return p

def decode_qr(img_gray):
    pad = cv2.copyMakeBorder(img_gray, 80, 80, 80, 80, cv2.BORDER_CONSTANT, value=255)
    cands = [img_gray, pad] + [cv2.resize(pad, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA) for sc in (0.5, 0.35, 0.25)]
    for det in _qr_detectors():
        for c in cands:
            try:
                d, _, _ = det.detectAndDecode(c)
            except Exception:
                continue
            if d and len(d) > 3:
                return clean_payload(d)
    return ""


SEED = 42
DETERMINISTIC_TF = True

def seed_everything(seed=SEED):
    random.seed(seed); np.random.seed(seed)
    try:
        keras.utils.set_random_seed(seed)
    except Exception:
        tf.random.set_seed(seed)

seed_everything(SEED)
if DETERMINISTIC_TF:
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception as _e:
        print(f"  (TF op-determinism unavailable: {_e})")

QUICK_MODE       = False   # numbers for a paper must come from QUICK_MODE=False
N_OUTER_SPLITS   = 5       # one grouped 80/20 hold-out is carved from this
N_CV_FOLDS       = 3 if QUICK_MODE else 5
N_INNER_FOLDS    = 2 if QUICK_MODE else 3
EPOCHS           = 15 if QUICK_MODE else 80
BATCH            = 16
N_CLS            = 2
N_BOOT           = 500 if QUICK_MODE else 3000
N_PERM           = 2000 if QUICK_MODE else 10000
ES_FRAC          = 0.15    # URL-group-disjoint share of each training portion used for early stopping
HYBRID_ES_FRAC   = 0.20
HYBRID_META_FRAC = 0.25
K_ML_STACK       = 3       # ML members of the hybrid = best model of each of the K best ML FAMILIES (CV only)
K_DL_STACK       = 3       # DL members of the hybrid = best model of each of the K best DL FAMILIES (CV only)
AE_EPOCHS        = 15 if QUICK_MODE else 40   # unsupervised autoencoder pre-training epochs (labels unused)
THRESHOLD        = 0.5     # fixed a priori for ALL tiers; never tuned on any data
LOGIT_EPS        = 1e-6
SMOKE_N          = 32
PRIMARY_METRIC   = "balanced_accuracy"
# QR version feature (see audit): "keep_one" -> slot 0 = version/40 (the redundant raw copy in slot 49 is
# now a constant 0 'reserved' slot so the 50-/178-dim layout is unchanged); "none" -> both slots constant 0
# (use this for the ablation / if the deployed app cannot supply the version).
USE_IMAGE_CNN    = False       # image_cnn scored ~chance in every experiment (CV 56%, test 55%); True re-enables it (slow)
USE_IMAGE_ARCHS = True        # mini-ResNet / VGG / DenseNet / ViT / conv-autoencoder on the 64x64 bitmap (slow on CPU; set False to skip)
QR_VERSION_MODE  = "none"      # FIXED: folder "version_2" actually holds version 4-5 codes, so the version is not a reliable input
assert QR_VERSION_MODE in ("keep_one", "none")
OUT_DIR          = "."
FIG_DIR          = "qr_experiment_outputs"
os.makedirs(FIG_DIR, exist_ok=True)

def make_opt(lr, wd=1e-4, clipnorm=1.0):
    return AdamW(learning_rate=lr, weight_decay=wd, clipnorm=clipnorm)

CB_FACTORY = lambda: [
    EarlyStopping(monitor="val_loss", mode="min", patience=10 if not QUICK_MODE else 5,
                  restore_best_weights=True, verbose=0),
    ReduceLROnPlateau(monitor="val_loss", mode="min", factor=0.5,
                       patience=5 if not QUICK_MODE else 2, min_lr=1e-5, verbose=0),
]
LOSS = keras.losses.CategoricalCrossentropy(label_smoothing=0.05)

SOFTWARE = {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
            "sklearn": sklearn.__version__, "tensorflow": tf.__version__,
            "xgboost": getattr(xgb, "__version__", "?"), "lightgbm": getattr(lgb, "__version__", "?"),
            "catboost": getattr(catboost, "__version__", "?")}
T0 = time.time()
print("="*78)
print("  QR MALICIOUS-URL CLASSIFICATION — GROUPED, LEAKAGE-AUDITED EXPERIMENT (rev.4)")
print(f"  QUICK_MODE={QUICK_MODE} N_CV_FOLDS={N_CV_FOLDS} N_INNER_FOLDS={N_INNER_FOLDS} SEED={SEED} "
      f"THRESHOLD={THRESHOLD} QR_VERSION_MODE={QR_VERSION_MODE}")
print(f"  Software: {SOFTWARE}")
print("="*78)

# =============================================================================
# DATASET DISCOVERY  (label: benign=0, malicious=1 = POSITIVE class for every metric)
# =============================================================================
DATASET_ROOT = "Multi-version QR codes dataset"
VERSIONS     = ["version_1","version_2", "version_3", "version_4", "version_5", "version_6","version_7","version_8","version_9","version_10","version_11","version_12","version_13","version_14","version_15","version_16","version_17","version_18","version_19","version_20","version_21","version_22","version_23","version_24","version_25","version_26","version_27","version_28","version_29","version_30","version_31","version_32","version_33","version_34","version_35","version_36","version_37","version_38","version_39","version_40"]
CLASS_NAMES  = {"benign": 0, "malicious": 1, "malignant": 1, "phishing": 1, "malware": 1}
LABEL_MAP    = {"benign": 0, "malicious": 1}
FNAME_RE     = re.compile(r"^([a-zA-Z]+)_version_(\d+)_(\d+)\.\w+$")

def find_dataset(name):
    for c in [name, os.path.join(os.getcwd(), name)]:
        if os.path.isdir(c): return c
    for root, dirs, _ in os.walk(os.getcwd()):
        for d in dirs:
            if d.lower().replace(" ", "_") == name.lower().replace(" ", "_"):
                return os.path.join(root, d)
        if root.count(os.sep) > 6: break
    return None

dp = find_dataset(DATASET_ROOT)
if dp is None:
    raise FileNotFoundError(f"Dataset '{DATASET_ROOT}' not found. CWD={os.getcwd()}")
print(f"\n  Dataset: {dp}")
VERSIONS = sorted([d for d in os.listdir(dp) if re.fullmatch(r"version_\d+", d)], key=lambda x: int(x.split("_")[1]))
print(f"  Version folders found: {VERSIONS}")

# =============================================================================
# QR NORMALISATION (identical to app.py): every image is re-rendered to ONE convention (symbol only, 10 px/module,
# 2-module white border, binary dark-on-light) before pixel features / CNN input, so training images and the images a
# user uploads (screenshots, logos, blur, other resolutions) look alike to the pixel models.
# =============================================================================
TRAINED_QR_VERSIONS = list(range(1, 41))

def _candidates(img_gray):
    """Yield image variants: raw, white-padded (adds the quiet zone many tight crops lack), and downscaled copies
    (the OpenCV detector fails on very large dense symbols)."""
    yield img_gray
    pad = cv2.copyMakeBorder(img_gray, 80, 80, 80, 80, cv2.BORDER_CONSTANT, value=255)
    yield pad
    for s in (0.5, 0.35, 0.25):
        yield cv2.resize(pad, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

def _detect_quad(img_gray):
    """Corner points (4x2, float32, in ORIGINAL image coordinates) of the QR symbol, or None."""
    for det in _qr_detectors():
        for k, cand in enumerate(_candidates(img_gray)):
            try:
                ok, pts = det.detect(cand)
            except Exception:
                continue
            if ok and pts is not None:
                pts = pts.reshape(4, 2).astype(np.float32)
                if k >= 1: pts -= 80 * (1 if k == 1 else 0)              # undo padding offset
                if k >= 2:
                    sc = (0.5, 0.35, 0.25)[k - 2]; pts = (pts / sc) - 80  # undo scale, then padding
                return pts
    return None

def estimate_qr_version(img_gray):
    """Estimate the QR module count from the symbol itself. Returns (snapped_to_trained_version | None, modules_estimate | None).
    NOTE: n_modules = 17 + 4*version, so the module count (not the folder name) is the ground truth of a code's version."""
    try:
        pts = _detect_quad(img_gray)
        if pts is None: return None, None
        S = 840
        M = cv2.getPerspectiveTransform(pts, np.array([[0, 0], [S-1, 0], [S-1, S-1], [0, S-1]], np.float32))
        w = cv2.warpPerspective(img_gray, M, (S, S), flags=cv2.INTER_LINEAR)
        _, b = cv2.threshold(w, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        dark = b > 0
        runs, x0s = [], []
        for y in range(2, 8):
            row = dark[y, : S // 3]; idx = np.where(row)[0]
            if len(idx) == 0: continue
            x0 = idx[0]; L = 0
            while x0 + L < len(row) and row[x0 + L]: L += 1
            if L >= 14: runs.append(L); x0s.append(x0)
        if not runs: return None, None
        m0 = np.median(runs) / 7.0; x0 = int(np.median(x0s))
        yt = int(min(S - 1, x0 + 6.5 * m0))
        seg = dark[yt, int(x0 + 8 * m0): int(S - x0 - 8 * m0)].astype(np.int8)
        ch = np.flatnonzero(np.diff(seg) != 0)
        m1 = m0 if len(ch) < 4 else float(np.median(np.diff(ch)))
        n_mod = (S - 2 * x0) / max(m1, 1e-6)
        ver_raw = (n_mod - 17) / 4.0
        snapped = min(TRAINED_QR_VERSIONS, key=lambda v: abs(v - ver_raw))
        return int(snapped), float(n_mod)
    except Exception:
        return None, None

def normalize_qr_image(img_gray, n_mod=None):
    """Re-render ANY input (phone screenshot, large margins, rotated, inverted, other resolution) in the training
    dataset's convention: symbol only, 10 px/module, exactly 2 modules of white border, dark-on-light.
    The pixel features/CNN were trained on that convention, so without this step the pixel branch sees a different
    distribution for every real-world image. Returns the normalized grayscale image (or the input if no symbol found)."""
    img = img_gray
    if np.mean(img[:8, :8]) < 100 and np.mean(img[-8:, -8:]) < 100:     # inverted (light-on-dark) code
        img = 255 - img
    pts = _detect_quad(img)
    if pts is None:
        return img
    if n_mod is None:
        _, n_mod = estimate_qr_version(img)
    if n_mod is None:
        side = float(np.mean([np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(4)]))
        n_mod = side / 10.0
    n = int(round((n_mod - 17) / 4.0)) * 4 + 17                          # snap to a legal module count
    n = max(21, min(n, 177)); S = n * 10
    M = cv2.getPerspectiveTransform(pts, np.array([[0, 0], [S-1, 0], [S-1, S-1], [0, S-1]], np.float32))
    w = cv2.warpPerspective(img, M, (S, S), flags=cv2.INTER_AREA, borderValue=255)
    _, w = cv2.threshold(w, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)  # clean binary, like the dataset
    return cv2.copyMakeBorder(w, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)

# =============================================================================
# FEATURE EXTRACTION: 50 URL-lexical + 128 pixel-block statistics = 178-d, plus the raw 64x64 image and
# the decoded URL's character sequence. All features are per-sample functions (no dataset statistics,
# no labels, no filenames/IDs).
# =============================================================================
def url_feat(url_str, vnum):
    out = np.zeros(50, dtype=np.float32); i = [0]
    def put(v):
        if i[0] < 50: out[i[0]] = float(v); i[0] += 1
    put(float(vnum) / 40.0 if QR_VERSION_MODE == "keep_one" else 0.0)       # slot 0: QR version (single copy)
    if not url_str or len(url_str) < 3:        # undecodable QR: only slot 0 can be non-zero
        assert out.shape[0] == 50
        return out
    url = url_str.strip().lower()
    put(min(len(url), 400)); put(int(url.startswith("https"))); put(int(url.startswith("http")))
    try:
        p = urlparse(url if "://" in url else "http://" + url)
        dm = (p.netloc or "").split(":")[0]; pa = p.path or ""; qu = p.query or ""
    except Exception:
        dm = ""; pa = ""; qu = ""
    put(min(len(dm), 100)); put(min(len(pa), 200)); put(min(len(qu), 200))
    for ch in [".", "-", "_", "/", "?", "=", "&", "@", "%"]:
        put(min(url.count(ch), 30))
    put(int(url.count("//") > 1)); put(int("www" in dm))
    sd = dm.split(".") if dm else [""]
    put(min(len(sd), 10)); put(len(sd[-1]) if sd else 0); put(len(sd[0]) if sd else 0)
    put(int(bool(re.search(r'\d+\.\d+\.\d+\.\d+', dm))))
    pp = [x for x in pa.split("/") if x]
    put(min(len(pp), 10)); put(max((len(x) for x in pp), default=0))
    put(int(any(e in pa for e in [".php", ".asp", ".html"]))); put(int(any(c.isdigit() for c in pa)))
    kw = sum(1 for k in ["login", "secure", "account", "bank", "paypal",
                         "password", "verify", "update", "confirm"] if k in url)
    put(min(kw, 15)); put(int(kw > 0))
    tld = ("." + sd[-1]) if len(sd) > 1 else ""
    put(int(tld in {".xyz", ".tk", ".ml", ".ga", ".cf", ".gq", ".pw", ".cc",
                     ".ws", ".biz", ".click", ".link", ".download"}))
    if dm:
        cnt = Counter(dm); tot = len(dm)
        put(-sum(c / tot * np.log2(c / tot + 1e-10) for c in cnt.values()))
    else:
        put(0.0)
    put(sum(c.isdigit() for c in url) / max(len(url), 1))
    put(sum(1 for c in url if not c.isalnum() and c not in "://._-") / max(len(url), 1))
    put(sum(c.isdigit() for c in dm) / max(len(dm), 1)); put(int(any(c.isdigit() for c in dm)))
    for thr in [75, 100, 150, 200]: put(int(len(url) > thr))
    put(int(len(sd) > 3)); put(int(len(sd) > 5)); put(int("-" in dm))
    put(int(len(dm) > 20)); put(int(len(dm) > 40)); put(url.count(".") / max(len(url), 1))
    put(int("redirect" in url)); put(int("bit.ly" in url))
    put(int(len(pp) > 3)); put(int(len(qu) > 50)); put(int(url.count("http") > 1))
    put(0.0)    # slot 49 RESERVED (was a redundant raw copy of the QR version; constant so the layout is unchanged)
    assert i[0] == 50, f"url_feat produced {i[0]} features, expected 50"
    return out

URL_FEATURE_NAMES = (["qr_version_div40", "url_len", "starts_https", "starts_http", "len_domain", "len_path", "len_query"]
    + [f"count_{n}" for n in ["dot", "hyphen", "underscore", "slash", "qmark", "eq", "amp", "at", "percent"]]
    + ["double_slash", "www_in_domain", "n_domain_parts", "len_last_part", "len_first_part", "domain_is_ip",
       "n_path_parts", "max_path_part_len", "path_has_ext", "path_has_digit", "n_keywords", "has_keyword",
       "suspicious_tld", "domain_entropy", "digit_ratio_url", "special_ratio_url", "digit_ratio_domain",
       "domain_has_digit", "len_gt_75", "len_gt_100", "len_gt_150", "len_gt_200", "parts_gt_3", "parts_gt_5",
       "hyphen_in_domain", "domain_len_gt_20", "domain_len_gt_40", "dot_ratio", "has_redirect", "has_bitly",
       "path_parts_gt_3", "query_len_gt_50", "multiple_http", "reserved_const_0"])
assert len(URL_FEATURE_NAMES) == 50
FEATURE_NAMES = URL_FEATURE_NAMES + [f"pix_r{r}c{c}_{s}" for r in range(8) for c in range(8) for s in ("mean", "std")]
assert len(FEATURE_NAMES) == 178

def pix_feat_and_img(img_gray):
    # NOTE: default (bilinear) resize; deterministic and identical at inference. INTER_AREA would alias less
    # for version-40 codes but would change the engineered features, so it is left unchanged (documented).
    img64 = cv2.resize(img_gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    feats = []
    for r in range(8):
        for c in range(8):
            b = img64[r*8:(r+1)*8, c*8:(c+1)*8]
            feats.extend([b.mean(), b.std()])
    assert len(feats) == 128
    return np.array(feats, dtype=np.float32), img64

_dummy = url_feat("https://example.com/a?b=1", 10); assert _dummy.shape[0] == 50
_uf, _pf_img = pix_feat_and_img((np.random.rand(64, 64) * 255).astype(np.uint8)); assert _uf.shape[0] == 128
assert np.concatenate([_dummy, _uf]).shape[0] == 178
print("  Feature-length assertions passed: 50 (url) + 128 (pixel) = 178.")

print("\n  Collecting image paths + URL IDs (IDs are used ONLY for grouping, never as features)...")
all_paths, all_labels, all_vnums, all_urlids = [], [], [], []
for ver in VERSIONS:
    vd = os.path.join(dp, ver)
    if not os.path.isdir(vd): continue
    vnum = int(ver.split("_")[1])
    for cls_f in os.listdir(vd):
        lbl = CLASS_NAMES.get(cls_f.lower())
        if lbl is None: continue
        folder = os.path.join(vd, cls_f)
        for ext in ["*.png", "*.jpg", "*.jpeg", "*.bmp"]:
            for fp in sorted(glob.glob(os.path.join(folder, ext))):
                fname = os.path.basename(fp)
                m = FNAME_RE.match(fname)
                if not m:
                    raise ValueError(f"Filename '{fname}' doesn't match '<class>_version_<v>_<urlid>.<ext>' — "
                                     f"cannot extract a URL ID for grouped splitting.")
                all_paths.append(fp); all_labels.append(lbl); all_vnums.append(vnum); all_urlids.append(int(m.group(3)))
all_labels = np.array(all_labels); all_urlids = np.array(all_urlids)
N = len(all_labels)
assert set(np.unique(all_labels)) <= {0, 1}, "labels must be binary"
bad_ids = [uid for uid in np.unique(all_urlids) if len(np.unique(all_labels[all_urlids == uid])) != 1]
if bad_ids:
    raise ValueError(f"URL IDs with inconsistent labels across versions: {bad_ids}")
print(f"  {N} images | {len(np.unique(all_urlids))} unique URL IDs | class dist={dict(Counter(all_labels.tolist()))}")

print("  Extracting features...")
t0 = time.time()
feat_list, img_list, url_list, lbl_list, urlid_list, vnum_list, ok_cnt = [], [], [], [], [], [], 0
for path, lbl, vnum, uid in zip(all_paths, all_labels, all_vnums, all_urlids):
    img_g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img_g is None: continue
    decoded = None
    d = decode_qr(img_g)
    if d: decoded = d; ok_cnt += 1
    uf = url_feat(decoded or "", vnum)
    img_n = normalize_qr_image(img_g)                      # same geometry/contrast as app.py
    pf, img64 = pix_feat_and_img(img_n)
    full = np.concatenate([uf, pf])
    assert not np.any(np.isnan(full)) and not np.any(np.isinf(full)), "NaN/inf in features"
    feat_list.append(full); img_list.append(img64)
    url_list.append(decoded or ""); lbl_list.append(lbl); urlid_list.append(uid); vnum_list.append(vnum)

X_real  = np.array(feat_list, dtype=np.float64)                         # (N,178) RAW, unscaled
X_img   = np.array(img_list, dtype=np.float32).reshape(-1, 64, 64, 1)   # (N,64,64,1) in [0,1]
url_all = np.array(url_list, dtype=object)
y_all   = np.array(lbl_list)
groups_all = np.array(urlid_list)
vnum_all = np.array(vnum_list)
if len(lbl_list) != N:
    print(f"  WARNING: {N - len(lbl_list)} image(s) failed to load and were skipped.")
N = len(lbl_list)
assert X_real.shape == (N, 178) and X_img.shape == (N, 64, 64, 1)
print(f"  Done in {time.time()-t0:.1f}s. Decoded {ok_cnt}/{N} QR payloads.")

# ---- LEAK GUARD: payloads must be bare URLs. The original dataset QR codes carried a pandas row index
# ("100000    https://..."; benign=1000xx, malicious=4162xx) that alone gives 100% accuracy.
_leaky = [u for u in url_all if u and (re.match(r"^\s*\d+\s{2,}", str(u)) or "Name:" in str(u) or "dtype" in str(u))]
assert not _leaky, f"Payload still contains dataset artefacts (row index / pandas repr), e.g. {_leaky[0]!r}"
print(f"  Leak guard passed: all {len(url_all)} decoded payloads are bare URLs/text (no row-index prefix).")

URL_MAXLEN = 200
URL_CHARS  = " abcdefghijklmnopqrstuvwxyz0123456789-._~:/?#[]@!$&'()*+,;=%"
URL_CHAR2IDX = {c: i + 3 for i, c in enumerate(URL_CHARS)}   # 0=PAD, 1=OOV, 2=UNDECODED
URL_UNDECODED_TOKEN = 2
URL_VOCAB_SIZE = len(URL_CHAR2IDX) + 3

def encode_qr_url(s, maxlen=URL_MAXLEN):
    if not s:
        ids = [URL_UNDECODED_TOKEN]
    else:
        s = str(s).strip().lower()[:maxlen]
        ids = [URL_CHAR2IDX.get(ch, 1) for ch in s]
    ids += [0] * (maxlen - len(ids))
    return ids


# ---- hashed character-n-gram encoding for the FastText-style URL text model (identical in qr7.py and app.py) ----
import zlib
NGRAM_SIZES   = (2, 3, 4, 5)
NGRAM_BUCKETS = 2 ** 16            # hash buckets; token ids: 0 = PAD, 1 = UNDECODED, 2..B+1 = n-gram buckets
NGRAM_TOKENS  = 800                # fixed sequence length (>= 4 n-gram sizes x 200 chars)
NGRAM_TEXT_MAXLEN = 200

def encode_qr_url_ngrams(s, maxlen=NGRAM_TEXT_MAXLEN, buckets=NGRAM_BUCKETS, sizes=NGRAM_SIZES, tokens=NGRAM_TOKENS):
    """Bag of hashed character n-grams (zlib.crc32 is deterministic across runs/machines, unlike Python's hash())."""
    if not s:
        ids = [1]
    else:
        t = "^" + str(s).strip().lower()[:maxlen] + "$"
        ids = [zlib.crc32(t[i:i + n].encode("utf-8")) % buckets + 2 for n in sizes for i in range(len(t) - n + 1)]
    ids = ids[:tokens]
    return ids + [0] * (tokens - len(ids))

X_urlchar_all = np.array([encode_qr_url_ngrams(u) for u in url_all], dtype=np.int32)   # (N, NGRAM_TOKENS)
X_urlseq_all  = np.array([encode_qr_url(u) for u in url_all], dtype=np.int32)          # (N, URL_MAXLEN) character ids

# =============================================================================
# GROUPS: URL ID, merged across IDs whose decoded URL text is identical after normalisation
# =============================================================================
def norm_url(u):
    u = (u or "").strip().lower()
    u = re.sub(r"^https?://", "", u); u = re.sub(r"^www\.", "", u)
    return u.rstrip("/")

_parent = {int(g): int(g) for g in np.unique(groups_all)}
def _find(a):
    while _parent[a] != a:
        _parent[a] = _parent[_parent[a]]; a = _parent[a]
    return a
_first = {}
for g, u in zip(groups_all.tolist(), url_all.tolist()):
    nu = norm_url(u)
    if not nu: continue
    if nu in _first:
        ra, rb = _find(int(g)), _find(_first[nu])
        if ra != rb: _parent[ra] = rb
    else:
        _first[nu] = int(g)
n_ids_before = len(np.unique(groups_all))
groups_all = np.array([_find(int(g)) for g in groups_all])
print(f"  Groups: {n_ids_before} URL IDs -> {len(np.unique(groups_all))} groups after merging IDs with identical decoded URL text")
for g in np.unique(groups_all):
    if len(np.unique(y_all[groups_all == g])) != 1:
        raise ValueError(f"group {g} mixes labels after merging identical decoded URLs")
url_norm_all = np.array([norm_url(u) for u in url_all], dtype=object)

# =============================================================================
# OUTER GROUPED SPLIT + CV FOLDS (all checks are row-, group- and decoded-URL-disjointness)
# =============================================================================
print("\n" + "="*78); print("  DATASET / SPLIT SUMMARY"); print("="*78)
outer_sgkf = StratifiedGroupKFold(n_splits=N_OUTER_SPLITS, shuffle=True, random_state=SEED)
tr_idx, te_idx = list(outer_sgkf.split(np.zeros(N), y_all, groups=groups_all))[0]
assert set(tr_idx).isdisjoint(set(te_idx))
tr_groups, te_groups = set(groups_all[tr_idx].tolist()), set(groups_all[te_idx].tolist())
assert tr_groups.isdisjoint(te_groups), "GROUP LEAKAGE in outer split"
assert set(u for u in url_norm_all[tr_idx] if u).isdisjoint(set(u for u in url_norm_all[te_idx] if u)), \
    "decoded URL text overlaps between train/test"

y_tr, y_te = y_all[tr_idx], y_all[te_idx]
groups_tr, groups_te = groups_all[tr_idx], groups_all[te_idx]
X_real_tr, X_real_te = X_real[tr_idx], X_real[te_idx]
X_img_tr,  X_img_te  = X_img[tr_idx],  X_img[te_idx]
X_url_tr,  X_url_te  = X_urlchar_all[tr_idx], X_urlchar_all[te_idx]
X_useq_tr, X_useq_te = X_urlseq_all[tr_idx], X_urlseq_all[te_idx]
url_norm_tr = url_norm_all[tr_idx]
vnum_tr = vnum_all[tr_idx]

print(tabulate([["Total images", N], ["Groups", len(np.unique(groups_all))],
                ["Train images / groups", f"{len(tr_idx)} / {len(tr_groups)}"],
                ["Test images / groups", f"{len(te_idx)} / {len(te_groups)}"],
                ["Train class dist", dict(Counter(y_tr.tolist()))], ["Test class dist", dict(Counter(y_te.tolist()))],
                ["Versions", VERSIONS], ["Engineered dims", X_real.shape[1]], ["Image tensor", X_img.shape[1:]],
                ["URL char-seq maxlen / vocab", f"{URL_MAXLEN} / {URL_VOCAB_SIZE}"]], tablefmt="fancy_grid"))
if len(te_groups) < 40:
    print(f"  !! WARNING: the held-out test set has only {len(te_groups)} URL groups; one group moves Balanced "
          f"Accuracy by several points. Test-set differences between tiers will rarely be statistically resolvable.")

def assert_disjoint(idx_a, idx_b, what):
    """Row, group AND decoded-URL disjointness among TRAIN-array indices."""
    idx_a, idx_b = np.asarray(idx_a), np.asarray(idx_b)
    assert set(idx_a.tolist()).isdisjoint(set(idx_b.tolist())), f"{what}: row overlap"
    assert set(groups_tr[idx_a].tolist()).isdisjoint(set(groups_tr[idx_b].tolist())), f"{what}: group leakage"
    ua = set(u for u in url_norm_tr[idx_a] if u); ub = set(u for u in url_norm_tr[idx_b] if u)
    assert ua.isdisjoint(ub), f"{what}: decoded URL text shared"

CV_FOLDS = list(StratifiedGroupKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
                .split(X_real_tr, y_tr, groups=groups_tr))
for fi, (a, b) in enumerate(CV_FOLDS):
    assert_disjoint(a, b, f"CV fold {fi}")
_allv = np.concatenate([b for _, b in CV_FOLDS]); assert len(set(_allv.tolist())) == len(y_tr) == len(_allv)
print(f"  {N_CV_FOLDS}-fold URL-grouped CV — all folds verified row/group/decoded-URL disjoint.")
all_train_idx = np.arange(len(y_tr))
# unified names used by the shared hybrid framework (no synthetic rows in the QR experiment)
USE_GROUPS = True
synth_mask_tr = np.zeros(len(y_tr), dtype=bool)
real_tr_idx = all_train_idx
synth_tr_idx = np.array([], dtype=int)

# =============================================================================
# QR-VERSION DIAGNOSTICS (TRAIN rows only; descriptive, no decision uses test labels)
# =============================================================================
print("\n  QR-version feature diagnostics (training rows):")
_vers = sorted(set(vnum_tr.tolist()))
_tab = np.array([[int(np.sum((vnum_tr == v) & (y_tr == c))) for c in (0, 1)] for v in _vers])
print(tabulate([[v, a, b, f"{(url_norm_tr[vnum_tr == v] != '').mean()*100:.0f}%"] for v, (a, b) in zip(_vers, _tab)],
               headers=["QR version", "benign", "malicious", "decoded"], tablefmt="simple"))
if _tab.shape[0] > 1 and (_tab.sum(0) > 0).all():
    _chi = chi2_contingency(_tab)
    print(f"  version x label chi-square p={_chi[1]:.4f} (large p => version is balanced across classes by construction)")
_probe = []
for a, b in CV_FOLDS:
    lr = LogisticRegression().fit((vnum_tr[a] / 40.0).reshape(-1, 1), y_tr[a])
    _probe.append(balanced_accuracy_score(y_tr[b], lr.predict((vnum_tr[b] / 40.0).reshape(-1, 1))))
print(f"  version-ONLY probe, grouped-CV BalAcc = {np.mean(_probe)*100:.1f}% (≈50% => no label shortcut via version)")
if np.mean(_probe) > 0.60:
    print("  NOTE: version alone predicts the label. In a QR dataset built from real URLs this is expected: the QR version "
          "follows URL LENGTH, and phishing URLs are longer. Keep QR_VERSION_MODE='none'; the pixel branch may still "
          "exploit symbol density (= URL length), which the lexical features already capture.")
print(f"  Decode rate by class: benign={np.mean(url_norm_tr[y_tr==0] != '')*100:.0f}% "
      f"malicious={np.mean(url_norm_tr[y_tr==1] != '')*100:.0f}% (a class gap would be a rendering/decoding artefact)")
# =============================================================================
# HELPERS: metrics (positive class = phishing = 1) + URL-GROUPED statistics
# =============================================================================
def pred_from_prob(p, thr=THRESHOLD):
    """Single decision rule used by EVERY tier: label = 1 iff P(phishing) >= THRESHOLD."""
    return (np.asarray(p) >= thr).astype(int)

def full_metrics(y_true, y_pred, y_prob=None):
    m = dict(Accuracy=accuracy_score(y_true, y_pred),
              BalancedAccuracy=balanced_accuracy_score(y_true, y_pred),
              Precision=precision_score(y_true, y_pred, zero_division=0),
              Recall=recall_score(y_true, y_pred, zero_division=0),
              F1=f1_score(y_true, y_pred, zero_division=0),
              MCC=matthews_corrcoef(y_true, y_pred))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    m["Sensitivity_TPR"] = tp / (tp + fn) if (tp + fn) else 0.0
    m["Specificity_TNR"] = tn / (tn + fp) if (tn + fp) else 0.0
    m["FPR"] = fp / (fp + tn) if (fp + tn) else 0.0
    m["FNR"] = fn / (fn + tp) if (fn + tp) else 0.0
    m["ConfusionMatrix"] = (tn, fp, fn, tp)          # order: tn, fp, fn, tp  (labels=[0,1])
    if y_prob is not None:
        try:
            m["ROC_AUC"] = roc_auc_score(y_true, y_prob)       # y_prob = P(phishing)
            m["PR_AUC"] = average_precision_score(y_true, y_prob)
        except Exception:
            m["ROC_AUC"] = m["PR_AUC"] = float("nan")
    return m

def fold_mean_std(fold_rows, key="BalancedAccuracy"):
    """MODEL-SELECTION METRIC: mean and sample-std (ddof=1) over the K validation folds."""
    v = np.array([f[key] for f in fold_rows], dtype=float)
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else 0.0)

class GroupStats:
    """Per-group confusion counts so bootstrap/permutation can resample WHOLE groups (URLs) fast."""
    def __init__(self, y, groups):
        self.y = np.asarray(y).astype(int)
        self.ug, self.inv = np.unique(groups, return_inverse=True)
        self.G = len(self.ug)
        self.pos = np.bincount(self.inv, weights=(self.y == 1).astype(float), minlength=self.G)
        self.neg = np.bincount(self.inv, weights=(self.y == 0).astype(float), minlength=self.G)
        self.size = np.bincount(self.inv, minlength=self.G).astype(float)
    def counts(self, pred):
        pred = np.asarray(pred).astype(int); y = self.y
        f = lambda m: np.bincount(self.inv, weights=m.astype(float), minlength=self.G)
        return np.stack([f((y == 1) & (pred == 1)), f((y == 1) & (pred == 0)),
                         f((y == 0) & (pred == 0)), f((y == 0) & (pred == 1))])   # tp, fn, tn, fp

def _balacc(c):
    tp, fn, tn, fp = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        return 0.5 * (tp / (tp + fn) + tn / (tn + fp))

def _f1c(c):
    tp, fn, tn, fp = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        return 2 * tp / (2 * tp + fp + fn)

def _pct_ci(x, alpha=0.05):
    lo, hi = np.percentile(x, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)

def grouped_bootstrap(gs, preds, n_boot=N_BOOT, seed=SEED):
    """Cluster bootstrap: the RESAMPLING UNIT is the group (URL), not the image/row. The SAME resampled
    groups are applied to every model, so differences between models are properly PAIRED.
    Resamples missing a class are discarded (BalAcc undefined)."""
    rng = np.random.RandomState(seed)
    C = {n: gs.counts(p) for n, p in preds.items()}
    ba = {n: [] for n in preds}; f1 = {n: [] for n in preds}; skipped = 0
    for _ in range(n_boot):
        w = rng.multinomial(gs.G, np.full(gs.G, 1.0 / gs.G)).astype(float)
        if (w @ gs.pos) == 0 or (w @ gs.neg) == 0:
            skipped += 1; continue
        for n in preds:
            tot = C[n] @ w
            ba[n].append(_balacc(tot)); f1[n].append(_f1c(tot))
    return dict(ba={n: np.array(v) for n, v in ba.items()}, f1={n: np.array(v) for n, v in f1.items()},
                n_used=n_boot - skipped, n_skipped=skipped)

def paired_group_permutation(gs, pred_a, pred_b, n_perm=N_PERM, seed=SEED, chunk=1000):
    """Paired sign-flip test of H0 'models A and B are exchangeable per group' on the statistic
    BalAcc(A) - BalAcc(B). Whole groups swap predictions together (accounts for within-URL dependence)."""
    Ca, Cb = gs.counts(pred_a), gs.counts(pred_b)
    ta, tb = Ca.sum(1), Cb.sum(1)
    obs = float(_balacc(ta) - _balacc(tb))
    D = (Cb - Ca).T; tot = ta + tb
    rng = np.random.RandomState(seed); ge = 0; done = 0
    while done < n_perm:
        m = min(chunk, n_perm - done)
        flips = rng.randint(0, 2, size=(m, gs.G)).astype(np.float64)
        A = ta + flips @ D; B = tot - A
        d = _balacc(A) - _balacc(B)
        ge += int(np.sum(np.abs(d) >= abs(obs) - 1e-12)); done += m
    return obs, (ge + 1) / (n_perm + 1)

def mcnemar_group(y, pred_a, pred_b, gs):
    """Exact McNemar on GROUP-level correctness (a group counts as 'correct' only if > 50% of its rows are
    correct; exact ties are excluded and reported) so duplicate URLs do not inflate n."""
    y = np.asarray(y)
    ca = np.bincount(gs.inv, weights=(np.asarray(pred_a) == y).astype(float), minlength=gs.G) / gs.size
    cb = np.bincount(gs.inv, weights=(np.asarray(pred_b) == y).astype(float), minlength=gs.G) / gs.size
    tie = (ca == 0.5) | (cb == 0.5); use = ~tie
    a_ok, b_ok = ca > 0.5, cb > 0.5
    b = int(np.sum(a_ok & ~b_ok & use)); c = int(np.sum(~a_ok & b_ok & use)); n = b + c
    p = 1.0 if n == 0 else binomtest(min(b, c), n, 0.5).pvalue
    return dict(A_right_B_wrong=b, A_wrong_B_right=c, n_discordant=n, n_tied_groups=int(tie.sum()), p_value=float(p))

def holm_adjust(pvals):
    items = sorted(pvals.items(), key=lambda kv: kv[1]); m = len(items); out = {}; run = 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p)); out[k] = run
    return out

# =============================================================================
# ARTIFACT SAVING (unchanged contract: .pkl primary, native fallbacks, round-trip verified)
# =============================================================================
def save_classifier_artifact(obj, base_path):
    """Saves ANY deployable classifier (a Pipeline whose last step is named 'clf', or a bare classifier).
      PRIMARY   <base>.pkl            the COMPLETE object (Pipeline incl. scaler+PCA, or the bare head)
      FALLBACK  <base>_prep.pkl       scaler/PCA steps as a dict in order
                <base>_clf.<native>   XGBoost/LightGBM/CatBoost native model file
    Returns a dict describing exactly what was written."""
    info = {"primary": "pipeline_path"}
    pkl_path = base_path + ".pkl"
    with open(pkl_path, "wb") as f:
        pickle.dump(obj, f)
    info["pipeline_path"] = os.path.basename(pkl_path)

    if isinstance(obj, Pipeline):
        info["kind"] = "pipeline"
        pre_steps = {k: v for k, v in obj.named_steps.items() if k != "clf"}
        clf = obj.named_steps["clf"]
        if pre_steps:
            pre_path = base_path + "_prep.pkl"
            with open(pre_path, "wb") as f:
                pickle.dump(pre_steps, f)
            info["prep_path"] = os.path.basename(pre_path)
        else:
            info["prep_path"] = None
    else:
        info["kind"] = "bare"; clf = obj; info["prep_path"] = None

    clf_path, fmt = None, "pickle"
    try:
        if isinstance(clf, xgb.XGBClassifier):
            clf_path = base_path + "_clf.xgb.json"; clf.save_model(clf_path); fmt = "xgboost_native"
        elif isinstance(clf, lgb.LGBMClassifier):
            clf_path = base_path + "_clf.lgb.txt"; clf.booster_.save_model(clf_path); fmt = "lightgbm_native"
        elif isinstance(clf, CatBoostClassifier):
            clf_path = base_path + "_clf.cat.cbm"; clf.save_model(clf_path); fmt = "catboost_native"
    except Exception as e:
        print(f"    (native fallback save skipped for {type(clf).__name__}: {e})")
        clf_path, fmt = None, "pickle"
    info["clf_path"] = os.path.basename(clf_path) if clf_path else None
    info["clf_format"] = fmt
    return info

def _native_fallback_proba(info, X, directory):
    prep = {}
    if info.get("prep_path"):
        with open(os.path.join(directory, info["prep_path"]), "rb") as f: prep = pickle.load(f)
    Z = np.asarray(X, dtype=np.float64)
    for step in prep.values(): Z = step.transform(Z)
    path = os.path.join(directory, info["clf_path"]); fmt = info["clf_format"]
    if fmt == "xgboost_native":
        c = xgb.XGBClassifier(); c.load_model(path); return c.predict_proba(Z)[:, 1]
    if fmt == "lightgbm_native":
        return np.asarray(lgb.Booster(model_file=path).predict(Z)).reshape(-1)
    c = CatBoostClassifier(); c.load_model(path); return c.predict_proba(Z)[:, 1]

def save_and_verify_artifact(obj, base_path, X_check, tol=1e-4):
    """Save, then RELOAD FROM DISK and require the primary .pkl to reproduce the in-memory
    probabilities (raises otherwise). The native fallback is checked too and reported."""
    info = save_classifier_artifact(obj, base_path)
    directory = os.path.dirname(base_path) or "."
    ref = obj.predict_proba(X_check)[:, 1]
    with open(os.path.join(directory, info["pipeline_path"]), "rb") as f:
        got = pickle.load(f).predict_proba(X_check)[:, 1]
    d_pkl = float(np.max(np.abs(ref - got)))
    if d_pkl > tol:
        raise RuntimeError(f"{info['pipeline_path']} does not reproduce in-memory predictions (max|diff|={d_pkl:.2e})")
    info["verified_pkl_max_abs_diff"] = d_pkl
    if info["clf_path"]:
        d_nat = float(np.max(np.abs(ref - _native_fallback_proba(info, X_check, directory))))
        info["verified_native_max_abs_diff"] = d_nat
        if d_nat > tol:
            print(f"    !! native fallback for {info['pipeline_path']} differs by {d_nat:.2e} (primary .pkl is exact)")
    return info


def group_label_map(groups, y):
    d = {}
    for g, yi in zip(groups, y):
        d.setdefault(g, []).append(yi)
    return {g: int(np.mean(v) >= 0.5) for g, v in d.items()}


# =============================================================================
# SHARED DEEP-LEARNING BUILDING BLOCKS
# Only BUILT-IN Keras layers are used (no Lambda / custom layers) so every saved .keras file reloads in app.py
# without unsafe deserialisation or custom_objects.  Every classifier exposes a Dense layer named "pen"
# (penultimate embedding, used by the Hybrid-Holdout ablation) and ends in a 2-way softmax (column 1 = P(positive)).
# =============================================================================
def _compile(m, lr):
    m.compile(optimizer=make_opt(lr), loss=LOSS, metrics=["accuracy"])
    return m

def _head(x, pen_units=32, drop=0.3, act="relu"):
    x = layers.Dense(pen_units, activation=act, name="pen")(x)
    x = layers.Dropout(drop)(x)
    return layers.Dense(N_CLS, activation="softmax")(x)

# ---- tabular: residual MLP (pre-LayerNorm residual blocks, as in "Revisiting Deep Learning Models for Tabular Data") ----
def _res_dense_block(x, units, drop):
    h = layers.LayerNormalization()(x)
    h = layers.Dense(units, activation="swish")(h)
    h = layers.Dropout(drop)(h)
    h = layers.Dense(int(x.shape[-1]))(h)
    return layers.Add()([x, h])

def bld_tabular_resnet(dim):
    inp = keras.Input(shape=(dim,), name="input")
    x = layers.Dense(64, activation="swish")(inp)
    for _ in range(3):
        x = _res_dense_block(x, 128, 0.15)
    x = layers.LayerNormalization()(x)
    out = _head(x, 32, 0.2, "swish")
    return _compile(keras.Model(inp, out, name="tabular_resnet"), 1e-3)

# ---- tabular: autoencoder-pretrained classifier. Stage 1 = UNSUPERVISED reconstruction on the training portion
#      (labels are never used; the early-stopping slice only monitors reconstruction loss); stage 2 = supervised fine-tune. ----
def bld_tabular_ae(dim, Xfit, Xes):
    a_in = keras.Input(shape=(dim,))
    h = layers.Dense(64, activation="swish", name="enc1")(a_in)
    h = layers.Dense(24, activation="swish", name="bottleneck")(h)
    d = layers.Dense(64, activation="swish")(h)
    ae = keras.Model(a_in, layers.Dense(dim)(d), name="tabular_ae_pretrain")
    ae.compile(optimizer=make_opt(1e-3), loss="mse")
    ae.fit(Xfit, Xfit, validation_data=(Xes, Xes), epochs=AE_EPOCHS, batch_size=BATCH, verbose=0,
           callbacks=[EarlyStopping(monitor="val_loss", mode="min", patience=5, restore_best_weights=True, verbose=0)])
    inp = keras.Input(shape=(dim,), name="input")
    x = ae.get_layer("enc1")(inp)
    x = ae.get_layer("bottleneck")(x)
    out = _head(x, 32, 0.2, "swish")
    return _compile(keras.Model(inp, out, name="tabular_ae_classifier"), 5e-4)

# ---- sequence models over integer tokens (characters of the URL) ----
def _conv_pos(x, d):
    """Convolutional (conditional) positional encoding: a residual 3-wide Conv1D injects order information using only
    built-in layers (a learned position table would need an extra index input or a custom layer)."""
    return layers.Add()([x, layers.Conv1D(d, 3, padding="same")(x)])

def _transformer_block(x, d, heads, ff, drop):
    a = layers.LayerNormalization(epsilon=1e-6)(x)
    a = layers.MultiHeadAttention(num_heads=heads, key_dim=d // heads, dropout=drop)(a, a)
    x = layers.Add()([x, a])
    f = layers.LayerNormalization(epsilon=1e-6)(x)
    f = layers.Dense(ff, activation="gelu")(f)
    f = layers.Dropout(drop)(f)
    f = layers.Dense(d)(f)
    return layers.Add()([x, f])

def _pool_both(x):
    return layers.Concatenate()([layers.GlobalAveragePooling1D()(x), layers.GlobalMaxPooling1D()(x)])

def bld_seq_cnn(vocab, L):
    """Char-CNN: Embedding -> Conv1D x2 -> GlobalMax -> Dense('pen') -> Dropout -> Softmax."""
    inp = keras.Input(shape=(L,), name="input")
    x = layers.Embedding(vocab, 16)(inp)
    x = layers.Conv1D(64, 5, activation="relu", padding="same")(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(64, 5, activation="relu", padding="same")(x)
    x = layers.GlobalMaxPooling1D()(x)
    return _compile(keras.Model(inp, _head(x), name="seq_cnn"), 1e-3)

def bld_seq_textcnn(vocab, L):
    """Kim-style TextCNN: parallel Conv1D branches with kernel sizes 3/5/7 (character 3-,5-,7-gram detectors)."""
    inp = keras.Input(shape=(L,), name="input")
    e = layers.Embedding(vocab, 24)(inp)
    br = [layers.GlobalMaxPooling1D()(layers.Conv1D(48, k, activation="relu", padding="same")(e)) for k in (3, 5, 7)]
    x = layers.Dropout(0.3)(layers.Concatenate()(br))
    return _compile(keras.Model(inp, _head(x), name="seq_textcnn"), 1e-3)

def bld_seq_cnn_rnn(vocab, L, cell="gru"):
    """CNN front-end (local n-gram features, sequence length /4) -> Bidirectional GRU/LSTM (long-range order)."""
    inp = keras.Input(shape=(L,), name="input")
    x = layers.Embedding(vocab, 24)(inp)
    x = layers.Conv1D(64, 5, padding="same", activation="relu")(x)
    x = layers.MaxPooling1D(4)(x)
    rnn = layers.GRU(32, return_sequences=True) if cell == "gru" else layers.LSTM(32, return_sequences=True)
    x = layers.Bidirectional(rnn)(x)
    x = layers.Dropout(0.2)(_pool_both(x))
    return _compile(keras.Model(inp, _head(x), name=f"seq_cnn_bi{cell}"), 1e-3)

def bld_seq_transformer(vocab, L):
    """Small Transformer encoder (self-attention) over character embeddings: d=48, 4 heads, 2 blocks."""
    d = 48
    inp = keras.Input(shape=(L,), name="input")
    x = layers.Embedding(vocab, d)(inp)
    x = _conv_pos(x, d)
    for _ in range(2):
        x = _transformer_block(x, d, 4, 96, 0.1)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.Dropout(0.2)(_pool_both(x))
    return _compile(keras.Model(inp, _head(x), name="seq_transformer"), 1e-3)

def pick_by_family(scores, family, k):
    """Greedy: best-scoring model of each distinct FAMILY (diversity for the hybrid), up to k, by CV score only."""
    chosen, used = [], set()
    for n in sorted(scores, key=lambda n: -scores[n]):
        f = family.get(n, n)
        if f in used:
            continue
        chosen.append(n); used.add(f)
        if len(chosen) == k:
            break
    return chosen

# =============================================================================
# TIER A — SINGLE ML  (StandardScaler inside the Pipeline -> fitted per training portion)
#   22 candidate algorithms from 11 families; best one by grouped CV = ML tier,
#   best of each family = ML members of the hybrid.
# =============================================================================
print("\n" + "=" * 78); print("  TIER A — SINGLE ML"); print("=" * 78)
seed_everything(SEED)
ML_CANDIDATES = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=1000, random_state=SEED),
    "SGD (log-loss)":      lambda: SGDClassifier(loss="log_loss", alpha=1e-3, max_iter=2000, tol=1e-4, random_state=SEED),
    "LDA":                 lambda: LinearDiscriminantAnalysis(),
    "QDA":                 lambda: QuadraticDiscriminantAnalysis(reg_param=0.5),
    "Gaussian NB":         lambda: GaussianNB(),
    "SVM (RBF)":           lambda: SVC(kernel="rbf", C=1.0, probability=True, random_state=SEED),
    "KNN (k=9)":           lambda: KNeighborsClassifier(n_neighbors=9, n_jobs=-1),
    "Shallow MLP":         lambda: MLPClassifier(hidden_layer_sizes=(64,), max_iter=500, random_state=SEED),
    "MLP (128-64)":        lambda: MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-2, max_iter=400, random_state=SEED),
    "Decision Tree":       lambda: DecisionTreeClassifier(max_depth=10, min_samples_leaf=3, random_state=SEED),
    "Random Forest":       lambda: RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
    "Extra Trees":         lambda: ExtraTreesClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
    "Bagging (trees)":     lambda: BaggingClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
    "Gradient Boosting":   lambda: GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.08, random_state=SEED),
    "HistGradientBoosting": lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, early_stopping=False, random_state=SEED),
    "AdaBoost":            lambda: AdaBoostClassifier(n_estimators=200, learning_rate=0.5, random_state=SEED),
    "XGBoost":             lambda: xgb.XGBClassifier(n_estimators=300, learning_rate=0.08, max_depth=6, eval_metric="logloss",
                                                      random_state=SEED, n_jobs=-1, verbosity=0),
    "XGBoost (regularized)": lambda: xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
                                                      colsample_bytree=0.6, min_child_weight=3, reg_lambda=5.0,
                                                      eval_metric="logloss", random_state=SEED, n_jobs=-1, verbosity=0),
    "LightGBM":            lambda: lgb.LGBMClassifier(n_estimators=300, learning_rate=0.08, num_leaves=31, random_state=SEED,
                                                       n_jobs=-1, verbose=-1),
    "LightGBM (regularized)": lambda: lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                                                        subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=5.0,
                                                        random_state=SEED, n_jobs=-1, verbose=-1),
    "CatBoost":            lambda: CatBoostClassifier(iterations=300, learning_rate=0.08, depth=6, random_seed=SEED, verbose=0),
    "Soft Voting (RF+ET+LGBM)": lambda: VotingClassifier(
        [("rf", RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)),
         ("et", ExtraTreesClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)),
         ("lgb", lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1,
                                    colsample_bytree=0.6, random_state=SEED, n_jobs=-1, verbose=-1))], voting="soft"),
}
ML_FAMILY = {"Logistic Regression": "linear", "SGD (log-loss)": "linear", "LDA": "linear", "QDA": "bayes", "Gaussian NB": "bayes",
             "SVM (RBF)": "kernel", "KNN (k=9)": "instance", "Shallow MLP": "mlp", "MLP (128-64)": "mlp",
             "Decision Tree": "single_tree", "Random Forest": "bagged_trees", "Extra Trees": "bagged_trees",
             "Bagging (trees)": "bagged_trees", "Gradient Boosting": "boosting", "HistGradientBoosting": "boosting",
             "AdaBoost": "boosting", "XGBoost": "xgboost", "XGBoost (regularized)": "xgboost", "LightGBM": "lightgbm",
             "LightGBM (regularized)": "lightgbm", "CatBoost": "catboost", "Soft Voting (RF+ET+LGBM)": "voting"}

def make_ml_pipeline(build_fn):
    return Pipeline([("scaler", StandardScaler()), ("clf", build_fn())])

def ml_fit_predict(name, fit_idx, X_pred):
    fit_idx = np.asarray(fit_idx)
    pipe = make_ml_pipeline(ML_CANDIDATES[name]).fit(X_real_tr[fit_idx], y_tr[fit_idx])
    return pipe.predict_proba(X_pred)[:, 1]

def ml_full_fit(name):
    return make_ml_pipeline(ML_CANDIDATES[name]).fit(X_real_tr, y_tr)

def cv_ml(name, X, y, folds):
    rows, oof = [], np.full(len(y), np.nan, dtype=np.float64)
    for tr_i, va_i in folds:
        pipe = make_ml_pipeline(ML_CANDIDATES[name]); pipe.fit(X[tr_i], y[tr_i])
        p = pipe.predict_proba(X[va_i])[:, 1]
        oof[va_i] = p
        rows.append(full_metrics(y[va_i], pred_from_prob(p), p))
    return rows, oof

ml_cv = {}
for name in list(ML_CANDIDATES):
    t0 = time.time()
    try:
        rows, oof = cv_ml(name, X_real_tr, y_tr, CV_FOLDS)
    except Exception as e:                       # one failing estimator must not kill a multi-hour run
        print(f"  [ML] {name:<26} SKIPPED -> {type(e).__name__}: {e}")
        ML_CANDIDATES.pop(name); continue
    mu, sd = fold_mean_std(rows)
    pooled = balanced_accuracy_score(y_tr, pred_from_prob(oof))
    ml_cv[name] = dict(rows=rows, oof=oof, mean=mu, std=sd, pooled=pooled)
    print(f"  [ML] {name:<26} CV BalAcc(mean±std over folds)={mu*100:5.2f}±{sd*100:4.2f}%  "
          f"[pooled-OOF diag {pooled*100:5.2f}%]  ({time.time()-t0:.1f}s)")

best_ml_name = max(ml_cv, key=lambda n: ml_cv[n]["mean"])
print(f"\n  Best ML by mean grouped-CV BalAcc: {best_ml_name} (selected before any test evaluation)")
best_ml_pipeline = ml_full_fit(best_ml_name)
ml_oof_prob = ml_cv[best_ml_name]["oof"]
assert not np.isnan(ml_oof_prob).any(), "a training row never received an OOF ML prediction"

# =============================================================================
# TIER B — SINGLE DL
#   Tabular (178-d) : DNN | residual-MLP | autoencoder-pretrained MLP
#   Image  (64x64)  : MobileNetV2-frozen (optional) | mini-ResNet | mini-VGG | mini-DenseNet | tiny ViT | conv-autoencoder
#   URL text        : FastText-style hashed n-grams | char-CNN | TextCNN | CNN-BiGRU | CNN-BiLSTM | Transformer encoder
# =============================================================================
print("\n" + "=" * 78); print("  TIER B — SINGLE DL"); print("=" * 78)
print("  tabular_dnn | tabular_resnet | tabular_ae   (178-d engineered)")
print("  image_resnet | image_vgg | image_densenet | image_vit | image_convae | image_cnn(MobileNetV2, optional)   (64x64 QR bitmap)")
print("  url_text_model (FastText) | url_char_cnn | url_textcnn | url_cnn_bigru | url_cnn_bilstm | url_transformer   (decoded payload)")
print("  Not applied (no labels / no such task here): YOLO/SSD/Faster R-CNN (need bounding boxes), U-Net/Mask R-CNN/FCN (need masks),")
print("  ConvLSTM/PredNet (need video), GAN/Diffusion (generative; synthetic rows would risk leaking into validation/test).")

def bld_tabular_dnn(dim):
    inp = keras.Input(shape=(dim,), name="input")
    x = layers.Dense(128, activation="swish")(inp); x = layers.BatchNormalization()(x)
    x = layers.Dense(64, activation="swish")(x);    x = layers.BatchNormalization()(x)
    x = layers.Dense(32, activation="swish", name="pen")(x)
    out = layers.Dense(N_CLS, activation="softmax")(x)
    m = keras.Model(inp, out, name="tabular_dnn")
    m.compile(optimizer=make_opt(2e-3), loss=LOSS, metrics=["accuracy"])
    return m

_MOBILENET_PRETRAINED_OK = None

def bld_image_cnn():
    """Input is already scaled to [0,1]. For the pretrained branch, Rescaling(2,-1) maps [0,1]->[-1,1], which is
    exactly keras.applications.mobilenet_v2.preprocess_input. (A serialisable Rescaling layer replaces the previous
    Lambda so the saved .keras models reload without unsafe deserialisation.) ImageNet weights are used with a
    64x64 input (not a native ImageNet size; Keras loads the 224 weights and warns). The backbone is FROZEN."""
    global _MOBILENET_PRETRAINED_OK
    inp = keras.Input(shape=(64, 64, 1), name="input")
    if _MOBILENET_PRETRAINED_OK is not False:
        try:
            x3 = layers.Concatenate()([inp, inp, inp])
            x3 = layers.Rescaling(scale=2.0, offset=-1.0)(x3)
            base = keras.applications.MobileNetV2(weights="imagenet", include_top=False, input_shape=(64, 64, 3))
            base.trainable = False
            x = base(x3, training=False)
            x = layers.GlobalAveragePooling2D()(x)
            x = layers.Dense(32, activation="relu", name="pen")(x)
            out = layers.Dense(N_CLS, activation="softmax")(x)
            m = keras.Model(inp, out, name="image_cnn_mobilenetv2_frozen_imagenet")
            m.compile(optimizer=make_opt(1e-3), loss=LOSS, metrics=["accuracy"])
            _MOBILENET_PRETRAINED_OK = True
            return m
        except Exception as e:
            print(f"    [image_cnn] MobileNetV2 ImageNet weights unavailable ({e}); "
                  f"falling back to a scratch depthwise-separable CNN (reported as such).")
            _MOBILENET_PRETRAINED_OK = False
    def ds_block(x, filters, stride=1):
        x = layers.DepthwiseConv2D(3, strides=stride, padding="same")(x)
        x = layers.BatchNormalization()(x); x = layers.Activation("relu")(x)
        x = layers.Conv2D(filters, 1, padding="same")(x)
        x = layers.BatchNormalization()(x); return layers.Activation("relu")(x)
    x = layers.Conv2D(16, 3, strides=2, padding="same")(inp)
    x = layers.BatchNormalization()(x); x = layers.Activation("relu")(x)
    x = ds_block(x, 32); x = ds_block(x, 64, 2); x = ds_block(x, 64); x = ds_block(x, 128, 2)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(32, activation="relu", name="pen")(x)
    out = layers.Dense(N_CLS, activation="softmax")(x)
    m = keras.Model(inp, out, name="image_cnn_scratch_dwsep")
    m.compile(optimizer=make_opt(1.5e-3), loss=LOSS, metrics=["accuracy"])
    return m

def bld_url_text_fasttext():
    """Real FastText-style classifier: bag of hashed character 2-5-grams -> Embedding(mask_zero) -> GlobalAveragePooling1D
    -> Dense16('pen') -> Dropout -> softmax. NO Conv1D / LSTM. (The previous version embedded single characters only,
    which cannot express sub-word patterns such as 'secure-login', '.tk', 'paypa1'.)"""
    inp = keras.Input(shape=(NGRAM_TOKENS,), name="input")
    x = layers.Embedding(NGRAM_BUCKETS + 2, 16, mask_zero=True,
                          embeddings_regularizer=keras.regularizers.l2(1e-6))(inp)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(16, activation="relu", name="pen", kernel_regularizer=keras.regularizers.l2(1e-5))(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(N_CLS, activation="softmax")(x)
    m = keras.Model(inp, out, name="url_text_fasttext")
    m.compile(optimizer=make_opt(3e-3), loss=LOSS, metrics=["accuracy"])
    return m


def _res_block2d(x, f, stride=1):
    s = x
    y = layers.Conv2D(f, 3, strides=stride, padding="same", use_bias=False)(x)
    y = layers.BatchNormalization()(y); y = layers.Activation("relu")(y)
    y = layers.Conv2D(f, 3, padding="same", use_bias=False)(y)
    y = layers.BatchNormalization()(y)
    if stride != 1 or int(s.shape[-1]) != f:
        s = layers.Conv2D(f, 1, strides=stride, use_bias=False)(s)
        s = layers.BatchNormalization()(s)
    return layers.Activation("relu")(layers.Add()([y, s]))

def bld_image_resnet():
    """Mini ResNet: stem + 4 residual stages (16-32-64-128 channels, strides 1-2-2-2) + GAP."""
    inp = keras.Input(shape=(64, 64, 1), name="input")
    x = layers.Conv2D(16, 3, padding="same", use_bias=False)(inp)
    x = layers.BatchNormalization()(x); x = layers.Activation("relu")(x)
    for f, s in ((16, 1), (32, 2), (64, 2), (128, 2)):
        x = _res_block2d(x, f, s)
    x = layers.GlobalAveragePooling2D()(x)
    return _compile(keras.Model(inp, _head(x), name="image_resnet"), 1.5e-3)

def bld_image_vgg():
    """Mini VGG: stacks of 3x3 conv pairs + max-pool (32-64-128 channels) + GAP + Dense."""
    inp = keras.Input(shape=(64, 64, 1), name="input")
    x = inp
    for f in (32, 64, 128):
        for _ in range(2):
            x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x); x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D(2)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(layers.Dense(64, activation="relu")(x))
    return _compile(keras.Model(inp, _head(x), name="image_vgg"), 1.5e-3)

def _dense_block(x, n, growth):
    for _ in range(n):
        y = layers.BatchNormalization()(x); y = layers.Activation("relu")(y)
        y = layers.Conv2D(4 * growth, 1, use_bias=False)(y)
        y = layers.BatchNormalization()(y); y = layers.Activation("relu")(y)
        y = layers.Conv2D(growth, 3, padding="same", use_bias=False)(y)
        x = layers.Concatenate()([x, y])
    return x

def _transition(x):
    ch = int(x.shape[-1]) // 2
    x = layers.BatchNormalization()(x); x = layers.Activation("relu")(x)
    x = layers.Conv2D(ch, 1, use_bias=False)(x)
    return layers.AveragePooling2D(2)(x)

def bld_image_densenet():
    """Mini DenseNet-BC: 3 dense blocks (4 layers, growth 12) with compression-0.5 transitions."""
    inp = keras.Input(shape=(64, 64, 1), name="input")
    x = layers.Conv2D(24, 3, strides=2, padding="same", use_bias=False)(inp)
    x = _dense_block(x, 4, 12); x = _transition(x)
    x = _dense_block(x, 4, 12); x = _transition(x)
    x = _dense_block(x, 4, 12)
    x = layers.BatchNormalization()(x); x = layers.Activation("relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    return _compile(keras.Model(inp, _head(x), name="image_densenet"), 1.5e-3)

def bld_image_vit():
    """Tiny Vision Transformer: 8x8-pixel patches (64 tokens, d=48) -> conv positional encoding -> 2 encoder blocks -> mean-pool."""
    d = 48
    inp = keras.Input(shape=(64, 64, 1), name="input")
    x = layers.Conv2D(d, 8, strides=8, padding="valid")(inp)          # patch embedding -> (8, 8, d)
    x = layers.Reshape((64, d))(x)
    x = _conv_pos(x, d)
    for _ in range(2):
        x = _transformer_block(x, d, 4, 96, 0.1)
    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.GlobalAveragePooling1D()(x)
    return _compile(keras.Model(inp, _head(x), name="image_vit"), 1e-3)

def bld_image_convae(Xfit, Xes):
    """Convolutional autoencoder. Stage 1: UNSUPERVISED reconstruction on the training portion (labels never used; the
    early-stopping slice only monitors reconstruction loss). Stage 2: encoder + classification head fine-tuned with labels."""
    a_in = keras.Input(shape=(64, 64, 1))
    h = layers.Conv2D(16, 3, strides=2, padding="same", activation="relu", name="enc1")(a_in)
    h = layers.Conv2D(32, 3, strides=2, padding="same", activation="relu", name="enc2")(h)
    h = layers.Conv2D(16, 3, strides=2, padding="same", activation="relu", name="bottleneck")(h)   # 8x8x16
    d = layers.Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu")(h)
    d = layers.Conv2DTranspose(16, 3, strides=2, padding="same", activation="relu")(d)
    d = layers.Conv2DTranspose(1, 3, strides=2, padding="same", activation="sigmoid")(d)
    ae = keras.Model(a_in, d, name="image_convae_pretrain")
    ae.compile(optimizer=make_opt(1e-3), loss="mse")
    ae.fit(Xfit, Xfit, validation_data=(Xes, Xes), epochs=AE_EPOCHS, batch_size=BATCH, verbose=0,
           callbacks=[EarlyStopping(monitor="val_loss", mode="min", patience=5, restore_best_weights=True, verbose=0)])
    inp = keras.Input(shape=(64, 64, 1), name="input")
    x = ae.get_layer("enc1")(inp); x = ae.get_layer("enc2")(x); x = ae.get_layer("bottleneck")(x)
    x = layers.Dropout(0.3)(layers.Flatten()(x))
    return _compile(keras.Model(inp, _head(x), name="image_convae_classifier"), 5e-4)

DL_ARCHS = {
    "tabular_dnn":    dict(inp_type="tabular",  X_full=X_real_tr, build=lambda prep, Xf, Xe: bld_tabular_dnn(Xf.shape[1])),
    "tabular_resnet": dict(inp_type="tabular",  X_full=X_real_tr, build=lambda prep, Xf, Xe: bld_tabular_resnet(Xf.shape[1])),
    "tabular_ae":     dict(inp_type="tabular",  X_full=X_real_tr, build=lambda prep, Xf, Xe: bld_tabular_ae(Xf.shape[1], Xf, Xe)),
    "image_cnn":      dict(inp_type="image",    X_full=X_img_tr,  build=lambda prep, Xf, Xe: bld_image_cnn()),
    "image_resnet":   dict(inp_type="image",    X_full=X_img_tr,  build=lambda prep, Xf, Xe: bld_image_resnet()),
    "image_vgg":      dict(inp_type="image",    X_full=X_img_tr,  build=lambda prep, Xf, Xe: bld_image_vgg()),
    "image_densenet": dict(inp_type="image",    X_full=X_img_tr,  build=lambda prep, Xf, Xe: bld_image_densenet()),
    "image_vit":      dict(inp_type="image",    X_full=X_img_tr,  build=lambda prep, Xf, Xe: bld_image_vit()),
    "image_convae":   dict(inp_type="image",    X_full=X_img_tr,  build=lambda prep, Xf, Xe: bld_image_convae(Xf, Xe)),
    "url_text_model": dict(inp_type="url_text", X_full=X_url_tr,  build=lambda prep, Xf, Xe: bld_url_text_fasttext()),
    "url_char_cnn":   dict(inp_type="url_seq",  X_full=X_useq_tr, build=lambda prep, Xf, Xe: bld_seq_cnn(URL_VOCAB_SIZE, URL_MAXLEN)),
    "url_textcnn":    dict(inp_type="url_seq",  X_full=X_useq_tr, build=lambda prep, Xf, Xe: bld_seq_textcnn(URL_VOCAB_SIZE, URL_MAXLEN)),
    "url_cnn_bigru":  dict(inp_type="url_seq",  X_full=X_useq_tr, build=lambda prep, Xf, Xe: bld_seq_cnn_rnn(URL_VOCAB_SIZE, URL_MAXLEN, "gru")),
    "url_cnn_bilstm": dict(inp_type="url_seq",  X_full=X_useq_tr, build=lambda prep, Xf, Xe: bld_seq_cnn_rnn(URL_VOCAB_SIZE, URL_MAXLEN, "lstm")),
    "url_transformer": dict(inp_type="url_seq", X_full=X_useq_tr, build=lambda prep, Xf, Xe: bld_seq_transformer(URL_VOCAB_SIZE, URL_MAXLEN)),
}
DL_FAMILY = {"tabular_dnn": "tabular_nn", "tabular_resnet": "tabular_nn", "tabular_ae": "tabular_ae",
             "image_cnn": "image_pretrained", "image_resnet": "image_resnet", "image_vgg": "image_vgg",
             "image_densenet": "image_densenet", "image_vit": "image_attention", "image_convae": "image_ae",
             "url_text_model": "url_ngram", "url_char_cnn": "url_cnn", "url_textcnn": "url_cnn",
             "url_cnn_bigru": "url_rnn", "url_cnn_bilstm": "url_rnn", "url_transformer": "url_attention"}

if not USE_IMAGE_CNN:
    DL_ARCHS.pop("image_cnn", None)
    print("  [config] USE_IMAGE_CNN=False -> MobileNetV2 transfer model excluded (it scored ~chance in earlier experiments).")
if not USE_IMAGE_ARCHS:
    for _k in [k for k in DL_ARCHS if k.startswith("image_")]:
        DL_ARCHS.pop(_k)
    print("  [config] USE_IMAGE_ARCHS=False -> all image architectures excluded.")

def fit_prep(inp_type, X_raw_fit, is_synth_mask=None):
    return StandardScaler().fit(X_raw_fit) if inp_type == "tabular" else None

def apply_prep(inp_type, prep, X):
    if inp_type == "tabular": return prep.transform(X).astype(np.float32)
    if inp_type == "image":   return np.asarray(X, dtype=np.float32)
    return np.asarray(X, dtype=np.int32)


def es_split_idx(pool_idx, frac=ES_FRAC, seed=SEED):
    """Group-disjoint, label-stratified early-stopping slice carved from a TRAINING pool.
    Synthetic rows (if any) never enter the early-stopping slice."""
    pool_idx = np.asarray(pool_idx)
    real = pool_idx[~synth_mask_tr[pool_idx]]; syn = pool_idx[synth_mask_tr[pool_idx]]
    gl = group_label_map(groups_tr[real], y_tr[real])
    ug = np.array(list(gl.keys())); ul = np.array([gl[g] for g in ug])
    n_es = max(2, int(round(frac * len(ug))))
    _, es_g = train_test_split(ug, test_size=n_es, random_state=seed, stratify=ul)
    es_mask = np.isin(groups_tr[real], es_g)
    fit_i, es_i = np.concatenate([real[~es_mask], syn]), real[es_mask]
    assert_disjoint(fit_i[~synth_mask_tr[fit_i]], es_i, "early-stopping slice vs fitting rows")
    assert not synth_mask_tr[es_i].any(), "synthetic row in the early-stopping slice"
    assert len(np.unique(y_tr[es_i])) == 2, "early-stopping slice must contain both classes"
    return fit_i, es_i

def train_dl_on(key, fit_i, es_i, seed):
    """Fits ONE network. Everything learned from data (scaler/PCA, class weights, unsupervised AE pre-training,
    early stopping) uses only `fit_i` / `es_i`, which are subsets of a TRAINING portion."""
    spec = DL_ARCHS[key]; it = spec["inp_type"]; Xf = spec["X_full"]
    seed_everything(seed)
    prep = fit_prep(it, Xf[fit_i], synth_mask_tr[fit_i])
    Xfit, Xes = apply_prep(it, prep, Xf[fit_i]), apply_prep(it, prep, Xf[es_i])
    cw = compute_class_weight("balanced", classes=np.unique(y_tr[fit_i]), y=y_tr[fit_i])
    cw_map = {i: w for i, w in enumerate(cw)}
    sample_weights = np.array([cw_map[v] for v in y_tr[fit_i]], dtype=np.float32)
    m = spec["build"](prep, Xfit, Xes)
    m.fit(Xfit, to_categorical(y_tr[fit_i], N_CLS),
          validation_data=(Xes, to_categorical(y_tr[es_i], N_CLS)),
          sample_weight=sample_weights, epochs=EPOCHS, batch_size=BATCH,
          callbacks=CB_FACTORY(), verbose=0)
    return m, prep

def train_dl_member(key, pool_idx, seed):
    fit_i, es_i = es_split_idx(pool_idx, seed=seed)
    return train_dl_on(key, fit_i, es_i, seed)

def dl_proba(key, m, prep, X_raw):
    Z = apply_prep(DL_ARCHS[key]["inp_type"], prep, X_raw)
    return np.asarray(m.predict(Z, verbose=0, batch_size=256))[:, 1].astype(np.float64)    # column 1 = P(positive)

DL_cv = {}
for key in list(DL_ARCHS):
    print(f"\n  [DL:{key}] {N_CV_FOLDS} folds (fresh scaler/PCA/class-weights/AE-pretraining/callbacks per fold)...")
    t0 = time.time()
    try:
        oof = np.full(len(y_tr), np.nan, dtype=np.float64)
        members, rows = [], []
        for fi, (tr_i, va_i) in enumerate(CV_FOLDS):
            m, prep = train_dl_member(key, tr_i, seed=SEED + 31 * fi)
            p = dl_proba(key, m, prep, DL_ARCHS[key]["X_full"][va_i])
            oof[va_i] = p
            members.append((m, prep))
            rows.append(full_metrics(y_tr[va_i], pred_from_prob(p), p))
            print(f"    fold {fi}: n_tr={len(tr_i)} n_va={len(va_i)} BalAcc={rows[-1]['BalancedAccuracy']:.4f}")
        assert not np.isnan(oof[real_tr_idx]).any(), "a real training row never received an OOF prediction"
    except Exception as e:                       # one failing architecture must not kill a multi-hour run
        print(f"  [DL:{key}] SKIPPED -> {type(e).__name__}: {e}")
        DL_ARCHS.pop(key, None); continue
    mu, sd = fold_mean_std(rows)
    pooled = balanced_accuracy_score(y_tr[real_tr_idx], pred_from_prob(oof[real_tr_idx]))
    DL_cv[key] = dict(members=members, oof=oof, rows=rows, mean=mu, std=sd, pooled=pooled,
                      inp_type=DL_ARCHS[key]["inp_type"], arch_used=members[0][0].name)
    print(f"  [DL:{key}] CV BalAcc(mean±std over folds)={mu*100:.2f}±{sd*100:.2f}%  "
          f"[pooled-OOF diag {pooled*100:.2f}%]  arch actually used: {DL_cv[key]['arch_used']}  ({time.time()-t0:.0f}s)")

assert DL_cv, "no deep-learning architecture could be trained"
best_dl_key = max(DL_cv, key=lambda k: DL_cv[k]["mean"])
print(f"\n  Best DL by mean grouped-CV BalAcc: {best_dl_key} ({DL_cv[best_dl_key]['arch_used']}) — selected before any test evaluation")
print(f"  Final DL predictor = FOLD-BAGGING of the {N_CV_FOLDS} fold models (each trained on non-test data only); "
      "the same procedure is used at deployment.")

# ---- glue between the DL tier and the shared hybrid framework ----
X_ENG_TR, X_ENG_TE = X_real_tr, X_real_te
POS_NAME, NEG_TICK, POS_TICK = "malicious", "Benign", "Malicious"
_X_TEST_BY_TYPE = {"tabular": X_real_te, "image": X_img_te, "url_text": X_url_te, "url_seq": X_useq_te}
X_TEST = {k: _X_TEST_BY_TYPE[v["inp_type"]] for k, v in DL_ARCHS.items()}

# =============================================================================
# HYBRID MEMBER SELECTION (CV ONLY, one best model per algorithm FAMILY for diversity)
# =============================================================================
print("\n" + "=" * 78); print("  HYBRID MEMBER SELECTION (outer-CV scores only; test set not involved)"); print("=" * 78)
ML_STACK = pick_by_family({n: ml_cv[n]["mean"] for n in ml_cv}, ML_FAMILY, K_ML_STACK)
DL_STACK = pick_by_family({k: DL_cv[k]["mean"] for k in DL_cv}, DL_FAMILY, K_DL_STACK)
assert ML_STACK[0] == best_ml_name and DL_STACK[0] == best_dl_key
print(f"  ML members (best of each family): {ML_STACK}")
print(f"  DL members (best of each family): {DL_STACK}")
print("  NOTE: members are chosen with the OUTER-CV scores and then scored on the same outer folds, so the Hybrid CV score carries\n"
      "        a small selection optimism (the same mechanism that already applies to best-ML / best-DL). The held-out TEST set is\n"
      "        the unbiased check and is never used for any of these choices.")

# =============================================================================
# TIER C-HOLDOUT — Hybrid-Holdout (ABLATION ONLY: NOT comparable with ML/DL CV, NOT deployable)
#   Backbones are trained once on Base-Train; heads are trained/CV'd on Meta-Train (~25% of rows).
# =============================================================================
print("\n" + "=" * 78); print("  TIER C-HOLDOUT — HYBRID-HOLDOUT (ablation; Meta-Train CV only)"); print("=" * 78)
HEAD_BUILDERS = {
    "LightGBM": lambda: lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31,
                                            random_state=SEED, n_jobs=-1, verbose=-1),
    "XGBoost":  lambda: xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6,
                                           eval_metric="logloss", random_state=SEED, n_jobs=-1, verbosity=0),
    "CatBoost": lambda: CatBoostClassifier(iterations=300, learning_rate=0.05, depth=6,
                                            random_seed=SEED, verbose=0),
}

def grouped_cv_head(F, y, folds, builder):
    rows = []
    for a, b in folds:
        clf = builder(); clf.fit(F[a], y[a])
        p = clf.predict_proba(F[b])[:, 1]
        rows.append(full_metrics(y[b], pred_from_prob(p), p))
    return rows

def best_head_by_cv(F, y, folds):
    results = {}
    for hname, hb in HEAD_BUILDERS.items():
        mu, sd = fold_mean_std(grouped_cv_head(F, y, folds, hb))
        results[hname] = dict(mean=mu, std=sd)
        print(f"      head={hname:<9} CV BalAcc={mu*100:.2f}±{sd*100:.2f}%")
    best = max(results, key=lambda h: results[h]["mean"])
    return best, HEAD_BUILDERS[best], results[best]

_gl = group_label_map(groups_tr[real_tr_idx], y_tr[real_tr_idx])
_real_groups = np.array(list(_gl.keys())); _real_group_labels = np.array([_gl[g] for g in _real_groups])
_synth_groups = np.unique(groups_tr[synth_tr_idx])
_real_base_groups, hybrid_meta_groups = train_test_split(
    _real_groups, test_size=HYBRID_META_FRAC, random_state=SEED, stratify=_real_group_labels)
_hb_lab = np.array([_gl[g] for g in _real_base_groups])
_hfit_real_g, _hes_g = train_test_split(_real_base_groups, test_size=HYBRID_ES_FRAC, random_state=SEED, stratify=_hb_lab)

hybrid_meta_i = np.where(np.isin(groups_tr, hybrid_meta_groups))[0]
hybrid_es_i   = np.where(np.isin(groups_tr, _hes_g))[0]
hybrid_fit_i  = np.where(np.isin(groups_tr, np.concatenate([_hfit_real_g, _synth_groups])))[0]
assert_disjoint(hybrid_fit_i, hybrid_meta_i, "Hybrid fit vs Meta-Train")
assert_disjoint(hybrid_es_i,  hybrid_meta_i, "Hybrid early-stop vs Meta-Train")
assert_disjoint(hybrid_fit_i, hybrid_es_i,   "Hybrid fit vs early-stop")
assert not synth_mask_tr[hybrid_es_i].any() and not synth_mask_tr[hybrid_meta_i].any()
assert len(np.unique(y_tr[hybrid_es_i])) == 2 and len(np.unique(y_tr[hybrid_meta_i])) == 2

y_meta, groups_meta = y_tr[hybrid_meta_i], groups_tr[hybrid_meta_i]
if USE_GROUPS:
    META_CV_FOLDS = list(StratifiedGroupKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
                         .split(np.zeros(len(y_meta)), y_meta, groups=groups_meta))
else:
    META_CV_FOLDS = list(StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
                         .split(np.zeros(len(y_meta)), y_meta))
for fi, (a, b) in enumerate(META_CV_FOLDS):
    assert set(groups_meta[a].tolist()).isdisjoint(set(groups_meta[b].tolist())), f"Hybrid-head CV fold {fi} group leakage"
print(f"  Base-fit={len(hybrid_fit_i)} Base-early-stop={len(hybrid_es_i)} Meta-Train={len(hybrid_meta_i)} rows "
      f"(backbone early stopping never sees Meta-Train; test untouched)")

hybrid_backbones, emb_meta = {}, {}
for key in DL_STACK:
    m, prep = train_dl_on(key, hybrid_fit_i, hybrid_es_i, seed=SEED)
    ext = keras.Model(inputs=m.input, outputs=m.get_layer("pen").output)
    Zm = apply_prep(DL_ARCHS[key]["inp_type"], prep, DL_ARCHS[key]["X_full"][hybrid_meta_i])
    emb_meta[key] = ext.predict(Zm, verbose=0, batch_size=256).astype(np.float64)
    hybrid_backbones[key] = (m, prep, ext)
    print(f"    [{key}] Meta-Train embedding shape={emb_meta[key].shape}")

def holdout_features_train(subset):
    assert not np.isnan(ml_oof_prob[hybrid_meta_i]).any(), "Meta-Train rows must all have OOF ML probabilities"
    return np.hstack([X_ENG_TR[hybrid_meta_i], ml_oof_prob[hybrid_meta_i].reshape(-1, 1)]
                     + [emb_meta[k] for k in subset])

hold_cands = {}
print(f"\n  Searching {2**len(DL_STACK)-1} backbone subset(s) x {len(HEAD_BUILDERS)} heads (Meta-Train CV only)...")
for r in range(1, len(DL_STACK) + 1):
    for subset in combinations(DL_STACK, r):
        label = "+".join(subset)
        print(f"    [{label}] searching heads...")
        hname, hb, agg = best_head_by_cv(holdout_features_train(subset), y_meta, META_CV_FOLDS)
        hold_cands[label] = dict(subset=subset, head_name=hname, head_builder=hb, mean=agg["mean"], std=agg["std"])
best_hold_name = max(hold_cands, key=lambda k: hold_cands[k]["mean"])
_bh = hold_cands[best_hold_name]
hold_head = _bh["head_builder"](); hold_head.fit(holdout_features_train(_bh["subset"]), y_meta)
print(f"\n  Best Hybrid-Holdout combo: [{best_hold_name}] head={_bh['head_name']} "
      f"Meta-Train CV BalAcc={_bh['mean']*100:.2f}±{_bh['std']*100:.2f}% (NOT comparable with ML/DL/Stack CV)")

# =============================================================================
# TIER C — HYBRID-STACK with NESTED CV (all real training rows; the DEPLOYABLE Hybrid)
# =============================================================================
print("\n" + "=" * 78); print("  TIER C — HYBRID-STACK (nested OOF stacking; comparable CV)"); print("=" * 78)
print(f"""
  Level-1 members: ML {ML_STACK} + DL {DL_STACK} (best of each algorithm family). Level-2 input = logit(P({POS_NAME})) of
  each member [+ engineered features]. NESTED CV: for outer fold k the head is trained on INNER-OOF member predictions built
  ONLY from fold k's training portion ({N_INNER_FOLDS} inner {'grouped ' if USE_GROUPS else ''}folds), then scored on outer fold k with
  the outer-OOF member predictions (members that never saw fold k). Same outer folds + same metric as the ML and DL tiers.
""")
OOF_ALL = {f"ml:{n}": ml_cv[n]["oof"] for n in ML_STACK}
OOF_ALL.update({f"dl:{k}": DL_cv[k]["oof"] for k in DL_STACK})

def _logit(p, eps=LOGIT_EPS):
    p = np.clip(p, eps, 1 - eps); return np.log(p / (1 - p))

def stack_matrix(probs, eng, ml_names, dl_keys, inc_eng):
    """Column order (also the deployment contract):
       [engineered features if inc_eng] + logit([ML members in `ml_names` order, DL members in `dl_keys` order])"""
    P = _logit(np.column_stack([probs[f"ml:{n}"] for n in ml_names] + [probs[f"dl:{k}"] for k in dl_keys]))
    return np.hstack([eng, P]) if inc_eng else P

STACK_HEADS = dict(HEAD_BUILDERS)
STACK_HEADS["LogReg"] = lambda: Pipeline([("scaler", StandardScaler()),
                                          ("clf", LogisticRegression(C=1.0, max_iter=2000, random_state=SEED))])
STACK_HEADS["LogReg (C=0.1)"] = lambda: Pipeline([("scaler", StandardScaler()),
                                                  ("clf", LogisticRegression(C=0.1, max_iter=2000, random_state=SEED))])
STACK_HEADS["XGBoost (regularized)"] = lambda: xgb.XGBClassifier(
    n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
    reg_lambda=5.0, eval_metric="logloss", random_state=SEED, n_jobs=-1, verbosity=0)

t0 = time.time(); INNER = []
for k, (tr_i, va_i) in enumerate(CV_FOLDS):
    real_k = tr_i[~synth_mask_tr[tr_i]]; synth_k = tr_i[synth_mask_tr[tr_i]]
    if USE_GROUPS:
        sp = list(StratifiedGroupKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=SEED + 100 + k)
                  .split(real_k, y_tr[real_k], groups=groups_tr[real_k]))
    else:
        sp = list(StratifiedKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=SEED + 100 + k)
                  .split(real_k, y_tr[real_k]))
    probs = {mid: np.full(len(real_k), np.nan, dtype=np.float64) for mid in OOF_ALL}
    for j, (a, b) in enumerate(sp):
        assert_disjoint(real_k[a], real_k[b], f"inner split {k}.{j}")
        assert_disjoint(real_k[a], va_i, f"inner-train {k}.{j} vs OUTER validation")
        assert_disjoint(real_k[b], va_i, f"inner-val {k}.{j} vs OUTER validation")
        pool = np.concatenate([real_k[a], synth_k])
        for n in ML_STACK:
            probs[f"ml:{n}"][b] = ml_fit_predict(n, pool, X_ENG_TR[real_k[b]])
        for key in DL_STACK:
            m, prep = train_dl_member(key, pool, seed=SEED + 7919 * (k + 1) + 101 * j)
            probs[f"dl:{key}"][b] = dl_proba(key, m, prep, DL_ARCHS[key]["X_full"][real_k[b]])
    for n in probs:
        assert not np.isnan(probs[n]).any(), "inner OOF incomplete"
    INNER.append(dict(rows=real_k, probs=probs))
    print(f"    outer fold {k}: inner-OOF built on {len(real_k)} real rows ({time.time()-t0:.0f}s elapsed)")

def _member_sets():
    """Candidate member sets (all contain >=1 ML AND >=1 DL member, i.e. every candidate is a genuine hybrid)."""
    sets = {"all": (tuple(ML_STACK), tuple(DL_STACK)),
            "best1ML+best1DL": (tuple(ML_STACK[:1]), tuple(DL_STACK[:1])),
            "allML+best1DL": (tuple(ML_STACK), tuple(DL_STACK[:1])),
            "best1ML+allDL": (tuple(ML_STACK[:1]), tuple(DL_STACK))}
    seen, out = set(), {}
    for lbl, v in sets.items():
        if v not in seen:
            seen.add(v); out[lbl] = v
    return out
MEMBER_SETS = _member_sets()

stack_cands = {}
for set_lbl, (ml_names, dl_keys) in MEMBER_SETS.items():
    for inc_eng in (False, True):
        mats = []
        for k, (tr_i, va_i) in enumerate(CV_FOLDS):
            rows_k = INNER[k]["rows"]
            Ftr = stack_matrix(INNER[k]["probs"], X_ENG_TR[rows_k], ml_names, dl_keys, inc_eng)
            Fva = stack_matrix({n: OOF_ALL[n][va_i] for n in OOF_ALL}, X_ENG_TR[va_i], ml_names, dl_keys, inc_eng)
            mats.append((Ftr, y_tr[rows_k], Fva, y_tr[va_i]))
        for hname, hb in STACK_HEADS.items():
            rows, ps, ys_ = [], [], []
            for Ftr, ytr_k, Fva, yva in mats:
                clf = hb(); clf.fit(Ftr, ytr_k)
                p = clf.predict_proba(Fva)[:, 1]
                rows.append(full_metrics(yva, pred_from_prob(p), p)); ps.append(p); ys_.append(yva)
            mu, sd = fold_mean_std(rows)
            pooled = balanced_accuracy_score(np.concatenate(ys_), pred_from_prob(np.concatenate(ps)))
            lbl = f"{set_lbl}{'+eng' if inc_eng else ''} | {hname}"
            stack_cands[lbl] = dict(set_label=set_lbl, ml_names=ml_names, dl_keys=dl_keys, inc_eng=inc_eng, head=hname,
                                     builder=hb, mean=mu, std=sd, pooled=pooled, rows=rows)
print(f"\n  {len(stack_cands)} stack candidates evaluated. Top by NESTED CV (mean fold BalAcc):")
for lbl, c in sorted(stack_cands.items(), key=lambda kv: -kv[1]["mean"])[:8]:
    print(f"    {lbl:<52} {c['mean']*100:.2f}±{c['std']*100:.2f}%")
best_stack_name = max(stack_cands, key=lambda k: stack_cands[k]["mean"])
_bs = stack_cands[best_stack_name]
print(f"\n  Best Hybrid-Stack by nested CV: {best_stack_name} ({_bs['mean']*100:.2f}%) -- selected before test. It is the max over "
      f"{len(stack_cands)} candidates (ML tier: {len(ml_cv)}, DL tier: {len(DL_cv)}), so its CV score carries somewhat more "
      f"selection optimism than the single-model tiers.")

# FINAL STACKER: trained on the outer-OOF member predictions of ALL real training rows
Fs_tr = stack_matrix({n: OOF_ALL[n][real_tr_idx] for n in OOF_ALL}, X_ENG_TR[real_tr_idx],
                     _bs["ml_names"], _bs["dl_keys"], _bs["inc_eng"])
stack_head = _bs["builder"](); stack_head.fit(Fs_tr, y_tr[real_tr_idx])

# =============================================================================
# TIER SELECTION — CV ONLY (identical metric for every tier)
# =============================================================================
CV_TIER = {
    "ML":           dict(mean=ml_cv[best_ml_name]["mean"], std=ml_cv[best_ml_name]["std"],
                         pooled=ml_cv[best_ml_name]["pooled"], selected=best_ml_name, rows=ml_cv[best_ml_name]["rows"]),
    "DL":           dict(mean=DL_cv[best_dl_key]["mean"], std=DL_cv[best_dl_key]["std"],
                         pooled=DL_cv[best_dl_key]["pooled"], selected=best_dl_key, rows=DL_cv[best_dl_key]["rows"]),
    "Hybrid-Stack": dict(mean=_bs["mean"], std=_bs["std"], pooled=_bs["pooled"], selected=best_stack_name, rows=_bs["rows"]),
}
_TIER_RANK = {"ML": 0, "DL": 1, "Hybrid-Stack": 2}          # exact ties -> simplest tier
deploy_tier = max(CV_TIER, key=lambda t: (round(CV_TIER[t]["mean"], 12), -_TIER_RANK[t]))
print("\n  CV model-selection metric = mean±std over the same outer folds (pooled-OOF shown as diagnostic only):")
print(tabulate([[t, v["selected"], f"{v['mean']*100:.2f} ± {v['std']*100:.2f}", f"{v['pooled']*100:.2f}"]
                for t, v in CV_TIER.items()],
               headers=["Tier", "Selected model", "CV BalAcc mean±std (%)", "pooled-OOF diag (%)"], tablefmt="fancy_grid"))
_srt = sorted(CV_TIER.values(), key=lambda v: -v["mean"])
if _srt[0]["mean"] - _srt[1]["mean"] < _srt[0]["std"]:
    print("  NOTE: the top-2 tiers differ by less than one fold-std; the CV ranking is not decisive (state this in the report).")
print(f"  -> DEPLOYED TIER = {deploy_tier}  (chosen from CV only; ties go to the simplest tier)")

# =============================================================================
# MODEL SELECTION IS FROZEN.  TEST PREDICTIONS ARE COMPUTED HERE FOR THE FIRST TIME.
#   Every ML / DL / Hybrid candidate is evaluated on the test set for REPORTING ONLY; nothing below feeds back
#   into any selection (best model, members, heads, deployed tier were all fixed from CV above).
# =============================================================================
print("\n" + "=" * 78)
print("  MODEL SELECTION FROZEN (ML model, DL arch, hybrid members/features/head, threshold, deployed tier).")
print("  Evaluating ALL candidates on the held-out TEST set once, for reporting.")
print("=" * 78)

# ---- ML: report-only refit of every candidate on ALL training rows ------------------------------------------------
ml_full, ml_te_prob_all = {}, {}
for n in ml_cv:
    ml_full[n] = best_ml_pipeline if n == best_ml_name else ml_full_fit(n)
    ml_te_prob_all[n] = ml_full[n].predict_proba(X_ENG_TE)[:, 1]

# ---- DL: fold-bagged prediction of every trained architecture -----------------------------------------------------
dl_te_prob = {k: np.mean([dl_proba(k, m, prep, X_TEST[k]) for m, prep in DL_cv[k]["members"]], axis=0) for k in DL_cv}

# ---- Hybrid-Stack: every candidate (head refit on the outer-OOF member predictions of ALL real training rows) -----
TEST_FEATS = {**{f"ml:{n}": ml_te_prob_all[n] for n in ML_STACK}, **{f"dl:{k}": dl_te_prob[k] for k in DL_STACK}}
for lbl, c in stack_cands.items():
    F_c = stack_matrix({n: OOF_ALL[n][real_tr_idx] for n in OOF_ALL}, X_ENG_TR[real_tr_idx],
                       c["ml_names"], c["dl_keys"], c["inc_eng"])
    if lbl == best_stack_name:
        h = stack_head
    else:
        h = c["builder"](); h.fit(F_c, y_tr[real_tr_idx])
    c["test_prob"] = h.predict_proba(stack_matrix(TEST_FEATS, X_ENG_TE, c["ml_names"], c["dl_keys"], c["inc_eng"]))[:, 1]
st_te_prob = stack_cands[best_stack_name]["test_prob"]

# ---- Hybrid-Holdout (ablation) ------------------------------------------------------------------------------------
emb_te = {k: hybrid_backbones[k][2].predict(apply_prep(DL_ARCHS[k]["inp_type"], hybrid_backbones[k][1], X_TEST[k]),
                                             verbose=0, batch_size=256).astype(np.float64) for k in DL_STACK}
hold_te_prob = hold_head.predict_proba(
    np.hstack([X_ENG_TE, ml_te_prob_all[best_ml_name].reshape(-1, 1)] + [emb_te[k] for k in _bh["subset"]]))[:, 1]

ml_te_prob = ml_te_prob_all[best_ml_name]
TEST_PROB = {"ML": ml_te_prob, "DL": dl_te_prob[best_dl_key], "Hybrid-Stack": st_te_prob, "Hybrid-Holdout": hold_te_prob}
TEST_PRED = {n: pred_from_prob(p) for n, p in TEST_PROB.items()}      # same threshold for every tier
TEST_M    = {n: full_metrics(y_te, TEST_PRED[n], TEST_PROB[n]) for n in TEST_PROB}

# =============================================================================
# PER-MODEL RESULTS: Accuracy / Precision / Recall (+F1, BalAcc) for EVERY ML, DL and Hybrid model
#   CV columns = mean over the same outer folds (what selection used); Test columns = held-out, report only.
# =============================================================================
METRIC_KEYS = (("Acc", "Accuracy"), ("Prec", "Precision"), ("Rec", "Recall"), ("F1", "F1"), ("BalAcc", "BalancedAccuracy"))

def _result_row(tier, name, rows, prob, selected):
    tm = full_metrics(y_te, pred_from_prob(prob), prob)
    r = {"Tier": tier, "Model": name, "SelectedByCV": bool(selected)}
    for lab, key in METRIC_KEYS:
        mu, sd = fold_mean_std(rows, key); r[f"CV_{lab}"] = mu; r[f"CV_{lab}_std"] = sd
    for lab, key in METRIC_KEYS:
        r[f"Test_{lab}"] = tm[key]
    r["Test_ROC_AUC"] = tm.get("ROC_AUC", float("nan")); r["Test_PR_AUC"] = tm.get("PR_AUC", float("nan"))
    r["Test_MCC"] = tm["MCC"]
    r["TN"], r["FP"], r["FN"], r["TP"] = (int(v) for v in tm["ConfusionMatrix"])
    return r

df_ml = pd.DataFrame([_result_row("ML", n, ml_cv[n]["rows"], ml_te_prob_all[n], n == best_ml_name) for n in ml_cv])
df_dl = pd.DataFrame([_result_row("DL", k, DL_cv[k]["rows"], dl_te_prob[k], k == best_dl_key) for k in DL_cv])
df_hy = pd.DataFrame([_result_row("Hybrid-Stack", lbl, c["rows"], c["test_prob"], lbl == best_stack_name)
                      for lbl, c in stack_cands.items()])
df_all = pd.concat([df_ml, df_dl, df_hy], ignore_index=True)
for _nm, _df in (("ml_results", df_ml), ("dl_results", df_dl), ("hybrid_results", df_hy), ("all_model_results", df_all)):
    _df.sort_values("CV_BalAcc", ascending=False).to_csv(os.path.join(FIG_DIR, f"{_nm}.csv"), index=False)

def print_results(title, df, note=""):
    d = df.sort_values("CV_BalAcc", ascending=False)
    pc = lambda v: f"{v*100:.2f}"
    rows = [[("★ " if r.SelectedByCV else "") + r.Model, pc(r.CV_Acc), pc(r.CV_Prec), pc(r.CV_Rec), pc(r.CV_BalAcc),
             pc(r.Test_Acc), pc(r.Test_Prec), pc(r.Test_Rec), pc(r.Test_F1), pc(r.Test_BalAcc)] for r in d.itertuples()]
    print(f"\n  ===== {title} =====")
    print(tabulate(rows, headers=["Model", "CV Acc", "CV Prec", "CV Rec", "CV BalAcc",
                                  "Test Acc", "Test Prec", "Test Rec", "Test F1", "Test BalAcc"], tablefmt="fancy_grid"))
    print(f"  (all values in %; sorted by CV BalAcc; ★ = best of this tier by CV, which is what selection uses; "
          f"positive class = {POS_NAME}){note}")

print_results("ALL MACHINE-LEARNING MODELS", df_ml)
print_results("ALL DEEP-LEARNING MODELS (fold-bagged)", df_dl)
print_results(f"ALL HYBRID-STACK MODELS (members: ML {ML_STACK} + DL {DL_STACK})", df_hy,
              note=f"\n  Label = <member set>[+eng = raw features also fed to the head] | <level-2 head>. CSVs in ./{FIG_DIR}/")

print("\n  ===== FINAL REPORT (CV numbers decided the tier; TEST numbers are confirmation only) =====")
for t in ["ML", "DL", "Hybrid-Stack"]:
    v = CV_TIER[t]
    ensemble_note = " (Fold-Bagged Ensemble)" if t == "DL" else (" (Stacked Ensemble)" if t == "Hybrid-Stack" else " (Single Model)")
    print(f"  {t}  [{v['selected']}]:\n"
          f"      CV Balanced Accuracy (mean ± std over {N_CV_FOLDS} folds): {v['mean']*100:.2f} ± {v['std']*100:.2f}%\n"
          f"      pooled-OOF Balanced Accuracy (diagnostic only):          {v['pooled']*100:.2f}%\n"
          f"      Test Balanced Accuracy (held-out{ensemble_note}):  {TEST_M[t]['BalancedAccuracy']*100:.2f}%")
print(f"  Hybrid-Holdout [{best_hold_name}] (ablation): Meta-Train CV {_bh['mean']*100:.2f}±{_bh['std']*100:.2f}% "
      f"(not comparable) | Test BalAcc {TEST_M['Hybrid-Holdout']['BalancedAccuracy']*100:.2f}%")
print(f"  Selected deployment tier (CV only): {deploy_tier}")
_best_test_tier = max(["ML", "DL", "Hybrid-Stack"], key=lambda k: TEST_M[k]["BalancedAccuracy"])
if _best_test_tier != deploy_tier:
    print(f"  NOTE: the highest TEST score is {_best_test_tier}, but the tier is NOT switched on test results "
          f"(that would be test-set selection). Report this transparently.")
if CV_TIER["Hybrid-Stack"]["mean"] < max(CV_TIER["ML"]["mean"], CV_TIER["DL"]["mean"]):
    print("  NOTE: the best Hybrid-Stack did not beat the best single ML/DL model in CV. That is a legitimate result; "
          "no rule-bending is applied to make the hybrid win.")

def _d(a, b): return f"{(TEST_M[a]['BalancedAccuracy']-TEST_M[b]['BalancedAccuracy'])*100:+.2f}pp"
print("\n" + tabulate([
    ["ML", CV_TIER["ML"]["selected"], f"{CV_TIER['ML']['mean']*100:.2f}±{CV_TIER['ML']['std']*100:.2f}%",
     f"{TEST_M['ML']['BalancedAccuracy']*100:.2f}%", "-", "-"],
    ["DL", f"{best_dl_key} ({DL_cv[best_dl_key]['arch_used']}, bagged)", f"{CV_TIER['DL']['mean']*100:.2f}±{CV_TIER['DL']['std']*100:.2f}%",
     f"{TEST_M['DL']['BalancedAccuracy']*100:.2f}%", _d("DL", "ML"), "-"],
    ["Hybrid-Stack", best_stack_name, f"{_bs['mean']*100:.2f}±{_bs['std']*100:.2f}%",
     f"{TEST_M['Hybrid-Stack']['BalancedAccuracy']*100:.2f}%", _d("Hybrid-Stack", "ML"), _d("Hybrid-Stack", "DL")],
    ["Hybrid-Holdout*", best_hold_name, f"{_bh['mean']*100:.2f}±{_bh['std']*100:.2f}%*",
     f"{TEST_M['Hybrid-Holdout']['BalancedAccuracy']*100:.2f}%", _d("Hybrid-Holdout", "ML"), _d("Hybrid-Holdout", "DL")],
], headers=["Tier", "Selected", "CV BalAcc (mean±std)", "Test BalAcc", "Δ vs ML", "Δ vs DL"], tablefmt="fancy_grid"))
print("  * Hybrid-Holdout CV is on Meta-Train rows only -> not comparable; ablation, never deployed.")
for name, m in TEST_M.items():
    tn, fp, fn, tp = m["ConfusionMatrix"]
    print(f"  [{name}] Acc={m['Accuracy']*100:.2f}% BalAcc={m['BalancedAccuracy']*100:.2f}% "
          f"P={m['Precision']*100:.2f}% R={m['Recall']*100:.2f}% F1={m['F1']*100:.2f}% MCC={m['MCC']:.3f} "
          f"ROC-AUC={m.get('ROC_AUC', float('nan'))*100:.2f}% PR-AUC={m.get('PR_AUC', float('nan'))*100:.2f}% "
          f"CM(tn,fp,fn,tp)=({tn},{fp},{fn},{tp})  [positive class = {POS_NAME}]")

# =============================================================================
# STATISTICAL COMPARISON (resampling unit = URL group; paired; no CI-overlap rule)
# =============================================================================
print("\n" + "=" * 78); print("  STATISTICAL COMPARISON (test set)"); print("=" * 78)
gs = GroupStats(y_te, groups_te)
unit = "URL-group" if USE_GROUPS else "row (all rows independent: no duplicate group keys)"
print(f"  Resampling unit: {unit}; {gs.G} units; n_boot={N_BOOT}, n_perm={N_PERM}")
if gs.G < 40:
    print(f"  !! WARNING: only {gs.G} test groups; one group moves Balanced Accuracy by several points.")
boot = grouped_bootstrap(gs, TEST_PRED)
print(f"  Valid bootstrap resamples: {boot['n_used']} (discarded {boot['n_skipped']} lacking a class)")
print("  Per-model 95% percentile CI (descriptive; NOT used to decide significance):")
for n in TEST_PRED:
    lo, hi = _pct_ci(boot["ba"][n]); flo, fhi = _pct_ci(boot["f1"][n])
    print(f"    [{n}] BalAcc {TEST_M[n]['BalancedAccuracy']*100:.2f}% [{lo*100:.2f}, {hi*100:.2f}]   F1 [{flo*100:.2f}, {fhi*100:.2f}]")

PRIMARY_PAIRS = [("Hybrid-Stack", "ML"), ("Hybrid-Stack", "DL"), ("DL", "ML")]
EXTRA_PAIRS = [("Hybrid-Holdout", "ML"), ("Hybrid-Holdout", "DL"), ("Hybrid-Stack", "Hybrid-Holdout")]
perm_p = {}
print("\n  Paired differences in Balanced Accuracy (A - B): paired cluster-bootstrap 95% CI + paired group permutation test")
for a, b in PRIMARY_PAIRS + EXTRA_PAIRS:
    lo, hi = _pct_ci(boot["ba"][a] - boot["ba"][b])
    obs, p = paired_group_permutation(gs, TEST_PRED[a], TEST_PRED[b]); perm_p[(a, b)] = p
    mc = mcnemar_group(y_te, TEST_PRED[a], TEST_PRED[b], gs)
    print(f"    {a} - {b}: Δ={obs*100:+.2f}pp  95% CI [{lo*100:+.2f}, {hi*100:+.2f}]  permutation p={p:.4f}  "
          f"| McNemar(group-level) {mc['A_right_B_wrong']}/{mc['A_wrong_B_right']} p={mc['p_value']:.4f} "
          f"(tied groups excluded: {mc['n_tied_groups']})")
holm = holm_adjust({f"{a} - {b}": perm_p[(a, b)] for a, b in PRIMARY_PAIRS})
print("  Holm-adjusted permutation p-values for the 3 primary comparisons:")
for (a, b) in PRIMARY_PAIRS:
    k = f"{a} - {b}"; lo, hi = _pct_ci(boot["ba"][a] - boot["ba"][b]); excl = (lo > 0 or hi < 0)
    print(f"    {k}: p_holm={holm[k]:.4f}  CI excludes 0: {excl}  -> "
          f"{'difference statistically supported' if (holm[k] < 0.05 and excl) else 'NOT statistically supported on this test set'}")
print("  Interpretation: claim an advantage only where BOTH the Holm-adjusted p < 0.05 AND the paired CI excludes 0.")
print(f"  (The per-model tables above compare {len(df_all)} models on one test set; treat small differences between them as noise.)")

# =============================================================================
# ABLATION (descriptive: test numbers here never fed back into any decision)
# =============================================================================
print("\n" + "=" * 78); print("  ABLATION STUDY (descriptive)"); print("=" * 78)
_hA_key = best_dl_key
_hA_head = hold_cands[_hA_key]["head_builder"]()
_hA_head.fit(holdout_features_train((_hA_key,)), y_meta)
_hA_pred = pred_from_prob(_hA_head.predict_proba(
    np.hstack([X_ENG_TE, ml_te_prob.reshape(-1, 1), emb_te[_hA_key]]))[:, 1])
_abl = [["A. Engineered features only (best ML)", f"{CV_TIER['ML']['mean']*100:.2f}%", f"{TEST_M['ML']['BalancedAccuracy']*100:.2f}%"],
        [f"B. Best DL only ({best_dl_key}, bagged)", f"{CV_TIER['DL']['mean']*100:.2f}%", f"{TEST_M['DL']['BalancedAccuracy']*100:.2f}%"]]
for k in DL_STACK:
    if k != best_dl_key:
        _abl.append([f"B'. DL '{k}' only (bagged)", f"{DL_cv[k]['mean']*100:.2f}%",
                     f"{balanced_accuracy_score(y_te, pred_from_prob(dl_te_prob[k]))*100:.2f}%"])
_abl += [[f"C. Holdout: eng + ML-OOF + '{_hA_key}' embedding (Meta-Train CV*)", f"{hold_cands[_hA_key]['mean']*100:.2f}%*",
          f"{balanced_accuracy_score(y_te, _hA_pred)*100:.2f}%"],
         [f"D. Holdout best combo [{best_hold_name}] (Meta-Train CV*)", f"{_bh['mean']*100:.2f}%*",
          f"{TEST_M['Hybrid-Holdout']['BalancedAccuracy']*100:.2f}%"],
         [f"E. Nested-OOF Hybrid-Stack ({best_stack_name})", f"{_bs['mean']*100:.2f}%",
          f"{TEST_M['Hybrid-Stack']['BalancedAccuracy']*100:.2f}%"]]
_best_b11 = max((c for c in stack_cands.values() if c["set_label"] == "best1ML+best1DL"), key=lambda c: c["mean"], default=None)
if _best_b11 is not None:
    _abl.append(["F. Minimal stack: best ML + best DL (best head by CV)", f"{_best_b11['mean']*100:.2f}%",
                 f"{balanced_accuracy_score(y_te, pred_from_prob(_best_b11['test_prob']))*100:.2f}%"])
print(tabulate(_abl, headers=["Representation", "CV BalAcc (mean over folds)", "Test BalAcc"], tablefmt="fancy_grid"))
print("  * Meta-Train rows only; not comparable with the other CV scores.")

# =============================================================================
# VISUALIZATION
# =============================================================================
print(f"\n  Saving visualizations to ./{FIG_DIR}/ ...")
def savefig(name): plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, name), dpi=140); plt.close()
_tiers = ["ML", "DL", "Hybrid-Stack"]; _names = list(TEST_M.keys()); _cols = ["#4C72B0", "#DD8452", "#55A868", "#8172B3"]

plt.figure(figsize=(7, 4))
plt.bar(_tiers, [CV_TIER[t]["mean"]*100 for t in _tiers], yerr=[CV_TIER[t]["std"]*100 for t in _tiers], capsize=5, color=_cols[:3])
plt.ylabel("Grouped-CV Balanced Accuracy (%) mean ± std"); plt.title("Tier selection (CV only, same folds/metric)")
savefig("01_cv_comparison.png")

plt.figure(figsize=(8, 4))
plt.bar(_names, [TEST_M[n]["BalancedAccuracy"]*100 for n in _names], color=_cols)
plt.ylabel("Held-out Test Balanced Accuracy (%)"); plt.title("Final frozen test evaluation (one-shot)")
plt.xticks(rotation=15); savefig("02_test_comparison.png")

fig, axes = plt.subplots(1, len(_names), figsize=(4 * len(_names), 4))
for ax, name in zip(np.atleast_1d(axes), _names):
    tn, fp, fn, tp = TEST_M[name]["ConfusionMatrix"]; cm = np.array([[tn, fp], [fn, tp]])
    ax.imshow(cm, cmap="Blues"); ax.set_title(name)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels([f"Pred {NEG_TICK}", f"Pred {POS_TICK}"]); ax.set_yticklabels([f"True {NEG_TICK}", f"True {POS_TICK}"])
savefig("03_confusion_matrices.png")

plt.figure(figsize=(5, 5))
for name in _names:
    fpr, tpr, _ = roc_curve(y_te, TEST_PROB[name]); plt.plot(fpr, tpr, label=name)
plt.plot([0, 1], [0, 1], "k--", alpha=0.4); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.legend(); plt.title("ROC (held-out test)")
savefig("04_roc_curves.png")

plt.figure(figsize=(5, 5))
for name in _names:
    pr, rc, _ = precision_recall_curve(y_te, TEST_PROB[name]); plt.plot(rc, pr, label=name)
plt.xlabel("Recall"); plt.ylabel("Precision"); plt.legend(); plt.title("Precision-Recall (held-out test)")
savefig("05_pr_curves.png")

plt.figure(figsize=(8, 4.5)); plt.barh([r[0] for r in _abl], [float(r[2].strip('%')) for r in _abl], color="#4C72B0")
plt.xlabel("Test Balanced Accuracy (%) — descriptive"); plt.title("Ablation"); savefig("06_ablation.png")

plt.figure(figsize=(6, 4))
for i, t in enumerate(_tiers):
    vals = [f["BalancedAccuracy"]*100 for f in CV_TIER[t]["rows"]]
    plt.scatter([i]*len(vals), vals, alpha=0.5, color=_cols[i])
    plt.errorbar([i], [np.mean(vals)], yerr=[np.std(vals, ddof=1) if len(vals) > 1 else 0], fmt="o", capsize=5, color="k")
plt.xticks(range(3), _tiers); plt.ylabel("Fold Balanced Accuracy (%)"); plt.title("CV fold spread (same folds)"); savefig("07_cv_fold_spread.png")

_top = df_all.sort_values("CV_BalAcc", ascending=True).tail(30)
plt.figure(figsize=(9, 0.28 * len(_top) + 1.5))
_cmap = {"ML": _cols[0], "DL": _cols[1], "Hybrid-Stack": _cols[2]}
plt.barh([f"{t}: {m}"[:60] for t, m in zip(_top.Tier, _top.Model)], _top.CV_BalAcc * 100, color=[_cmap[t] for t in _top.Tier])
plt.xlabel("CV Balanced Accuracy (%)"); plt.title("Top-30 models by CV (all tiers)"); savefig("08_all_models_cv.png")
print(f"  Saved 8 figures + 4 result CSVs to ./{FIG_DIR}/")

# =============================================================================
# SAVING DEPLOYMENT ARTIFACTS + METADATA  (tier chosen by CV above; test only confirms)
# =============================================================================
print("\n" + "=" * 78); print("  SAVING DEPLOYMENT ARTIFACTS"); print("=" * 78)
print(f"  Deployed tier (CV-selected): {deploy_tier}  |  its held-out test BalAcc: {TEST_M[deploy_tier]['BalancedAccuracy']*100:.2f}%")
_h = hashlib.sha256()
for p_ in sorted(all_paths):
    _h.update(os.path.relpath(p_, dp).encode()); _h.update(str(os.path.getsize(p_)).encode())
DATASET_FINGERPRINT = _h.hexdigest()
_chk = X_real_tr[:SMOKE_N]       # round-trip check on TRAINING rows

IMAGE_PREPROC = ("grayscale (cv2.IMREAD_GRAYSCALE) -> normalize_qr_image -> cv2.resize(img,(64,64), INTER_AREA) -> float32 /255 -> reshape (64,64,1). "
                 "No augmentation anywhere. The pretrained MobileNetV2 branch applies Rescaling(2,-1) INSIDE the saved model.")
meta = {"tier": deploy_tier.lower().replace("-", "_"),
        "tier_selection_rule": "argmax of mean grouped-CV balanced accuracy over identical outer folds; test never used",
        "primary_metric": PRIMARY_METRIC, "threshold": THRESHOLD, "positive_class": "malicious", "label_map": LABEL_MAP,
        "real_dim": int(X_real.shape[1]), "feature_names": FEATURE_NAMES, "qr_version_mode": QR_VERSION_MODE,
        "qr_version_note": ("slot 0 = QR version/40 when qr_version_mode=='keep_one' -> the app MUST supply the version "
                            "(derive it from the image's module grid); slot 49 is a constant 0. Retrain with "
                            "QR_VERSION_MODE='none' if the version cannot be supplied at inference."),
        "image_preprocessing": IMAGE_PREPROC,
        "url_char2idx": URL_CHAR2IDX, "url_maxlen": URL_MAXLEN, "url_undecoded_token": URL_UNDECODED_TOKEN,
        "url_encoding": "inp_type 'url_text': decoded payload, strip, lowercase, first 200 chars, wrapped in ^...$; hashed char 2-5-grams (zlib.crc32 % 65536 + 2); empty/undecoded -> [1]; zero-pad to 800 tokens",
        "url_seq_encoding": "inp_type 'url_seq': encode_qr_url(): strip, lowercase, first 200 chars -> ids via meta['url_char2idx'] (unknown -> 1); empty/undecoded -> [meta['url_undecoded_token']]; zero-pad to meta['url_maxlen']",
        "url_ngram": {"sizes": list(NGRAM_SIZES), "buckets": NGRAM_BUCKETS, "tokens": NGRAM_TOKENS, "text_maxlen": NGRAM_TEXT_MAXLEN},
        "n_cv_folds": N_CV_FOLDS, "n_inner_folds": N_INNER_FOLDS, "seed": SEED,
        "cv_tier_scores": {t: dict(mean=float(v["mean"]), std=float(v["std"]), pooled_oof_diagnostic=float(v["pooled"]), selected=v["selected"])
                           for t, v in CV_TIER.items()},
        "cv_balanced_accuracy": float(CV_TIER[deploy_tier]["mean"]), "cv_balanced_accuracy_std": float(CV_TIER[deploy_tier]["std"]),
        "reported_test_balanced_accuracy": float(TEST_M[deploy_tier]["BalancedAccuracy"]),
        "n_train": int(len(y_tr)), "n_test": int(len(y_te)), "n_train_groups": len(tr_groups), "n_test_groups": len(te_groups),
        "software": SOFTWARE, "dataset_fingerprint_sha256": DATASET_FINGERPRINT, "deterministic_tf_requested": DETERMINISTIC_TF,
        "dl_arch_used": {k: DL_cv[k]["arch_used"] for k in DL_cv},
        "n_ml_candidates": len(ml_cv), "n_dl_candidates": len(DL_cv), "n_hybrid_candidates": len(stack_cands),
        "all_model_results_csv": os.path.join(FIG_DIR, "all_model_results.csv")}

def _dl_member_files(key, d, model_fmt, prep_fmt):
    files = {"models": [], "preps": [], "inp_type": d["inp_type"], "arch_used": d["arch_used"]}
    for i, (fm, prep) in enumerate(d["members"]):
        mp = model_fmt.format(key=key, i=i); fm.save(os.path.join(OUT_DIR, mp)); files["models"].append(mp)
        if prep is not None:
            pp = prep_fmt.format(key=key, i=i)
            with open(os.path.join(OUT_DIR, pp), "wb") as f: pickle.dump(prep, f)
            files["preps"].append(pp)
    return files

_INPUT_RECIPE = ("tabular: 178-d raw features -> that fold's scaler; image: meta['image_preprocessing']; "
                 "url_text: meta['url_encoding']; url_seq: meta['url_seq_encoding']")

if deploy_tier == "ML":
    meta["model_artifact"] = save_and_verify_artifact(best_ml_pipeline, os.path.join(OUT_DIR, "qr_deploy_model"), _chk)
    meta["model_name"] = best_ml_name; meta["inp_type"] = "flat_pipeline"
    meta["deployment_procedure"] = (
        "Load qr_deploy_model.pkl (Pipeline[scaler, clf], scaler bundled). Build the raw 178-d vector in meta['feature_names'] "
        "order (url_feat of the decoded payload + 128 pixel-block stats of the 64x64 image), call .predict_proba(X)[:,1]; "
        "label = 1 (malicious) iff prob >= meta['threshold']. FALLBACK if the pickle fails: model_artifact['prep_path'] (scaler) "
        "+ native classifier model_artifact['clf_path'] per ['clf_format'].")
    print(f"  qr_deploy_model.pkl ({best_ml_name}; native fallback={meta['model_artifact']['clf_format']}; reload-verified)")
elif deploy_tier == "DL":
    files = _dl_member_files(best_dl_key, DL_cv[best_dl_key], "qr_dl_backbone_fold{i}.keras", "qr_dl_scaler_fold{i}.pkl")
    meta["model_name"] = f"{best_dl_key} ({DL_cv[best_dl_key]['arch_used']})"; meta["inp_type"] = DL_cv[best_dl_key]["inp_type"]
    meta["n_folds_saved"] = len(files["models"]); meta["dl_files"] = files
    meta["deployment_procedure"] = (
        f"BAGGED PREDICTION REQUIRED: load all {len(files['models'])} qr_dl_backbone_fold*.keras files (+ matching qr_dl_scaler_fold*.pkl "
        f"if inp_type=='tabular'), build the model input exactly as for inp_type ({_INPUT_RECIPE}), run each, AVERAGE the softmax "
        f"outputs, column 1 = P(malicious); label = 1 iff prob >= meta['threshold']. Do not use a single fold alone.")
    print(f"  Saved {len(files['models'])} fold models ({best_dl_key}, {DL_cv[best_dl_key]['arch_used']}).")
else:  # Hybrid-Stack
    ml_names_used = list(_bs["ml_names"]); keys_used = list(_bs["dl_keys"])
    meta["model_artifact"] = save_and_verify_artifact(stack_head, os.path.join(OUT_DIR, "qr_deploy_model"), Fs_tr[:SMOKE_N])
    meta["stack_ml_names"] = ml_names_used
    meta["stack_ml_artifacts"] = {n: save_and_verify_artifact(ml_full[n], os.path.join(OUT_DIR, f"qr_deploy_ml_component_{i}"), _chk)
                                  for i, n in enumerate(ml_names_used)}
    meta["ml_component_artifact"] = meta["stack_ml_artifacts"][ml_names_used[0]]       # first ML member (back-compat key)
    meta["stack_dl_files"] = {key: _dl_member_files(key, DL_cv[key], "qr_stack_{key}_fold{i}.keras", "qr_stack_scaler_{key}_fold{i}.pkl")
                              for key in keys_used}
    meta["model_name"] = f"Hybrid-Stack: {best_stack_name}"; meta["inp_type"] = "hybrid_stack"
    meta["stack_dl_keys"] = keys_used
    meta["stack_member_order"] = [["ml", n] for n in ml_names_used] + [["dl", k] for k in keys_used]
    meta["stack_include_engineered"] = bool(_bs["inc_eng"]); meta["stack_head_name"] = _bs["head"]
    meta["n_folds_saved"] = N_CV_FOLDS; meta["head_input_dim"] = int(Fs_tr.shape[1]); meta["logit_eps"] = LOGIT_EPS
    assert meta["head_input_dim"] == (X_real.shape[1] if _bs["inc_eng"] else 0) + len(ml_names_used) + len(keys_used), "head width mismatch"
    meta["deployment_procedure"] = (
        f"1) ML probs: for each name in meta['stack_ml_names'] {ml_names_used} (this order) load the full Pipeline at "
        "meta['stack_ml_artifacts'][name]['pipeline_path'] and call .predict_proba(raw 178-d features in meta['feature_names'] order)[:,1]. "
        f"2) For each key in {keys_used} (this order): load ALL {N_CV_FOLDS} fold models in meta['stack_dl_files'][key]['models'] "
        f"(+ 'preps' scalers if tabular), build that key's input ({_INPUT_RECIPE}), run each, AVERAGE softmax, take column 1. "
        "3) Stack in EXACT order meta['stack_member_order'] (every ML member, then every DL member); logit: p=clip(p,eps,1-eps); "
        "log(p/(1-p)), eps=meta['logit_eps']. 4) If meta['stack_include_engineered'] is True: final = hstack([raw 178-d features, logit_probs]) "
        "else logit_probs; width must equal meta['head_input_dim']. 5) qr_deploy_model.pkl .predict_proba(final)[:,1]; "
        "label = 1 (malicious) iff prob >= meta['threshold'].")
    print(f"  Saved Hybrid-Stack head ({_bs['head']}) + {len(ml_names_used)} ML component(s) + {len(keys_used)} DL key(s) x {N_CV_FOLDS} fold models.")

with open(os.path.join(OUT_DIR, "qr_deploy_meta.pkl"), "wb") as f: pickle.dump(meta, f)
with open(os.path.join(OUT_DIR, "qr_deploy_meta.json"), "w") as f:
    json.dump({k: v for k, v in meta.items() if k != "url_char2idx"}, f, indent=2, default=str)
print("\n  NOTE FOR app.py: follow meta['deployment_procedure']; DL and Hybrid-Stack need fold-bagging; Hybrid-Stack needs ALL ML components in "
      "meta['stack_ml_artifacts'] and the new 'url_seq' input type; Hybrid-Holdout is not deployable.")
print(f"\n  Total runtime: {(time.time()-T0)/60:.1f} min")