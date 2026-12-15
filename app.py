"""
=============================================================================
QR CODE & URL SECURITY EVALUATOR  —  STREAMLIT APP  (FINAL + UPI MODEL)
=============================================================================
Run:  streamlit run app.py   OR   python app.py

REQUIRED FILES (same folder as app.py):
  From qr.py:
    qr_deploy_meta.pkl, qr_deploy_model.pkl, stack ML/DL fold files
  From phishing.py:
    phishing_deploy_meta.pkl, phishing_deploy_model.pkl, stack ML/DL fold files
  From trainupi.py:
    trainupi.py, upi_model.pkl

WORKFLOW:
  📷 QR Mode
    1. Detect & decode QR payload first.
    2. If UPI (upi://...) or BharatQR (000201...):
         Routed ONLY to trainupi model (upi_model.pkl + rules) -> SAFE / UNSAFE (PHISHING)
         with confidence probabilities + "Check with the payee for a more confirmed payment".
         (Website QR model and Website URL model are completely bypassed.)
    3. If Website URL / Non-UPI QR:
         Stage 1: 178-dim real feats -> QR hybrid stack -> SAFE / UNSAFE.
         Stage 2 (if Stage 1 = SAFE): decoded URL -> URL phishing hybrid stack.

  🔗 URL / UPI Link Mode
    - If input is UPI / BharatQR -> routed ONLY to trainupi model + payee verification notice.
    - If input is Website / URL  -> routed to URL phishing hybrid stack.
=============================================================================
"""

import sys, os, subprocess

# ── Resolve the directory where THIS script lives so models are always found ──
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

if __name__ == "__main__" and "streamlit" not in sys.modules:
    subprocess.run(
        ["streamlit", "run", os.path.abspath(__file__),
         "--server.headless", "false"], check=True)
    sys.exit(0)

import re, pickle, warnings, time
from collections import Counter
from urllib.parse import urlparse, unquote, urlunparse

import joblib
import numpy as np
import cv2
import streamlit as st
from PIL import Image

from trainupi import (
    KNOWN_UPI_HANDLES,
    RISKY_SCHEMES,
    VPA_RE as UPI_VPA_RE,
    extract as extract_upi_features,
    route_payload,
)

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# ════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="QR & URL Security Evaluator",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ════════════════════════════════════════════════════════════════════════════
#  CSS
# ════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Sora:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Sora', sans-serif; }

.stApp {
  background: #06040e;
  min-height: 100vh;
  overflow-x: hidden;
}

.stApp::before {
  content: '';
  position: fixed;
  inset: 0;
  background:
    radial-gradient(ellipse 80% 60% at 20% 0%,   rgba(123,47,247,.22) 0%, transparent 70%),
    radial-gradient(ellipse 60% 50% at 80% 10%,  rgba(0,200,255,.14) 0%, transparent 60%),
    radial-gradient(ellipse 50% 70% at 50% 100%, rgba(255,60,120,.10) 0%, transparent 70%),
    radial-gradient(ellipse 100% 100% at 50% 50%, #06040e 0%, #080618 100%);
  z-index: 0;
  pointer-events: none;
}
.stApp::after {
  content: '';
  position: fixed;
  inset: 0;
  background-image:
    radial-gradient(circle 1px at 15% 20%, rgba(123,47,247,.5) 0%, transparent 100%),
    radial-gradient(circle 1px at 72% 15%, rgba(0,200,255,.4) 0%, transparent 100%),
    radial-gradient(circle 1px at 88% 60%, rgba(255,60,120,.4) 0%, transparent 100%),
    radial-gradient(circle 1px at 30% 75%, rgba(123,47,247,.3) 0%, transparent 100%),
    radial-gradient(circle 1.5px at 55% 40%, rgba(0,230,150,.35) 0%, transparent 100%),
    radial-gradient(circle 1px at 10% 90%, rgba(0,200,255,.3) 0%, transparent 100%),
    radial-gradient(circle 1px at 95% 85%, rgba(255,60,120,.3) 0%, transparent 100%);
  z-index: 0;
  pointer-events: none;
  animation: twinkle 8s ease-in-out infinite alternate;
}
@keyframes twinkle {
  0%   { opacity: .4; }
  100% { opacity: 1; }
}

.main .block-container { position: relative; z-index: 1; }
[data-testid="stSidebar"] { position: relative; z-index: 2; }

.hero-wrap {
  text-align: center;
  padding: 2.6rem 1rem 1rem;
  position: relative;
}
.hero-badge {
  display: inline-block;
  background: rgba(123,47,247,.15);
  border: 1px solid rgba(123,47,247,.45);
  border-radius: 999px;
  padding: .32rem 1.2rem;
  font-size: .7rem;
  font-weight: 700;
  letter-spacing: .18em;
  color: #a07fff;
  margin-bottom: 1.1rem;
  animation: badgePulse 3s ease-in-out infinite;
}
@keyframes badgePulse {
  0%, 100% { box-shadow: 0 0 0 0 rgba(123,47,247,.0); }
  50%       { box-shadow: 0 0 0 6px rgba(123,47,247,.18); }
}
.hero-title {
  font-size: clamp(2rem, 5vw, 3.4rem);
  font-weight: 800;
  background: linear-gradient(135deg, #00d2ff 0%, #7b2ff7 45%, #ff6196 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
  margin: 0;
  line-height: 1.15;
  animation: titleShimmer 6s linear infinite;
  background-size: 300% 300%;
}
@keyframes titleShimmer {
  0%   { background-position: 0% 50%; }
  50%  { background-position: 100% 50%; }
  100% { background-position: 0% 50%; }
}
.hero-sub {
  font-size: .9rem;
  color: #5a5a8a;
  margin-top: .5rem;
  letter-spacing: .05em;
}
.glow-divider {
  width: 140px;
  height: 2px;
  background: linear-gradient(90deg, transparent, #7b2ff7, #00d2ff, transparent);
  margin: 1rem auto 2rem;
  border: none;
  animation: dividerGlow 3s ease-in-out infinite alternate;
}
@keyframes dividerGlow {
  0%   { box-shadow: none; width: 100px; }
  100% { box-shadow: 0 0 18px rgba(123,47,247,.7); width: 160px; }
}

.shield-icon {
  font-size: 4.5rem;
  display: block;
  margin-bottom: .6rem;
  animation: shieldFloat 4s ease-in-out infinite;
  filter: drop-shadow(0 0 20px rgba(123,47,247,.6));
}
@keyframes shieldFloat {
  0%, 100% { transform: translateY(0px) rotate(-2deg); }
  50%       { transform: translateY(-10px) rotate(2deg); }
}

.gcard {
  background: rgba(255,255,255,.04);
  border: 1px solid rgba(255,255,255,.09);
  border-radius: 22px;
  padding: 1.8rem 2rem;
  margin-bottom: 1.2rem;
  backdrop-filter: blur(18px);
  -webkit-backdrop-filter: blur(18px);
  transition: border-color .3s, box-shadow .3s, transform .2s;
  position: relative;
  overflow: hidden;
}
.gcard::before {
  content: '';
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 1px;
  background: linear-gradient(90deg, transparent, rgba(123,47,247,.5), rgba(0,200,255,.3), transparent);
}
.gcard:hover {
  border-color: rgba(123,47,247,.28);
  box-shadow: 0 8px 40px rgba(123,47,247,.15), 0 2px 12px rgba(0,0,0,.3);
  transform: translateY(-1px);
}
.gcard-title {
  font-size: .68rem;
  font-weight: 700;
  letter-spacing: .15em;
  text-transform: uppercase;
  color: #7b2ff7;
  margin-bottom: .9rem;
}

.payee-verify-box {
  background: linear-gradient(135deg, rgba(255,180,0,.14) 0%, rgba(123,47,247,.14) 100%);
  border: 1.5px solid rgba(255,200,61,.55);
  border-radius: 16px;
  padding: 1.1rem 1.4rem;
  margin: .9rem 0;
  color: #ffe8a3;
}
.payee-verify-title {
  font-size: .82rem;
  font-weight: 800;
  letter-spacing: .08em;
  text-transform: uppercase;
  color: #ffc83d;
  margin-bottom: .35rem;
}
.payee-verify-body {
  font-size: .88rem;
  line-height: 1.55;
  color: #fff2cc;
}

.verdict-safe {
  background: linear-gradient(135deg, rgba(0,40,25,.9) 0%, rgba(0,60,35,.9) 100%);
  border: 2px solid #00e87a;
  border-radius: 22px;
  padding: 2.5rem 2rem;
  text-align: center;
  position: relative;
  overflow: hidden;
  animation: safeGlow 2s ease-in-out infinite alternate;
}
.verdict-unsafe {
  background: linear-gradient(135deg, rgba(40,0,15,.9) 0%, rgba(60,0,22,.9) 100%);
  border: 2px solid #ff3a5c;
  border-radius: 22px;
  padding: 2.5rem 2rem;
  text-align: center;
  position: relative;
  overflow: hidden;
  animation: unsafeGlow 2s ease-in-out infinite alternate;
}
.verdict-neutral {
  background: linear-gradient(135deg, rgba(20,25,45,.9) 0%, rgba(30,35,60,.9) 100%);
  border: 2px solid #6a8fff;
  border-radius: 22px;
  padding: 2.5rem 2rem;
  text-align: center;
  position: relative;
  overflow: hidden;
}
@keyframes safeGlow {
  0%   { box-shadow: 0 0 20px rgba(0,232,122,.15); }
  100% { box-shadow: 0 0 40px rgba(0,232,122,.35), 0 0 80px rgba(0,232,122,.1); }
}
@keyframes unsafeGlow {
  0%   { box-shadow: 0 0 20px rgba(255,58,92,.15); }
  100% { box-shadow: 0 0 40px rgba(255,58,92,.35), 0 0 80px rgba(255,58,92,.1); }
}
.verdict-safe::before, .verdict-unsafe::before, .verdict-neutral::before {
  content: '';
  position: absolute;
  top: -50%; left: -50%; width: 200%; height: 200%;
  background: radial-gradient(circle at center, rgba(255,255,255,.02) 0%, transparent 60%);
  animation: verdictSpin 8s linear infinite;
}
@keyframes verdictSpin { to { transform: rotate(360deg); } }
.verdict-icon {
  font-size: 4rem;
  display: block;
  margin-bottom: .5rem;
  animation: verdictBounce 1s ease-out;
}
@keyframes verdictBounce {
  0%   { transform: scale(0) rotate(-10deg); opacity: 0; }
  60%  { transform: scale(1.2) rotate(5deg); }
  100% { transform: scale(1) rotate(0); opacity: 1; }
}
.verdict-title {
  font-size: 2.1rem;
  font-weight: 800;
  margin: .4rem 0;
  color: inherit;
}
.verdict-safe .verdict-title { color: #a8ffe0; }
.verdict-unsafe .verdict-title { color: #ffb8c0; }
.verdict-neutral .verdict-title { color: #c8d4ff; }
.verdict-reason {
  font-size: .9rem;
  color: rgba(255,255,255,.65);
  margin-top: .6rem;
  line-height: 1.6;
}

.conf-wrap { margin: 1.1rem 0 .5rem; }
.conf-label {
  display: flex;
  justify-content: space-between;
  font-size: .73rem;
  color: #8888aa;
  font-family: 'JetBrains Mono', monospace;
  margin-bottom: .38rem;
}
.conf-track {
  background: rgba(255,255,255,.06);
  border-radius: 999px;
  height: 12px;
  overflow: hidden;
  position: relative;
}
.conf-fill-safe {
  height: 100%;
  background: linear-gradient(90deg, #00c853, #00e87a);
  border-radius: 999px;
  transition: width 1.2s cubic-bezier(.25,.46,.45,.94);
  position: relative;
  overflow: hidden;
}
.conf-fill-unsafe {
  height: 100%;
  background: linear-gradient(90deg, #c62828, #ff3a5c);
  border-radius: 999px;
  transition: width 1.2s cubic-bezier(.25,.46,.45,.94);
  position: relative;
  overflow: hidden;
}
.conf-fill-safe::after, .conf-fill-unsafe::after {
  content: '';
  position: absolute;
  top: 0; left: -100%; width: 60%; height: 100%;
  background: linear-gradient(90deg, transparent, rgba(255,255,255,.25), transparent);
  animation: shimmer 2.5s ease-in-out infinite;
}
@keyframes shimmer { to { left: 200%; } }

.score-grid {
  display: flex;
  gap: .9rem;
  margin: 1rem 0;
  flex-wrap: wrap;
}
.score-tile {
  flex: 1;
  min-width: 110px;
  background: rgba(255,255,255,.045);
  border: 1px solid rgba(255,255,255,.08);
  border-radius: 14px;
  padding: 1rem 1.1rem;
  text-align: center;
  transition: all .3s;
}
.score-tile:hover { transform: translateY(-2px); background: rgba(255,255,255,.07); }
.s-label { font-size: .63rem; letter-spacing: .1em; text-transform: uppercase; color: #7a7aaa; margin-bottom: .3rem; }
.s-val { font-size: 1.5rem; font-weight: 800; font-family: 'JetBrains Mono', monospace; }

.stage-pill {
  display: inline-flex;
  align-items: center;
  gap: .4rem;
  padding: .28rem 1.1rem;
  border-radius: 999px;
  font-size: .7rem;
  font-weight: 700;
  letter-spacing: .08em;
  text-transform: uppercase;
  margin-bottom: .8rem;
}
.sp-blue  { background: rgba(0,140,255,.12);  color: #5bb4ff; border: 1px solid rgba(0,140,255,.3); }
.sp-green { background: rgba(0,200,83,.12);   color: #00e87a; border: 1px solid rgba(0,200,83,.3); }
.sp-red   { background: rgba(255,58,92,.12);  color: #ff6b7a; border: 1px solid rgba(255,58,92,.3); }
.sp-grey  { background: rgba(80,80,100,.10);  color: #666;    border: 1px solid rgba(80,80,100,.25); }
.sp-gold  { background: rgba(255,180,0,.12);  color: #ffc83d; border: 1px solid rgba(255,180,0,.3); }

.steprow {
  display: flex;
  align-items: flex-start;
  gap: .8rem;
  padding: .45rem 0;
  border-bottom: 1px solid rgba(255,255,255,.04);
  animation: stepFade .4s ease both;
}
.steprow:last-child { border-bottom: none; }
@keyframes stepFade {
  from { opacity: 0; transform: translateX(-8px); }
  to   { opacity: 1; transform: translateX(0); }
}
.step-ico { font-size: 1rem; width: 1.6rem; flex-shrink: 0; margin-top: .05rem; }
.step-txt { font-size: .84rem; line-height: 1.55; }
.c-done { color: #c8ffe8; }
.c-fail { color: #ffc8cc; }
.c-grey { color: #444466; }
.c-warn { color: #ffe0a0; }

.url-chip {
  background: rgba(0,0,0,.4);
  border: 1px solid rgba(0,200,255,.2);
  border-radius: 12px;
  padding: .6rem 1rem;
  font-family: 'JetBrains Mono', monospace;
  font-size: .76rem;
  color: #8ecaff;
  word-break: break-all;
  margin-top: .7rem;
  position: relative;
  overflow: hidden;
}
.url-chip::before {
  content: '';
  position: absolute;
  left: 0; top: 0; bottom: 0; width: 3px;
  background: linear-gradient(180deg, #00d2ff, #7b2ff7);
  border-radius: 999px 0 0 999px;
}

.mrow { display: flex; gap: .8rem; margin: .7rem 0; flex-wrap: wrap; }
.mtile {
  flex: 1;
  min-width: 90px;
  background: rgba(255,255,255,.04);
  border: 1px solid rgba(255,255,255,.07);
  border-radius: 13px;
  padding: .75rem 1rem;
  transition: all .3s;
}
.mtile:hover { background: rgba(123,47,247,.08); border-color: rgba(123,47,247,.25); }
.ml { font-size: .62rem; letter-spacing: .1em; text-transform: uppercase; color: #6a6a9a; }
.mv { font-size: 1.2rem; font-weight: 700; color: #d0d3ff; font-family: 'JetBrains Mono', monospace; }

[data-testid="stSidebar"] {
  background: rgba(6,4,18,.97) !important;
  border-right: 1px solid rgba(255,255,255,.07) !important;
}
[data-testid="stSidebar"] .stSuccess {
  background: rgba(0,200,83,.1) !important;
  border: 1px solid rgba(0,200,83,.25) !important;
  border-radius: 10px !important;
}
[data-testid="stSidebar"] .stError {
  background: rgba(255,58,92,.1) !important;
  border: 1px solid rgba(255,58,92,.25) !important;
  border-radius: 10px !important;
}

[data-testid="stFileUploader"] {
  border: 2px dashed rgba(123,47,247,.45) !important;
  border-radius: 18px !important;
  background: rgba(123,47,247,.04) !important;
  transition: border-color .3s, background .3s !important;
}
[data-testid="stFileUploader"]:hover {
  border-color: rgba(0,200,255,.6) !important;
  background: rgba(0,200,255,.05) !important;
}
.stTextInput input {
  background: rgba(255,255,255,.06) !important;
  border: 1.5px solid rgba(123,47,247,.4) !important;
  border-radius: 14px !important;
  color: #e0e0ff !important;
  transition: border-color .3s, box-shadow .3s !important;
}
.stTextInput input:focus {
  border-color: rgba(0,200,255,.7) !important;
  box-shadow: 0 0 0 3px rgba(0,200,255,.1) !important;
}

.stButton > button {
  border-radius: 14px !important;
  font-weight: 700 !important;
  letter-spacing: .04em !important;
  transition: all .25s !important;
}
.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #7b2ff7, #00aaff) !important;
  border: none !important;
  box-shadow: 0 4px 20px rgba(123,47,247,.4) !important;
}
.stButton > button[kind="primary"]:hover {
  transform: translateY(-2px) !important;
  box-shadow: 0 8px 30px rgba(123,47,247,.6) !important;
}
.stButton > button[kind="secondary"] {
  background: rgba(255,255,255,.05) !important;
  border: 1px solid rgba(255,255,255,.12) !important;
  color: #aaaacc !important;
}
.stButton > button[kind="secondary"]:hover {
  background: rgba(255,255,255,.08) !important;
  border-color: rgba(123,47,247,.35) !important;
  color: #ddddff !important;
}

.empty-state {
  text-align: center;
  padding: 4rem 2rem;
  color: #2a2a4a;
}
.empty-icon {
  font-size: 5rem;
  display: block;
  margin-bottom: .9rem;
  filter: grayscale(.4) opacity(.5);
  animation: emptyFloat 4s ease-in-out infinite;
}
@keyframes emptyFloat {
  0%, 100% { transform: translateY(0px); }
  50%       { transform: translateY(-12px); }
}
.empty-title { font-size: 1.1rem; color: #444466; margin-bottom: .3rem; font-weight: 600; }
.empty-sub   { font-size: .8rem; color: #333355; }

.info-cards {
  display: flex;
  gap: 1rem;
  margin: 2rem 0;
  flex-wrap: wrap;
}
.info-card {
  flex: 1;
  min-width: 160px;
  background: rgba(255,255,255,.03);
  border: 1px solid rgba(255,255,255,.07);
  border-radius: 16px;
  padding: 1.2rem 1.3rem;
  position: relative;
  overflow: hidden;
  transition: all .3s;
}
.info-card::after {
  content: '';
  position: absolute;
  bottom: 0; left: 0; right: 0; height: 2px;
  border-radius: 0 0 16px 16px;
}
.info-card.blue::after  { background: linear-gradient(90deg, #00aaff, #7b2ff7); }
.info-card.green::after { background: linear-gradient(90deg, #00c853, #00e87a); }
.info-card.red::after   { background: linear-gradient(90deg, #c62828, #ff3a5c); }
.info-card.gold::after  { background: linear-gradient(90deg, #f9a825, #ffc83d); }
.info-card:hover { transform: translateY(-3px); background: rgba(255,255,255,.055); }
.ic-icon  { font-size: 1.8rem; margin-bottom: .5rem; }
.ic-title { font-size: .72rem; letter-spacing: .1em; text-transform: uppercase; color: #6a6a9a; margin-bottom: .2rem; }
.ic-val   { font-size: 1.15rem; font-weight: 700; color: #d0d3ff; }

.scan-line {
  height: 2px;
  background: linear-gradient(90deg, transparent, #7b2ff7, #00d2ff, transparent);
  margin: 0 auto;
  animation: scanAnim 1.8s ease-in-out infinite;
  border-radius: 999px;
}
@keyframes scanAnim {
  0%   { width: 0%; opacity: 1; }
  50%  { width: 100%; opacity: 1; }
  100% { width: 0%; opacity: 0; }
}

#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
#  MODEL LOADER
# ════════════════════════════════════════════════════════════════════════════
def _model_path(fname):
    """Return absolute path to a model file sitting next to app.py."""
    return os.path.join(SCRIPT_DIR, fname)


META_FILES = {
    "qr_meta"  : "qr_deploy_meta.pkl",
    "url_meta" : "phishing_deploy_meta.pkl",
}
OPT_PKL_FILES = {
    "qr_model"  : "qr_deploy_model.pkl",
    "url_model" : "phishing_deploy_model.pkl",
}
UPI_MODEL_FILE = "upi_model.pkl"


@st.cache_resource(show_spinner=False)
def load_models():
    """Load the hybrid-stack deployment contracts and the trainupi risk model."""
    loaded, missing = {}, []
    for key, fname in META_FILES.items():
        path = _model_path(fname)
        if not os.path.isfile(path):
            missing.append(fname); continue
        try:
            with open(path, "rb") as f: loaded[key] = pickle.load(f)
        except Exception as e: missing.append(f"{fname}: {e}")

    def pkl(fname):
        with open(_model_path(fname), "rb") as f: return pickle.load(f)

    for key, fname in OPT_PKL_FILES.items():
        if key == "qr_model" and loaded.get("qr_meta", {}).get("tier") == "hybrid_stack":
            try: loaded[key] = pkl(fname)
            except Exception as e: missing.append(f"{fname}: {e}")
        elif key == "url_model" and loaded.get("url_meta", {}).get("tier") == "hybrid_stack":
            try: loaded[key] = pkl(fname)
            except Exception as e: missing.append(f"{fname}: {e}")

    # Load the trained UPI risk bundle produced by trainupi.py (upi_model.pkl)
    upi_path = _model_path(UPI_MODEL_FILE)
    if os.path.isfile(upi_path):
        try:
            loaded["upi_bundle"] = joblib.load(upi_path)
        except Exception as e:
            missing.append(f"{UPI_MODEL_FILE}: {e}")
    else:
        missing.append(UPI_MODEL_FILE)

    for domain, meta_key in [("qr", "qr_meta"), ("url", "url_meta")]:
        meta = loaded.get(meta_key, {})
        names = meta.get("stack_ml_names", [])
        artifacts = meta.get("stack_ml_artifacts", {})
        for i, name in enumerate(names):
            artifact = artifacts.get(name, {})
            fname = artifact.get("pipeline_path")
            if fname and os.path.isfile(_model_path(fname)):
                try: loaded[f"{domain}_stack_ml_{i}"] = pkl(fname)
                except Exception as e: missing.append(f"{fname}: {e}")
            else: missing.append(fname or f"{domain} ML stack artifact missing")

    try:
        from tensorflow import keras as tfk
    except Exception as e:
        tfk = None; missing.append(f"TensorFlow/Keras import: {type(e).__name__}: {e}")
    if tfk:
        for domain, meta_key in [("qr", "qr_meta"), ("url", "url_meta")]:
            meta = loaded.get(meta_key, {})
            for key, spec in meta.get("stack_dl_files", {}).items():
                fold_models = []
                for fname in spec.get("models", []):
                    path = _model_path(fname)
                    if not os.path.isfile(path): missing.append(fname); continue
                    try: fold_models.append(tfk.models.load_model(path))
                    except Exception as e: missing.append(f"{fname}: {type(e).__name__}: {e}")
                loaded[f"{domain}_stack_dl_{key}"] = fold_models
    loaded["qr_tier"] = loaded.get("qr_meta", {}).get("tier")
    loaded["url_tier"] = loaded.get("url_meta", {}).get("tier")
    return loaded, missing


def all_loaded(models):
    return (models.get("qr_meta", {}).get("tier") == "hybrid_stack" and
            models.get("url_meta", {}).get("tier") == "hybrid_stack" and
            "qr_model" in models and "url_model" in models and
            "qr_stack_ml_0" in models and "url_stack_ml_0" in models and
            bool(models.get("qr_stack_dl_url_text_model")) and
            bool(models.get("url_stack_dl_char_textcnn")) and
            "upi_bundle" in models)


# ════════════════════════════════════════════════════════════════════════════
#  UPI / BHARATQR EVALUATION  (uses trainupi.py model + upi_features.py)
# ════════════════════════════════════════════════════════════════════════════
VERIFY_PAYEE_NOTICE = (
    "Check with the payee for a more confirmed payment: verify the recipient's "
    "registered name and UPI ID (VPA) directly with the merchant or person before entering your UPI PIN."
)


def _upi_rules_flag(routed):
    """High-precision deterministic rules aligned with trainupi.py rules_flag()."""
    if routed.get("action") in ("collect", "mandate"):
        return True, "UPI collect/mandate request detected (can trigger recurring or pull payments)."
    if routed.get("flags"):
        return True, "; ".join(routed["flags"])
    vpa = (routed.get("vpa") or "").strip()
    if not vpa or not UPI_VPA_RE.match(vpa):
        return True, "Payee UPI ID (pa) is missing or has an invalid VPA format."
    handle = vpa.split("@", 1)[1].lower()
    if handle not in KNOWN_UPI_HANDLES:
        return True, f"PSP handle '@{handle}' is not in the verified NPCI/bank handle list."
    fields = routed.get("fields") or {}
    if "url" in fields or any(re.match(r"(?i)^(https?:)?//|^www\.", v or "") for v in fields.values()):
        return True, "Payment payload embeds an external web URL."
    return False, None


def eval_upi(raw_payload, models, routed=None):
    """Evaluate a UPI deep link or BharatQR/EMVCo payload using trainupi.py's model."""
    routed = routed or route_payload(raw_payload)
    t0 = time.time()

    vpa = unquote(routed.get("vpa") or "").strip()
    fields = routed.get("fields") or {}
    pn = unquote(fields.get("pn", "")).strip()
    am = unquote(fields.get("am", "")).strip()

    rule_flagged, rule_reason = _upi_rules_flag(routed)

    bundle = models.get("upi_bundle")
    if not bundle or "model" not in bundle:
        raise RuntimeError("UPI risk model (upi_model.pkl) is not loaded — run trainupi.py first.")

    upi_model = bundle["model"]
    threshold = float(bundle.get("threshold", 0.5))
    X_upi = np.asarray([extract_upi_features(raw_payload)], dtype=np.float64)

    if hasattr(upi_model, "predict_proba"):
        proba = upi_model.predict_proba(X_upi)[0]
        phish_prob = float(proba[1]) * 100.0
        safe_prob = float(proba[0]) * 100.0
    else:
        pred_cls = int(upi_model.predict(X_upi)[0])
        phish_prob = 100.0 if pred_cls == 1 else 0.0
        safe_prob = 100.0 - phish_prob

    model_flagged = (phish_prob / 100.0) >= threshold
    is_unsafe = bool(rule_flagged or model_flagged)

    if rule_flagged and not model_flagged:
        phish_prob = max(phish_prob, 95.0)
        safe_prob = round(100.0 - phish_prob, 1)
        phish_prob = round(phish_prob, 1)
    else:
        phish_prob = round(phish_prob, 1)
        safe_prob = round(100.0 - phish_prob, 1)

    elapsed = round(time.time() - t0, 3)
    payee_desc = f"Payee: **{pn or 'Not specified'}** (`{vpa or 'missing VPA'}`)"
    if am:
        payee_desc += f" · Amount: **₹{am}**"

    if is_unsafe:
        why = rule_reason if rule_flagged else "UPI risk model flagged suspicious payment/lure/impersonation patterns."
        verdict = "UNSAFE (PHISHING)"
        s2_label = "PHISHING (rule)" if rule_flagged else "PHISHING"
        reason = (
            f"Detected as a **PHISHING / SCAM UPI payment** 🚨 ({why}). "
            f"{payee_desc}. **{VERIFY_PAYEE_NOTICE}**"
        )
    else:
        verdict = "SAFE"
        s2_label = "SAFE"
        reason = (
            f"UPI payment payload passed structural and ML risk checks ✅ ({safe_prob:.1f}% safe confidence). "
            f"{payee_desc}. **{VERIFY_PAYEE_NOTICE}**"
        )

    return {
        "mode": "upi",
        "payload_type": routed.get("kind", "upi"),
        "decoded_url": raw_payload.strip(),
        "s2_cls": 1 if is_unsafe else 0,
        "s2_safe": safe_prob,
        "s2_unsafe": phish_prob,
        "s2_label": s2_label,
        "verdict": verdict,
        "reason": reason,
        "verify_with_payee": True,
        "verify_message": VERIFY_PAYEE_NOTICE,
        "payee_vpa": vpa,
        "payee_name": pn,
        "payee_amount": am,
        "timing": {"stage2": elapsed},
    }


# ════════════════════════════════════════════════════════════════════════════
#  FEATURE EXTRACTORS & RULE FILTER FOR WEBSITE URLs
# ════════════════════════════════════════════════════════════════════════════

def clean_url(raw_url):
    """Preserve UPI/BharatQR/custom schemes verbatim; strip leading junk before http(s)/www."""
    if not raw_url:
        return ""
    s = raw_url.strip()
    if s[:4].lower() == "upi:" or s.startswith("000201"):
        return s
    m = re.search(r'(https?://|www\.)', s, re.IGNORECASE)
    return s[m.start():].strip() if m else s


KNOWN_SAFE_DOMAINS = {
    "bankofindia.co.in", "sbi.co.in", "onlinesbi.sbi", "hdfcbank.com",
    "icicibank.com", "axisbank.com", "pnbindia.in", "canarabank.com",
    "unionbankofindia.co.in", "idfcfirstbank.com", "kotak.com",
    "yesbank.in", "federalbank.co.in", "rblbank.com",
    "paytm.com", "phonepe.com", "gpay.google.com", "pay.google.com",
    "npci.org.in", "bhimupi.org.in",
}

# TRUSTED_PLATFORM_DOMAINS = {
#     "google.com", "cloud.google.com", "console.cloud.google.com",
#     "accounts.google.com", "github.com", "githubusercontent.com",
#     "render.com", "vercel.com", "netlify.com", "aws.amazon.com",
#     "azure.microsoft.com", "microsoft.com",
#     "cloudflare.com", "stripe.com", "anthropic.com", "openai.com",
#     "npmjs.com", "pypi.org",
# }

# UGC_HOSTING_PATTERNS = {
#     "sites.google.com", "docs.google.com", "forms.gle", "script.google.com",
#     "storage.googleapis.com", "drive.google.com",
#     "github.io", "githubusercontent.com",
#     "firebaseapp.com", "web.app", "page.link",
#     "herokuapp.com", "netlify.app", "vercel.app",
#     "blogspot.com", "weebly.com", "wixsite.com",
#     "amazonaws.com",
# }

REDIRECT_PARAM_KEYS = {
    "continue", "url", "redirect", "redirect_uri", "redir", "next",
    "return", "returnto", "return_to", "dest", "destination", "out",
    "target", "u", "r", "goto", "forward",
}

TRACKING_PARAM_PREFIXES = (
    "utm_", "_gl", "_ga", "_gac", "_gcl", "gclid", "fbclid",
    "msclkid", "mc_eid", "mc_cid", "igshid", "ref_src",
)

VPA_RE = re.compile(r'(?:^|[?&])pa=([a-zA-Z0-9.\-_]{2,64})@([a-zA-Z0-9.\-_]{2,32})')


def _extract_domain(payload):
    s = payload.strip()
    s = re.sub(r'^[a-zA-Z][a-zA-Z0-9+.\-]*://', '', s)
    s = re.split(r'[/?&#]', s, maxsplit=1)[0]
    return s.split(':')[0].lower()


def _domain_matches(dm, known_domains):
    dm = dm.lower().rstrip(".")
    for known in known_domains:
        if dm == known or dm.endswith("." + known):
            return True
    return False


def _is_ugc_hosting(dm):
    dm = dm.lower().rstrip(".")
    for pattern in UGC_HOSTING_PATTERNS:
        if dm == pattern or dm.endswith("." + pattern):
            return True
    return False


def _looks_like_url(s):
    s = unquote(s or "").strip()
    return s.lower().startswith(("http://", "https://", "www."))


def _extract_redirect_target(url_str):
    try:
        p = urlparse(url_str if "://" in url_str else "http://" + url_str)
    except Exception:
        return None
    for part in (p.query or "").split("&"):
        if "=" not in part:
            continue
        key, _, val = part.partition("=")
        if key.lower() in REDIRECT_PARAM_KEYS and _looks_like_url(val):
            return unquote(val)
    return None


def strip_tracking_params(url_str):
    try:
        p = urlparse(url_str if "://" in url_str else "http://" + url_str)
    except Exception:
        return url_str
    if not p.query:
        return url_str
    kept = []
    for part in p.query.split("&"):
        key = part.split("=", 1)[0]
        if not any(key.startswith(pref) for pref in TRACKING_PARAM_PREFIXES):
            kept.append(part)
    new_query = "&".join(kept)
    rebuilt = p._replace(query=new_query)
    out = urlunparse(rebuilt)
    if not url_str.lower().startswith(("http://", "https://")):
        out = out.replace("http://", "", 1)
    return out


def rule_based_verdict(raw_payload):
    """Structural check run BEFORE the ML/DL/Hybrid web-phishing model."""
    if not raw_payload:
        return "proceed", None

    payload = raw_payload.strip()
    low = payload.lower()

    m = VPA_RE.search(payload)
    has_valid_vpa = bool(m) and m.group(2).lower() in KNOWN_UPI_HANDLES
    if has_valid_vpa:
        dm = _extract_domain(payload)
        if _domain_matches(dm, KNOWN_SAFE_DOMAINS):
            return "safe", (f"UPI-collect link on a known bank domain "
                            f"('{dm}') with a valid VPA handle "
                            f"('@{m.group(2)}'). {VERIFY_PAYEE_NOTICE}")

    if low.startswith(("https://", "http://", "www.")):
        dm = _extract_domain(payload)
        if _domain_matches(dm, KNOWN_SAFE_DOMAINS):
            return "safe", (f"Domain '{dm}' matches a known, regulated "
                            f"bank/payment-provider registry entry.")

    if low.startswith(("https://", "http://", "www.")):
        dm = _extract_domain(payload)
        if _is_ugc_hosting(dm):
            return "proceed", None

        redirect_target = _extract_redirect_target(payload)
        if redirect_target:
            inner_verdict, _inner_reason = rule_based_verdict(redirect_target)
            if inner_verdict == "safe":
                return "safe", (f"'{dm}' redirects to a destination "
                                f"('{redirect_target[:60]}') that is "
                                f"independently recognized as safe.")
            return "proceed", None

        if _domain_matches(dm, TRUSTED_PLATFORM_DOMAINS):
            return "safe", (f"Domain '{dm}' matches a known, widely-trusted "
                            f"platform, with no third-party content "
                            f"hosting or embedded redirect detected.")

    return "proceed", None


def extract_url_feat(url_str, vnum=10):
    """50-dim URL features — identical to qr.py url_feat()."""
    out = np.zeros(50, dtype=np.float32)
    i   = [0]
    def put(v):
        if i[0] < 50: out[i[0]] = float(v); i[0] += 1
    put(float(vnum) / 40.0)
    if not url_str or len(url_str) < 3: return out
    url = url_str.strip().lower()
    put(min(len(url), 400)); put(int(url.startswith("https")))
    put(int(url.startswith("http")))
    try:
        p  = urlparse(url if "://" in url else "http://" + url)
        dm = (p.netloc or "").split(":")[0]; pa = p.path or ""; qu = p.query or ""
    except Exception: dm = ""; pa = ""; qu = ""
    put(min(len(dm), 100)); put(min(len(pa), 200)); put(min(len(qu), 200))
    for ch in [".", "-", "_", "/", "?", "=", "&", "@", "%"]:
        put(min(url.count(ch), 30))
    put(int(url.count("//") > 1)); put(int("www" in dm))
    sd = dm.split(".") if dm else [""]
    put(min(len(sd), 10)); put(len(sd[-1]) if sd else 0); put(len(sd[0]) if sd else 0)
    put(int(bool(re.search(r'\d+\.\d+\.\d+\.\d+', dm))))
    pp = [x for x in pa.split("/") if x]
    put(min(len(pp), 10)); put(max((len(x) for x in pp), default=0))
    put(int(any(e in pa for e in [".php", ".asp", ".html"])))
    put(int(any(c.isdigit() for c in pa)))
    kw = sum(1 for k in ["login","secure","account","bank","paypal",
                          "password","verify","update","confirm"] if k in url)
    put(min(kw, 15)); put(int(kw > 0))
    tld = ("." + sd[-1]) if len(sd) > 1 else ""
    put(int(tld in {".xyz",".tk",".ml",".ga",".cf",".gq",".pw",
                    ".cc",".ws",".biz",".click",".link",".download"}))
    if dm:
        cnt = Counter(dm); tot = len(dm)
        put(-sum(c/tot * np.log2(c/tot + 1e-10) for c in cnt.values()))
    else:
        put(0.0)
    put(sum(c.isdigit() for c in url) / max(len(url), 1))
    put(sum(1 for c in url if not c.isalnum() and c not in "://._-") / max(len(url), 1))
    put(sum(c.isdigit() for c in dm) / max(len(dm), 1))
    put(int(any(c.isdigit() for c in dm)))
    for thr in [75, 100, 150, 200]: put(int(len(url) > thr))
    put(int(len(sd) > 3)); put(int(len(sd) > 5)); put(int("-" in dm))
    put(int(len(dm) > 20)); put(int(len(dm) > 40))
    put(url.count(".") / max(len(url), 1))
    put(int("redirect" in url)); put(int("bit.ly" in url))
    put(int(len(pp) > 3)); put(int(len(qu) > 50))
    put(int(url.count("http") > 1)); put(float(vnum))
    return out


def extract_pix_feat(img_gray):
    """128-dim pixel block stats — identical to qr.py pix_feat()."""
    img64 = cv2.resize(img_gray, (64, 64)).astype(np.float32) / 255.0
    feats = []
    for r in range(8):
        for c in range(8):
            b = img64[r*8:(r+1)*8, c*8:(c+1)*8]
            feats.extend([b.mean(), b.std()])
    return np.array(feats, dtype=np.float32)


def _qr_preprocess_variants(img_gray):
    yield "original", img_gray
    try:
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        yield "clahe", clahe.apply(img_gray)
    except Exception:
        pass
    try:
        _, otsu = cv2.threshold(img_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        yield "otsu", otsu
    except Exception:
        pass
    try:
        yield "adaptive", cv2.adaptiveThreshold(
            img_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 5)
    except Exception:
        pass
    try:
        blur = cv2.GaussianBlur(img_gray, (0, 0), 3)
        sharp = cv2.addWeighted(img_gray, 1.5, blur, -0.5, 0)
        yield "sharpen", sharp
    except Exception:
        pass


def _qr_rotations(img):
    h, w = img.shape[:2]
    yield 0, img
    yield 90, cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    yield 180, cv2.rotate(img, cv2.ROTATE_180)
    yield 270, cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    center = (w // 2, h // 2)
    for angle in (-15, -10, -5, 5, 10, 15):
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        yield angle, cv2.warpAffine(img, M, (w, h), borderValue=255)


def _try_pyzbar(img_gray):
    try:
        from pyzbar.pyzbar import decode as zbar_decode
    except Exception:
        return []
    try:
        results = zbar_decode(img_gray)
        out = []
        for r in results:
            try:
                txt = r.data.decode("utf-8", errors="ignore")
            except Exception:
                continue
            if txt and len(txt) > 3:
                try:
                    area = r.rect.width * r.rect.height
                except Exception:
                    area = 0.0
                out.append((txt, area))
        return out
    except Exception:
        return []


def _quad_is_qr_shaped(pts, img_shape):
    try:
        pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
        if len(pts) != 4:
            return False
        if not cv2.isContourConvex(pts.astype(np.int32).reshape(-1, 1, 2)):
            return False
        sides = [np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(4)]
        if min(sides) < 8:
            return False
        if max(sides) / max(min(sides), 1e-6) > 2.5:
            return False
        area = cv2.contourArea(pts.astype(np.float32))
        img_area = img_shape[0] * img_shape[1]
        frac = area / max(img_area, 1)
        if frac < 0.0005 or frac > 0.98:
            return False
        return True
    except Exception:
        return False


def qr_presence_check(img_gray):
    """Detect QR finder/quad structure across contrast-enhanced, scaled, and rotated variants."""
    qd = cv2.QRCodeDetector()
    h, w = img_gray.shape[:2]
    scale = 2.0 if max(h, w) < 800 else 1.0
    base = (
        cv2.resize(img_gray, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        if scale != 1.0 else img_gray
    )

    for _, variant in _qr_preprocess_variants(base):
        if _try_pyzbar(variant):
            return True
        for _, rotated in _qr_rotations(variant):
            try:
                found, points = qd.detect(rotated)
                if found and points is not None:
                    for pts in np.asarray(points).reshape(-1, 4, 2):
                        if _quad_is_qr_shaped(pts, rotated.shape):
                            return True
                found_multi, points_multi = qd.detectMulti(rotated)
                if found_multi and points_multi is not None:
                    for pts in np.asarray(points_multi).reshape(-1, 4, 2):
                        if _quad_is_qr_shaped(pts, rotated.shape):
                            return True
            except Exception:
                pass
    return False


def decode_qr(img_gray):
    h, w = img_gray.shape[:2]
    qd = cv2.QRCodeDetector()
    candidates = []

    for _, variant in _qr_preprocess_variants(img_gray):
        for txt, area in _try_pyzbar(variant):
            candidates.append((txt, area))
        if candidates:
            break

    if not candidates:
        scale = 2.0 if max(h, w) < 800 else (1.5 if max(h, w) < 1400 else 1.0)
        base = cv2.resize(img_gray, (0, 0), fx=scale, fy=scale,
                          interpolation=cv2.INTER_CUBIC) if scale != 1.0 else img_gray

        for _, variant in _qr_preprocess_variants(base):
            for angle, rotated in _qr_rotations(variant):
                try:
                    ok, decoded_texts, points, _ = qd.detectAndDecodeMulti(rotated)
                except Exception:
                    ok, decoded_texts, points = False, [], None
                if ok and decoded_texts:
                    for idx, txt in enumerate(decoded_texts):
                        if txt and len(txt) > 3:
                            area = 0.0
                            if points is not None and idx < len(points):
                                pts = points[idx]
                                area = float(cv2.contourArea(pts.astype(np.float32)))
                            candidates.append((txt, area))
                if candidates:
                    break
            if candidates:
                break

    if not candidates:
        for fn in [
            lambda g: qd.detectAndDecode(g),
            lambda g: qd.detectAndDecode(
                cv2.resize(g, (0, 0), fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            ) if min(g.shape) < 200 else ("", None, None),
            lambda g: qd.detectAndDecode(
                cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY, 11, 2)
            ),
        ]:
            try:
                d, _, _ = fn(img_gray)
                if d and len(d) > 3:
                    candidates.append((d, 0.0))
            except Exception:
                pass

    if not candidates:
        return None

    best_txt = max(candidates, key=lambda c: c[1])[0]
    return clean_url(best_txt)


# ════════════════════════════════════════════════════════════════════════════
#  PIPELINE APPLIERS  (Website QR & Website URL models)
# ════════════════════════════════════════════════════════════════════════════

def _qr_stack_url_tokens(decoded_url, meta):
    import zlib
    s = str(decoded_url or "").strip().lower()[:int(meta.get("url_maxlen", 200))]
    if not s: return np.array([[1]], dtype=np.int32)
    sizes = meta.get("url_ngram", {}).get("sizes", [2, 3, 4, 5])
    buckets = int(meta.get("url_ngram", {}).get("buckets", 65536))
    ids = []
    for n in sizes:
        for i in range(max(0, len(s) - n + 1)):
            gram = s[i:i + n]
            ids.append((zlib.crc32(gram.encode("utf-8")) % buckets) + 2)
    max_tokens = int(meta.get("url_ngram", {}).get("tokens", 800))
    ids = ids[:max_tokens]; ids += [0] * (max_tokens - len(ids))
    return np.asarray([ids], dtype=np.int32)


def _stack_probability(model, X):
    p = model.predict_proba(X)
    return np.asarray(p)[:, 1].astype(float)


def _logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p)).reshape(-1, 1)


def _qr_stack_predict(img_gray, decoded_url, models):
    meta = models["qr_meta"]
    X_url = extract_url_feat(decoded_url or "", vnum=10)
    X_pix = extract_pix_feat(img_gray)
    X = np.hstack([X_url, X_pix]).astype(np.float64).reshape(1, -1)
    dim = int(meta.get("real_dim", 178)); X = X[:, :dim] if X.shape[1] >= dim else np.hstack([X, np.zeros((1, dim - X.shape[1]))])
    mlp = _stack_probability(models["qr_stack_ml_0"], X)
    tokens = _qr_stack_url_tokens(decoded_url, meta)
    folds = models["qr_stack_dl_url_text_model"]
    probs = []
    for fm in folds: probs.append(fm.predict(tokens, verbose=0))
    dl_p = float(np.mean(np.asarray(probs), axis=0)[0, 1])
    member_logits = np.hstack([_logit(mlp, meta.get("logit_eps", 1e-6)), _logit([dl_p], meta.get("logit_eps", 1e-6))])
    final = np.hstack([X, member_logits]) if meta.get("stack_include_engineered", True) else member_logits
    if final.shape[1] != int(meta.get("head_input_dim", final.shape[1])):
        raise ValueError(f"QR stack head input width mismatch: {final.shape[1]}")
    return do_predict(models["qr_model"], final)


def run_qr_model(img_gray, decoded_url, models):
    return _qr_stack_predict(img_gray, decoded_url, models)


PHISHING_FEATURE_NAMES = [
    'length_url', 'length_hostname', 'ip', 'nb_dots', 'nb_hyphens', 'nb_at', 'nb_qm', 'nb_and',
    'nb_eq', 'nb_underscore', 'nb_tilde', 'nb_percent', 'nb_slash', 'nb_star', 'nb_colon', 'nb_comma',
    'nb_semicolumn', 'nb_dollar', 'nb_space', 'nb_www', 'nb_com', 'nb_dslash', 'http_in_path',
    'https_token', 'ratio_digits_url', 'ratio_digits_host', 'punycode', 'port', 'tld_in_path',
    'tld_in_subdomain', 'abnormal_subdomain', 'nb_subdomains', 'prefix_suffix', 'random_domain',
    'shortening_service', 'path_extension', 'length_words_raw', 'char_repeat', 'shortest_words_raw',
    'shortest_word_host', 'shortest_word_path', 'longest_words_raw', 'longest_word_host',
    'longest_word_path', 'avg_words_raw', 'avg_word_host', 'avg_word_path', 'phish_hints',
    'domain_in_brand', 'brand_in_subdomain', 'brand_in_path', 'suspecious_tld'
]


def build_phishing_features_v2(url_str):
    url = strip_tracking_params(url_str.strip()); low = url.lower()
    try:
        p  = urlparse(url if "://" in url else "http://" + url)
        dm = (p.netloc or "").split(":")[0]; pa = p.path or ""; qu = p.query or ""
    except Exception:
        dm = ""; pa = ""; qu = ""
    sd = dm.split(".") if dm else [""]
    all_words  = [w for w in re.split(r'[./\-_?=&:#@%]', url) if w]
    host_words = [w for w in re.split(r'[.\-]', dm) if w]
    path_words = [w for w in re.split(r'[/\-_.]', pa) if w]
    def _avg(lst): return float(np.mean([len(w) for w in lst])) if lst else 0.0
    def _min(lst): return min(len(w) for w in lst) if lst else 0
    def _max(lst): return max(len(w) for w in lst) if lst else 0
    susp_tld = {".xyz",".tk",".ml",".ga",".cf",".gq",".pw",".cc",".ws",
                ".biz",".click",".link",".download",".top",".work",".loan",
                ".win",".racing",".party"}
    short_svcs = ["bit.ly","goo.gl","tinyurl","t.co","ow.ly","is.gd",
                  "buff.ly","adf.ly","bit.do","mcaf.ee","su.pr"]
    tld_str = ("." + sd[-1]) if len(sd) > 1 else ""
    brand_kw = ["hdfc","icici","sbi","axis","paytm","phonepe","gpay","boi",
                "pnb","kotak","yesbank","federal","rbl"]

    f = {
        "length_url": len(url), "length_hostname": len(dm),
        "ip": int(bool(re.search(r'\d+\.\d+\.\d+\.\d+', dm))),
        "nb_dots": url.count("."), "nb_hyphens": url.count("-"),
        "nb_at": url.count("@"), "nb_qm": url.count("?"),
        "nb_and": url.count("&"), "nb_or": url.count("|"),
        "nb_eq": url.count("="), "nb_underscore": url.count("_"),
        "nb_tilde": url.count("~"), "nb_percent": url.count("%"),
        "nb_slash": url.count("/"), "nb_star": url.count("*"),
        "nb_colon": url.count(":"), "nb_comma": url.count(","),
        "nb_semicolumn": url.count(";"), "nb_dollar": url.count("$"),
        "nb_space": url.count(" "), "nb_www": int("www." in dm),
        "nb_com": url.count(".com"), "nb_dslash": int(url.count("//") > 1),
        "http_in_path": int("http" in pa.lower()),
        "https_token": int(low.startswith("https")),
        "ratio_digits_url": sum(c.isdigit() for c in url) / max(len(url), 1),
        "ratio_digits_host": sum(c.isdigit() for c in dm) / max(len(dm), 1),
        "punycode": int("xn--" in dm),
        "port": int(bool(re.search(r':\d+', p.netloc or ""))),
        "tld_in_path": int(any(t in pa for t in [".com",".net",".org",".info",".ru",".br"])),
        "tld_in_subdomain": int(any(t.strip(".") in s for s in sd[:-2] for t in [".com",".net",".org"])),
        "abnormal_subdomain": int(len(sd) > 3 and not _domain_matches(dm, TRUSTED_PLATFORM_DOMAINS)),
        "nb_subdomains": max(0, len(sd) - 2), "prefix_suffix": int("-" in dm),
        "random_domain": 0,
        "shortening_service": int(any(s in low for s in short_svcs)),
        "path_extension": int(any(low.endswith(e) for e in [".php",".asp",".aspx",".exe",".js",".cgi"])),
        "length_words_raw": len(all_words),
        "char_repeat": max((url.count(c) for c in set(url)), default=0),
        "shortest_words_raw": _min(all_words), "shortest_word_host": _min(host_words),
        "shortest_word_path": _min(path_words), "longest_words_raw": _max(all_words),
        "longest_word_host": _max(host_words), "longest_word_path": _max(path_words),
        "avg_words_raw": _avg(all_words), "avg_word_host": _avg(host_words),
        "avg_word_path": _avg(path_words),
        "phish_hints": sum(1 for k in ["login","secure","account","banking",
            "confirm","update","free","lucky","service","webscr","verify",
            "paypal","ebay","password","credential","alert","suspended",
            "recover","unusual"] if k in low),
        "domain_in_brand": int(any(b in dm for b in brand_kw)),
        "brand_in_subdomain": int(len(sd) > 2 and any(b in sd[0] for b in brand_kw)),
        "brand_in_path": int(any(b in pa for b in brand_kw)),
        "suspecious_tld": int(tld_str in susp_tld),
    }
    return np.array([f[k] for k in PHISHING_FEATURE_NAMES], dtype=np.float64).reshape(1, -1)


def run_url_model(url_str, models):
    """Infer using the project's 52-feature ML + char-CNN fold-bagged stack."""
    meta = models["url_meta"]
    X_raw = build_phishing_features_v2(url_str).astype(np.float64)
    names = meta.get("feature_names", [])
    if X_raw.shape[1] != len(names):
        raise ValueError(f"URL feature schema mismatch: extracted {X_raw.shape[1]}, expected {len(names)}")
    mlp = _stack_probability(models["url_stack_ml_0"], X_raw)
    char2idx = meta["char2idx"]; maxlen = int(meta["maxlen"])
    stxt = str(url_str or "").strip().lower()[:maxlen]
    ids = [char2idx.get(ch, len(char2idx) + 1) for ch in stxt]
    ids += [0] * (maxlen - len(ids))
    seq = np.asarray([ids], dtype=np.int32)
    folds = models["url_stack_dl_char_textcnn"]
    probs = [fm.predict(seq, verbose=0) for fm in folds]
    dl_p = float(np.mean(np.asarray(probs), axis=0)[0, 1])
    eps = meta.get("logit_eps", 1e-6)
    logits = np.hstack([_logit(mlp, eps), _logit([dl_p], eps)])
    final = np.hstack([X_raw, logits]) if meta.get("stack_include_engineered", True) else logits
    if final.shape[1] != int(meta.get("head_input_dim", final.shape[1])):
        raise ValueError(f"URL stack head input width mismatch: {final.shape[1]}")
    return do_predict(models["url_model"], final)


# ════════════════════════════════════════════════════════════════════════════
#  PREDICTION
# ════════════════════════════════════════════════════════════════════════════
def do_predict(model, X):
    try:
        from tensorflow import keras as tfk
        if isinstance(model, tfk.Model):
            X_in = ([np.asarray(a, dtype=np.float32) for a in X]
                    if isinstance(X, (list, tuple)) else X.astype(np.float32))
            probs = model.predict(X_in, verbose=0)
            cls = int(np.argmax(probs, axis=1)[0])
            safe_p = float(probs[0][0]) * 100 if probs.shape[1] >= 2 else (100.0 if cls == 0 else 0.0)
            return cls, round(safe_p, 2), round(100.0 - safe_p, 2)
    except ImportError:
        pass

    try:
        cls = int(model.predict(X)[0])
    except Exception as e:
        raise RuntimeError(f"model.predict() failed: {e}")

    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X)[0]
            if len(proba) >= 2:
                return cls, round(float(proba[0]) * 100, 2), round(float(proba[1]) * 100, 2)
        except Exception:
            pass

    unsafe_p = 100.0 if cls == 1 else 0.0
    return cls, round(100.0 - unsafe_p, 2), round(unsafe_p, 2)


# ════════════════════════════════════════════════════════════════════════════
#  CORE EVALUATION FUNCTIONS  (Decode-First Router: UPI -> trainupi | URL -> Web Models)
# ════════════════════════════════════════════════════════════════════════════

def eval_qr(img_bytes, models):
    """
    Decode QR first -> Route strictly by payload type:
      - UPI / BharatQR -> ONLY trainupi model (QR & URL models completely skipped)
      - Non-UPI (Web)  -> Stage 1 QR Hybrid Model -> Stage 2 URL Phishing Model
    """
    res = {
        "mode": "qr", "payload_type": "unknown", "decoded_url": None, "qr_present": None,
        "s1_cls": None, "s1_safe": None, "s1_unsafe": None,
        "s2_cls": None, "s2_safe": None, "s2_unsafe": None,
        "s2_label": "SKIPPED", "verdict": None, "reason": "",
        "verify_with_payee": False, "verify_message": "",
        "payee_vpa": "", "payee_name": "", "payee_amount": "",
        "timing": {},
    }

    t0 = time.time()
    arr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Cannot decode image — unsupported format.")
    res["timing"]["img_load"] = round(time.time() - t0, 3)

    t0 = time.time()
    qr_present = qr_presence_check(img)
    res["qr_present"] = qr_present
    res["timing"]["qr_presence"] = round(time.time() - t0, 3)

    if not qr_present:
        res["verdict"] = "NOT A QR CODE"
        res["reason"] = ("No QR-code structure was detected in this image — "
                         "it doesn't look like a QR code was ever present, "
                         "so no safety verdict applies. Upload a photo or "
                         "screenshot that actually contains a QR code.")
        return res

    t0 = time.time()
    payload = decode_qr(img)
    res["decoded_url"] = payload
    res["timing"]["qr_decode"] = round(time.time() - t0, 3)

    # ── STEP 1: Route decoded payload BEFORE running QR or URL models ──────
    if payload:
        routed = route_payload(payload)
        kind = routed["kind"]
        res["payload_type"] = kind

        # UPI / BharatQR -> ONLY trainupi model (QR & URL models bypassed)
        if kind in ("upi", "emv"):
            upi_res = eval_upi(payload, models, routed=routed)
            res.update(
                s1_cls=None,
                s1_safe=None,
                s1_unsafe=None,
                s2_cls=upi_res["s2_cls"],
                s2_safe=upi_res["s2_safe"],
                s2_unsafe=upi_res["s2_unsafe"],
                s2_label=upi_res["s2_label"],
                verdict=upi_res["verdict"],
                reason=upi_res["reason"],
                verify_with_payee=True,
                verify_message=VERIFY_PAYEE_NOTICE,
                payee_vpa=upi_res["payee_vpa"],
                payee_name=upi_res["payee_name"],
                payee_amount=upi_res["payee_amount"],
            )
            res["timing"]["stage2"] = upi_res["timing"].get("stage2", 0.0)
            return res

        # Non-URL / Non-UPI QR (Wi-Fi, vCard, plain text, risky schemes)
        if kind == "other":
            sub = routed.get("subtype", "text")
            if sub in RISKY_SCHEMES:
                res.update(s2_cls=1, s2_safe=0.0, s2_unsafe=100.0, s2_label="RISKY SCHEME")
                res["verdict"] = "UNSAFE (QR)"
                res["reason"] = f"QR contains a risky executable scheme (`{sub}:`) rather than a safe URL or UPI link."
            else:
                res.update(s2_cls=0, s2_safe=100.0, s2_unsafe=0.0, s2_label=f"NON-URL ({sub})")
                res["verdict"] = "SAFE"
                res["reason"] = f"QR contains non-URL data (`{sub}`), not a website link or UPI payment."
            return res

    # ── STEP 2: Non-UPI (Website URL or undecodable QR) -> QR & URL models ──
    t0 = time.time()
    cls1, safe1, unsafe1 = run_qr_model(img, payload, models)
    res.update(s1_cls=cls1, s1_safe=round(safe1, 1), s1_unsafe=round(unsafe1, 1))
    res["timing"]["stage1"] = round(time.time() - t0, 3)

    if cls1 == 1:
        res["verdict"] = "UNSAFE (QR)"
        res["reason"] = "The QR code image was classified as **MALICIOUS** by the QR hybrid model. Payload analysis was **skipped**."
        return res

    if not payload:
        res["s2_label"] = "UNVERIFIABLE"
        res["verdict"] = "UNSAFE (QR)"
        res["reason"] = ("A QR code was detected and its visual pattern looks safe, "
                         "but the embedded payload **could not be decoded** even after "
                         "multiple enhancement attempts (contrast, rotation, "
                         "multi-scale). Flagging UNSAFE out of caution — try a "
                         "clearer, more square-on photo.")
        return res

    target_url = routed.get("url") or payload
    rverdict, rreason = rule_based_verdict(target_url)
    if rverdict == "safe":
        res.update(s2_cls=0, s2_safe=100.0, s2_unsafe=0.0, s2_label="SAFE (rule)")
        res["verdict"] = "SAFE"
        res["reason"] = f"Both the QR code image and embedded URL appear **safe** ✅. {rreason}"
        return res

    t0 = time.time()
    cls2, safe2, unsafe2 = run_url_model(target_url, models)
    res.update(s2_cls=cls2, s2_safe=round(safe2, 1), s2_unsafe=round(unsafe2, 1),
               s2_label="PHISHING" if cls2 == 1 else "SAFE")
    res["timing"]["stage2"] = round(time.time() - t0, 3)

    if cls2 == 1:
        res["verdict"] = "UNSAFE (PHISHING URL)"
        res["reason"] = ("QR image looks safe ✅, but the embedded URL is a **PHISHING URL** "
                         "per the URL model. Rule-based checks (known-domain/trusted-"
                         "platform) found no safe pattern to override this — treat with caution.")
    else:
        res["verdict"] = "SAFE"
        res["reason"] = "Both the QR code image and embedded URL appear **safe** ✅."
    return res


def eval_url(url_str, models):
    routed = route_payload(url_str)
    kind = routed["kind"]

    # ── If input is a UPI link or BharatQR string -> use trainupi model ONLY ──
    if kind in ("upi", "emv"):
        return eval_upi(url_str, models, routed=routed)

    # ── Otherwise run the Website URL phishing pipeline ───────────────────
    res = {
        "mode": "url", "payload_type": kind, "decoded_url": url_str,
        "s2_cls": None, "s2_safe": None, "s2_unsafe": None,
        "s2_label": None, "verdict": None, "reason": "",
        "verify_with_payee": False, "verify_message": "",
        "payee_vpa": "", "payee_name": "", "payee_amount": "",
        "timing": {},
    }

    rverdict, rreason = rule_based_verdict(url_str)
    if rverdict == "safe":
        res.update(s2_cls=0, s2_safe=100.0, s2_unsafe=0.0, s2_label="SAFE (rule)")
        res["verdict"] = "SAFE"
        res["reason"] = f"This URL appears to be a **legitimate URL** ✅. {rreason}"
        return res

    t0 = time.time()
    cls2, safe2, unsafe2 = run_url_model(url_str, models)
    res.update(s2_cls=cls2, s2_safe=round(safe2, 1), s2_unsafe=round(unsafe2, 1),
               s2_label="PHISHING" if cls2 == 1 else "SAFE")
    res["timing"]["stage2"] = round(time.time() - t0, 3)

    if cls2 == 1:
        res["verdict"] = "UNSAFE (PHISHING URL)"
        res["reason"] = ("This URL was classified as a **PHISHING URL** by the URL hybrid "
                         "model. Rule-based checks (known-domain/trusted-platform) found "
                         "no safe pattern to override this — treat with caution.")
    else:
        res["verdict"] = "SAFE"
        res["reason"] = "This URL appears to be a **legitimate URL** ✅."
    return res


# ════════════════════════════════════════════════════════════════════════════
#  UI HELPERS
# ════════════════════════════════════════════════════════════════════════════
def _pill(text, color="blue"):
    st.markdown(f'<span class="stage-pill sp-{color}">{text}</span>',
                unsafe_allow_html=True)


def _step(icon, text, status="grey"):
    st.markdown(
        f'<div class="steprow"><span class="step-ico">{icon}</span>'
        f'<span class="step-txt c-{status}">{text}</span></div>',
        unsafe_allow_html=True)


def _conf_bar(label, pct, is_safe):
    color = "#00e87a" if is_safe else "#ff3a5c"
    fill_cls = "conf-fill-safe" if is_safe else "conf-fill-unsafe"
    st.markdown(
        f'<div class="conf-wrap">'
        f'<div class="conf-label"><span>{label}</span>'
        f'<span style="color:{color};font-weight:700;">{pct:.1f}%</span></div>'
        f'<div class="conf-track">'
        f'<div class="{fill_cls}" style="width:{min(pct,100):.1f}%"></div>'
        f'</div></div>', unsafe_allow_html=True)


def _score_grid(safe_pct, unsafe_pct):
    dom = "SAFE" if safe_pct >= unsafe_pct else "UNSAFE"
    dom_col = "#00e87a" if dom == "SAFE" else "#ff3a5c"
    st.markdown(
        f'<div class="score-grid">'
        f'<div class="score-tile"><div class="s-label">Safe Score</div>'
        f'<div class="s-val" style="color:#00e87a;">{safe_pct:.1f}%</div></div>'
        f'<div class="score-tile"><div class="s-label">Risk Score</div>'
        f'<div class="s-val" style="color:#ff3a5c;">{unsafe_pct:.1f}%</div></div>'
        f'<div class="score-tile"><div class="s-label">Verdict</div>'
        f'<div class="s-val" style="color:{dom_col};">{dom}</div></div>'
        f'</div>', unsafe_allow_html=True)


def _mrow(**kv):
    tiles = "".join(
        f'<div class="mtile"><div class="ml">{k}</div>'
        f'<div class="mv">{v}</div></div>'
        for k, v in kv.items())
    st.markdown(f'<div class="mrow">{tiles}</div>', unsafe_allow_html=True)


def render_verify_payee_box(res):
    if not res.get("verify_with_payee"):
        return
    vpa = res.get("payee_vpa") or "Not found"
    pn = res.get("payee_name") or "Not specified"
    am = res.get("payee_amount")
    amt_html = f" &nbsp;|&nbsp; <b>Amount:</b> ₹{am}" if am else ""
    st.markdown(
        f'<div class="payee-verify-box">'
        f'<div class="payee-verify-title">⚠️ Check With Payee Before Paying</div>'
        f'<div class="payee-verify-body">'
        f'<b>Payee Name:</b> {pn} &nbsp;|&nbsp; <b>UPI ID:</b> <code>{vpa}</code>{amt_html}<br>'
        f'{res.get("verify_message", VERIFY_PAYEE_NOTICE)}'
        f'</div></div>',
        unsafe_allow_html=True,
    )


def render_verdict_box(verdict, reason):
    if verdict == "SAFE":
        cls, icon = "verdict-safe", "✅"
    elif verdict == "NOT A QR CODE":
        cls, icon = "verdict-neutral", "ℹ️"
    else:
        cls, icon = "verdict-unsafe", "🚨"
    st.markdown(
        f'<div class="{cls}">'
        f'<span class="verdict-icon">{icon}</span>'
        f'<div class="verdict-title">{verdict}</div>'
        f'<div class="verdict-reason">{reason}</div>'
        f'</div>', unsafe_allow_html=True)


def render_sidebar(models, missing):
    with st.sidebar:
        st.markdown(
            '<div style="text-align:center;padding:1.4rem 0 .8rem;">'
            '<div style="font-size:3rem;animation:shieldFloat 4s ease-in-out infinite;'
            'filter:drop-shadow(0 0 16px rgba(123,47,247,.7));">🛡️</div>'
            '<div style="font-weight:800;font-size:1.05rem;color:#d0c8ff;margin-top:.4rem;">'
            'Security Evaluator</div>'
            '<div style="font-size:.7rem;color:#444466;margin-top:.2rem;letter-spacing:.1em;">'
            'AI-POWERED · TWO-STAGE + UPI</div></div>',
            unsafe_allow_html=True)

        st.divider()
        st.markdown("**🧠 Model Status**")

        qr_tier = models.get("qr_tier")
        url_tier = models.get("url_tier")

        status_labels = {
            "qr_meta"   : ("QR Deployment Meta",   "⚙️"),
            "qr_model"  : ("QR Model (pkl)",        "📊"),
            "qr_dl"     : ("QR DL Backbone",        "🧬"),
            "url_meta"  : ("URL Deployment Meta",   "⚙️"),
            "url_model" : ("URL Model (pkl)",       "🎯"),
            "url_dl"    : ("URL DL Backbone",       "🧬"),
            "upi_bundle": ("UPI Risk Model (pkl)",  "💳"),
        }
        needed = {
            "qr_meta": True, "url_meta": True, "upi_bundle": True,
            "qr_model": qr_tier in ("ml", "hybrid", "hybrid_stack"),
            "qr_dl": qr_tier in ("dl", "hybrid", "hybrid_stack"),
            "url_model": url_tier in ("ml", "hybrid", "hybrid_stack"),
            "url_dl": url_tier in ("dl", "hybrid", "hybrid_stack"),
        }
        for k, (label, ico) in status_labels.items():
            if not needed.get(k, True):
                st.caption(f"{ico}  {label} — not used by this deployment")
                continue
            if k in models:
                st.success(f"{ico}  {label}")
            else:
                st.error(f"{ico}  {label}")

        st.divider()
        if qr_tier:
            qm = models.get("qr_meta", {})
            st.caption(f"QR tier: **{qr_tier.upper()}** — {qm.get('model_name','?')} "
                       f"({qm.get('test_accuracy', 0)*100:.1f}% test acc)")
        if url_tier:
            um = models.get("url_meta", {})
            st.caption(f"URL tier: **{url_tier.upper()}** — {um.get('model_name','?')} "
                       f"({um.get('test_accuracy', 0)*100:.1f}% test acc)")
        if "upi_bundle" in models:
            ub = models["upi_bundle"]
            st.caption(f"UPI model: **{ub.get('default', 'LR')}** — {len(ub.get('features', []))} UPI features")

        st.divider()
        st.markdown("""
<div style="font-size:.78rem;color:#555577;line-height:2;">
<b style="color:#9090cc;">📷 QR Pipeline</b><br>
① Decode QR payload first<br>
② If UPI/BharatQR → trainupi Model Only<br>
③ If Website QR → QR Hybrid + URL Hybrid<br><br>
<b style="color:#9090cc;">🔗 URL / Payment Link</b><br>
① UPI / BharatQR → trainupi Model Only<br>
② Website URL → Phishing Hybrid Stack
</div>""", unsafe_allow_html=True)

        st.divider()
        st.markdown(
            '<div style="text-align:center;font-size:.65rem;color:#333355;">'
            '🔐 All processing is local<br>No data leaves your machine</div>',
            unsafe_allow_html=True)

    return all_loaded(models)


# ════════════════════════════════════════════════════════════════════════════
#  RESULT RENDERERS
# ════════════════════════════════════════════════════════════════════════════

def render_qr_result(res, img_pil):
    is_upi = res.get("payload_type") in ("upi", "emv")
    col_img, col_info = st.columns([1, 2], gap="large")

    with col_img:
        st.markdown('<div class="gcard">', unsafe_allow_html=True)
        st.markdown('<div class="gcard-title">📷 Uploaded QR Code</div>',
                    unsafe_allow_html=True)
        st.image(img_pil, width="stretch")
        url = res["decoded_url"]
        disp = (url[:72] + "…" if len(url) > 72 else url) if url else "⚠ Payload not decoded"
        st.markdown(f'<div class="url-chip">🔗 {disp}</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        t = res["timing"]
        total = sum(v for v in t.values() if isinstance(v, float))
        if is_upi:
            badge_col = "green" if res["s2_cls"] == 0 else "red"
            badge_ico = "💳"
            badge_title = "Route"
            badge_val = "UPI Only"
        elif res["s1_cls"] is None:
            badge_col = "blue"
            badge_ico = "ℹ️"
            badge_title = "QR Stage"
            badge_val = "Not QR"
        else:
            badge_col = "green" if res["s1_cls"] == 0 else "red"
            badge_ico = "✅" if res["s1_cls"] == 0 else "🚫"
            badge_title = "QR Stage"
            badge_val = "Clean" if res["s1_cls"] == 0 else "Flagged"

        st.markdown(
            f'<div class="info-cards">'
            f'<div class="info-card blue"><div class="ic-icon">⏱</div>'
            f'<div class="ic-title">Total Time</div>'
            f'<div class="ic-val">{total:.2f}s</div></div>'
            f'<div class="info-card {badge_col}">'
            f'<div class="ic-icon">{badge_ico}</div>'
            f'<div class="ic-title">{badge_title}</div>'
            f'<div class="ic-val">{badge_val}</div></div>'
            f'</div>',
            unsafe_allow_html=True)

    with col_info:
        render_verdict_box(res["verdict"], res["reason"])
        render_verify_payee_box(res)
        st.markdown("")

        t = res["timing"]
        s1t = f"{t.get('stage1', 0):.2f}s" if not is_upi else "Bypassed"
        s2t = (f"{t.get('stage2', 0):.2f}s"
               if res["s2_label"] not in ("SKIPPED", "UNVERIFIABLE") else "—")
        _mrow(**{"Img Load" : f"{t.get('img_load', 0):.2f}s",
                 "QR Decode": f"{t.get('qr_decode', 0):.2f}s",
                 "QR Model" : s1t,
                 "UPI / URL": s2t})
        st.markdown("")

        # If UPI QR: show ONLY the trainupi Risk Analysis card (QR & URL models bypassed)
        if is_upi:
            s2_ok = res["s2_cls"] == 0
            st.markdown('<div class="gcard">', unsafe_allow_html=True)
            _pill("⬡ UPI Payment Risk Analysis (trainupi Model Only)", "green" if s2_ok else "red")
            _step("💳", f"Decoded UPI Payload: <code>{(res['decoded_url'] or '')[:64]}</code>", "done")
            _step("⏭", "QR Hybrid Model &amp; Website URL Model bypassed (UPI route active)", "done")
            _step("📊", "43-dim UPI features (VPA handle, brand mismatch, lure/urgency, amount, URL, collect/mandate)", "done")
            _step("🤖", f"UPI Risk Model → "
                  f"<b style='color:{'#00e87a' if s2_ok else '#ff3a5c'};'>"
                  f"{'✅ SAFE' if s2_ok else '🚨 PHISHING'}</b>",
                  "done" if s2_ok else "fail")
            _step("⚠️", f"<b>{VERIFY_PAYEE_NOTICE}</b>", "warn")
            _conf_bar("Safe probability", res["s2_safe"], True)
            _conf_bar("Phishing probability", res["s2_unsafe"], False)
            _score_grid(res["s2_safe"], res["s2_unsafe"])
            st.markdown('</div>', unsafe_allow_html=True)
            return

        # Non-UPI QR: show Stage 1 (QR Model) + Stage 2 (URL Model)
        if res["s1_cls"] is not None:
            s1_ok = res["s1_cls"] == 0
            st.markdown('<div class="gcard">', unsafe_allow_html=True)
            _pill("⬡ Stage 1 — QR Image Analysis", "blue")
            _step("📐", "URL feats (50-dim) + Pixel stats (128-dim) = <b>178-dim</b> real features", "done")
            _step("🧠", "Pad signals → scaler_model → DL backbone → embedding", "done")
            _step("⚡", "scaler_raw → fuse [embedding ‖ raw_scaled] → QR hybrid head", "done")
            _step("🤖", f"QR Hybrid Model → "
                  f"<b style='color:{'#00e87a' if s1_ok else '#ff3a5c'};'>"
                  f"{'✅ SAFE' if s1_ok else '🚫 UNSAFE'}</b>",
                  "done" if s1_ok else "fail")
            _conf_bar("Safe probability", res["s1_safe"] or 0, True)
            _conf_bar("Unsafe probability", res["s1_unsafe"] or 0, False)
            _score_grid(res["s1_safe"] or 0, res["s1_unsafe"] or 0)
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="gcard">', unsafe_allow_html=True)
        s2 = res["s2_label"]
        if s2 == "SKIPPED":
            _pill("⬡ Stage 2 — URL Analysis", "grey")
            _step("⏭", "Skipped — QR flagged UNSAFE (short-circuit activated)", "grey")
        elif s2 == "UNVERIFIABLE":
            _pill("⬡ Stage 2 — URL Analysis", "red")
            _step("⚠️", "Payload could not be decoded — verification impossible", "fail")
        else:
            s2_ok = res["s2_cls"] == 0
            _pill("⬡ Stage 2 — URL Phishing Analysis", "green" if s2_ok else "red")
            _step("🔗", f"URL: <code>{(res['decoded_url'] or '')[:60]}</code>", "done")
            _step("🛡", "Rule-based pre-filter (known-bank/trusted-platform, "
                  "UGC-hosting &amp; open-redirect aware)", "done")
            _step("📉", "52-dim lexical feats → keep_idx → scaler → PCA → DL backbone", "done")
            _step("🤖", f"URL Phishing Model → "
                  f"<b style='color:{'#00e87a' if s2_ok else '#ff3a5c'};'>"
                  f"{'✅ SAFE' if s2_ok else '🎣 PHISHING'}</b>",
                  "done" if s2_ok else "fail")
            _conf_bar("Safe probability", res["s2_safe"], True)
            _conf_bar("Phishing probability", res["s2_unsafe"], False)
            _score_grid(res["s2_safe"], res["s2_unsafe"])
        st.markdown('</div>', unsafe_allow_html=True)


def render_url_result(res):
    render_verdict_box(res["verdict"], res["reason"])
    render_verify_payee_box(res)
    st.markdown("")

    t = res["timing"]
    s2_ok = res["s2_cls"] == 0
    is_upi = res.get("payload_type") in ("upi", "emv") or res.get("mode") == "upi"

    _mrow(**{"Analysis" : f"{t.get('stage2', 0):.2f}s",
             "Mode"     : "UPI Direct" if is_upi else "URL Direct",
             "Stage"    : "UPI Model" if is_upi else "Stage 2 Only",
             "Result"   : ("✅ Safe" if s2_ok else "🚨 Phishing")})
    st.markdown("")

    st.markdown('<div class="gcard">', unsafe_allow_html=True)
    if is_upi:
        _pill("⬡ UPI Payment Risk Analysis (trainupi Model Only)", "green" if s2_ok else "red")
        _step("💳", f"UPI Payload: <code>{(res['decoded_url'] or '')[:70]}</code>", "done")
        _step("🛡️", "Routed to dedicated trainupi model (website phishing model bypassed)", "done")
        _step("📊", "<b>43-dim</b> UPI structural & lexical feature extraction", "done")
        _step("🤖", f"UPI Risk Model → "
              f"<b style='color:{'#00e87a' if s2_ok else '#ff3a5c'};'>"
              f"{'✅ SAFE' if s2_ok else '🚨 PHISHING'}</b>",
              "done" if s2_ok else "fail")
        _step("⚠️", f"<b>{VERIFY_PAYEE_NOTICE}</b>", "warn")
        _conf_bar("Safe probability", res["s2_safe"], True)
        _conf_bar("Phishing probability", res["s2_unsafe"], False)
        _score_grid(res["s2_safe"], res["s2_unsafe"])
    else:
        _pill("⬡ Stage 2 — URL Phishing Analysis (Direct)", "green" if s2_ok else "red")
        _step("🔗", f"URL: <code>{(res['decoded_url'] or '')[:70]}</code>", "done")
        _step("🛡", "Rule-based pre-filter (known-bank/trusted-platform, "
              "UGC-hosting &amp; open-redirect aware)", "done")
        _step("📊", "<b>52-dim</b> lexical-only phishing feature extraction", "done")
        _step("📉", "keep_idx filter → StandardScaler → PCA projection", "done")
        _step("🧬", "DL backbone → embedding extraction", "done")
        _step("🤖", f"URL Phishing Hybrid Model → "
              f"<b style='color:{'#00e87a' if s2_ok else '#ff3a5c'};'>"
              f"{'✅ LEGITIMATE' if s2_ok else '🎣 PHISHING'}</b>",
              "done" if s2_ok else "fail")
        _conf_bar("Safe probability", res["s2_safe"], True)
        _conf_bar("Phishing probability", res["s2_unsafe"], False)
        _score_grid(res["s2_safe"], res["s2_unsafe"])
    st.markdown('</div>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
#  MAIN APP
# ════════════════════════════════════════════════════════════════════════════
def main():
    st.markdown("""
    <div class="hero-wrap">
      <span class="shield-icon">🛡️</span>
      <div class="hero-badge">✦ AI-Powered Security Scanner ✦</div>
      <h1 class="hero-title">QR &amp; URL Security Evaluator</h1>
      <p class="hero-sub">Decode-first routing · Dedicated UPI payment protection &amp; web phishing detection</p>
    </div>
    <hr class="glow-divider">
    """, unsafe_allow_html=True)

    with st.spinner("🔄 Initialising AI models…"):
        models, missing = load_models()

    ok = render_sidebar(models, missing)

    if not ok:
        st.markdown("""
        <div class="gcard" style="border-color:rgba(255,180,0,.3);background:rgba(40,30,0,.4);">
          <div style="text-align:center;padding:1rem 0 .5rem;">
            <span style="font-size:3rem;">⚠️</span>
            <h3 style="color:#ffc83d;margin:.5rem 0;">Some Model Files Are Missing</h3>
            <p style="color:#aaa07a;font-size:.88rem;">
              Run <code style="background:rgba(255,200,0,.1);padding:.1em .4em;border-radius:6px;">qr.py</code>,
              <code style="background:rgba(255,200,0,.1);padding:.1em .4em;border-radius:6px;">phishing.py</code>, and
              <code style="background:rgba(255,200,0,.1);padding:.1em .4em;border-radius:6px;">trainupi.py</code>
              first to generate all model artifacts, then restart this app.
            </p>
          </div>
          <div class="scan-line" style="margin-top:1rem;"></div>
        </div>
        """, unsafe_allow_html=True)
        with st.expander("📂 Missing / Failed Files"):
            for f in missing:
                st.code(f)
        st.stop()

    if "mode" not in st.session_state:
        st.session_state.mode = "qr"

    col_a, col_b = st.columns(2, gap="medium")
    with col_a:
        qr_active = st.session_state.mode == "qr"
        if st.button("📷  Scan QR Code", use_container_width=True,
                     type="primary" if qr_active else "secondary"):
            st.session_state.mode = "qr"; st.rerun()
    with col_b:
        url_active = st.session_state.mode == "url"
        if st.button("🔗  Analyse URL / UPI Link", use_container_width=True,
                     type="primary" if url_active else "secondary"):
            st.session_state.mode = "url"; st.rerun()

    mode_color = "#7b2ff7" if st.session_state.mode == "qr" else "#00aaff"
    mode_label = "QR Code Scanner" if st.session_state.mode == "qr" else "URL & UPI Link Analyser"
    st.markdown(
        f'<div style="height:3px;background:linear-gradient(90deg,{mode_color},transparent);'
        f'border-radius:999px;margin:.5rem 0 1.5rem;"></div>'
        f'<p style="font-size:.75rem;color:#555577;letter-spacing:.12em;text-transform:uppercase;'
        f'margin-bottom:1.5rem;">▶ Active Mode: {mode_label}</p>',
        unsafe_allow_html=True)

    # ── QR MODE ────────────────────────────────────────────────────────────
    if st.session_state.mode == "qr":
        st.markdown(
            '<div class="gcard">'
            '<div class="gcard-title">📷 Upload QR Code Image</div>',
            unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Drop a QR code or click to browse",
            type=["png", "jpg", "jpeg", "bmp", "webp"],
            label_visibility="collapsed")
        st.markdown('</div>', unsafe_allow_html=True)

        if uploaded:
            img_bytes = uploaded.read()
            img_pil = Image.open(uploaded).convert("RGB")
            st.markdown('<div class="scan-line"></div>', unsafe_allow_html=True)
            st.markdown("")
            bar = st.progress(0, text="🔍 Scanning & decoding QR code…")
            try:
                bar.progress(25, text="📐 Routing payload (UPI vs Website URL)…")
                result = eval_qr(img_bytes, models)
                bar.progress(80, text="🤖 Running AI model…")
                time.sleep(0.2)
                bar.progress(100, text="✅ Analysis complete!")
                time.sleep(0.3)
                bar.empty()
                st.markdown("---")
                render_qr_result(result, img_pil)
            except Exception as e:
                bar.empty()
                st.error(f"❌ Evaluation failed: {e}")
                with st.expander("🐛 Debug Traceback"):
                    import traceback; st.code(traceback.format_exc())
        else:
            st.markdown("""
            <div class="empty-state">
              <span class="empty-icon">📷</span>
              <div class="empty-title">Upload a QR Code to Scan</div>
              <div class="empty-sub">PNG · JPG · BMP · WebP · Supports Website QRs &amp; UPI / BharatQR</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class="info-cards">
              <div class="info-card blue">
                <div class="ic-icon">🔍</div>
                <div class="ic-title">QR Decode</div>
                <div class="ic-val">Decode First</div>
              </div>
              <div class="info-card green">
                <div class="ic-icon">💳</div>
                <div class="ic-title">UPI Model</div>
                <div class="ic-val">43-dim Risk</div>
              </div>
              <div class="info-card gold">
                <div class="ic-icon">🤖</div>
                <div class="ic-title">Web Pipeline</div>
                <div class="ic-val">2-Stage</div>
              </div>
              <div class="info-card red">
                <div class="ic-icon">🎯</div>
                <div class="ic-title">Detection</div>
                <div class="ic-val">Hybrid + UPI</div>
              </div>
            </div>
            """, unsafe_allow_html=True)

    # ── URL / UPI LINK MODE ────────────────────────────────────────────────
    else:
        st.markdown(
            '<div class="gcard">'
            '<div class="gcard-title">🔗 Enter Website URL or UPI Payment Link</div>',
            unsafe_allow_html=True)
        url_in = st.text_input(
            "Paste any URL or upi://pay?... link",
            placeholder="https://example.com/login  or  upi://pay?pa=merchant@okaxis&pn=Shop",
            label_visibility="collapsed")
        check_btn = st.button("🔍  Analyse Link", use_container_width=True, type="primary")
        st.markdown('</div>', unsafe_allow_html=True)

        if check_btn:
            raw = clean_url((url_in or "").strip())
            if not raw:
                st.warning("⚠️ Please enter a URL or UPI payment link to analyse.")
            else:
                st.markdown('<div class="scan-line"></div>', unsafe_allow_html=True)
                st.markdown("")
                bar = st.progress(0, text="🔍 Routing payload…")
                try:
                    bar.progress(30, text="📊 Extracting features…")
                    result = eval_url(raw, models)
                    bar.progress(70, text="🤖 Running AI model…")
                    time.sleep(0.15)
                    bar.progress(100, text="✅ Analysis complete!")
                    time.sleep(0.25)
                    bar.empty()
                    st.markdown("---")
                    render_url_result(result)
                except Exception as e:
                    bar.empty()
                    st.error(f"❌ Evaluation failed: {e}")
                    with st.expander("🐛 Debug Traceback"):
                        import traceback; st.code(traceback.format_exc())
        elif not url_in:
            st.markdown("""
            <div class="empty-state">
              <span class="empty-icon">🔗</span>
              <div class="empty-title">Paste a Website URL or UPI Link and Click Analyse</div>
              <div class="empty-sub">Routes UPI/BharatQR to the trainupi model &amp; websites to the Phishing model</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class="info-cards">
              <div class="info-card blue">
                <div class="ic-icon">📊</div>
                <div class="ic-title">Web URL Feats</div>
                <div class="ic-val">52-dim</div>
              </div>
              <div class="info-card green">
                <div class="ic-icon">💳</div>
                <div class="ic-title">UPI Feats</div>
                <div class="ic-val">43-dim</div>
              </div>
              <div class="info-card gold">
                <div class="ic-icon">🧬</div>
                <div class="ic-title">DL Backbone</div>
                <div class="ic-val">Keras</div>
              </div>
              <div class="info-card red">
                <div class="ic-icon">🎯</div>
                <div class="ic-title">Classifier</div>
                <div class="ic-val">Hybrid + UPI</div>
              </div>
            </div>
            """, unsafe_allow_html=True)


main()