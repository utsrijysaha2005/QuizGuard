"""QuishGuard AI Flask API for the hybrid-stack QR, URL phishing, and UPI risk models.

Place this file beside app.py, trainupi.py, and the deployment artifacts. Run with:
    python apin.py
"""
import re
import time
import traceback
import ipaddress

from flask import Flask, request, jsonify
from flask_cors import CORS

# Reuse the exact loading and evaluation functions from the updated Streamlit app.
from app import load_models, eval_qr, eval_url, VERIFY_PAYEE_NOTICE
from trainupi import route_payload

MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_URL_CHARS = 4096


def _normalize_url_input(value):
    """Turn a website name, URL, or UPI/BharatQR payment payload into normalized input.

    - UPI deep links (upi://...) and BharatQR payloads (000201...) are preserved
      as-is so eval_url() routes them exclusively to the trainupi risk model.
    - Website names and URLs are normalized to HTTP(S) URLs for the phishing model.
    """
    from urllib.parse import urlsplit

    raw = str(value or "").strip()
    if not raw:
        raise ValueError("Website name, URL, or UPI link is required")
    if len(raw) > MAX_URL_CHARS:
        raise ValueError(f"Input longer than {MAX_URL_CHARS} characters")
    # Rescue UPI / BharatQR payloads if an extension prepended http:// or https://
    raw = re.sub(r"(?i)^https?://(?=upi:|000201)", "", raw)
    raw = re.sub(r"(?i)^upi//", "upi://", raw)
    # Preserve UPI deep links and BharatQR/EMVCo payloads untouched
    routed = route_payload(raw)
    if routed["kind"] in ("upi", "emv"):
        return re.sub(r"\s+", "%20", raw)
    # Strip accidental spaces typed/pasted inside a web URL
    raw = re.sub(r"\s+", "", raw)

    # if any(ch in raw for ch in "\r\n\t") or " " in raw:
    #     raise ValueError("Enter one website name or URL without spaces")

    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw):
        raw = "https://" + raw

    if not raw.lower().startswith(("http://", "https://")):
        raise ValueError("Only HTTP, HTTPS, or UPI payloads are accepted")

    try:
        parsed = urlsplit(raw)
        hostname = parsed.hostname
        if not hostname:
            raise ValueError("URL must contain a hostname")
        try:
            ipaddress.ip_address(hostname)
        except ValueError:
            if hostname.lower() != "localhost" and "." not in hostname:
                raise ValueError("Enter a valid domain (e.g. google.com) or UPI payment link")
            if not re.fullmatch(
                r"(?=.{1,253}$)(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)*"
                r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", hostname
            ):
                raise ValueError("Invalid hostname")
        if parsed.port is not None and not (1 <= parsed.port <= 65535):
            raise ValueError("Invalid port")
    except ValueError as exc:
        raise ValueError(str(exc))

    return raw


def _plain(value):
    """Remove lightweight Markdown markup from user-facing explanations."""
    text = str(value or "")
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"\*(.*?)\*", r"\1", text)
    text = re.sub(r"`(.*?)`", r"\1", text)
    return text.strip()


# Load models once when the API starts. load_models() returns (models, missing).
models, missing = load_models()

flask_app = Flask(__name__)
flask_app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_BYTES
CORS(flask_app, origins=[
    r"^chrome-extension://[a-z]{32}$", r"^moz-extension://.+$",
    "http://localhost:3000", "http://127.0.0.1:3000",
    "http://localhost:5173", "http://127.0.0.1:5173",
])

print("\n========================================")
print("       QUISHGUARD AI API")
print("========================================")
print("QR model loaded :", bool(models.get("qr_meta") and models.get("qr_model")))
print("URL model loaded:", bool(models.get("url_meta") and models.get("url_model")))
print("UPI model loaded:", bool(models.get("upi_bundle")))
for item in missing:
    print("  WARNING", item)
print("========================================\n")


def _ready(domain):
    if domain == "qr":
        return bool(models.get("qr_meta") and models.get("qr_model") and
                    models.get("qr_stack_ml_0") and models.get("qr_stack_dl_url_text_model"))
    if domain == "upi":
        return bool(models.get("upi_bundle") and models["upi_bundle"].get("model"))
    return bool(models.get("url_meta") and models.get("url_model") and
                models.get("url_stack_ml_0") and models.get("url_stack_dl_char_textcnn"))


def _model_info():
    qrmeta, urlmeta = models.get("qr_meta", {}), models.get("url_meta", {})
    upibundle = models.get("upi_bundle") or {}
    return {
        "qr": None if not _ready("qr") else {
            "tier": qrmeta.get("tier"), "model_name": qrmeta.get("model_name"),
            "threshold": qrmeta.get("threshold", 0.5),
        },
        "url": None if not _ready("url") else {
            "tier": urlmeta.get("tier"), "model_name": urlmeta.get("model_name"),
        },
        "upi": None if not _ready("upi") else {
            "default": upibundle.get("default", "LR"),
            "threshold": upibundle.get("threshold", 0.5),
            "n_features": len(upibundle.get("features", [])),
        },
    }


@flask_app.route("/", methods=["GET"])
def home():
    return jsonify({"status": "online", "message": "QuishGuard AI API is running",
                    "endpoints": ["GET /health", "GET /models", "POST /predict/url", "POST /predict/qr"]})


@flask_app.route("/health", methods=["GET"])
def health():
    qr_ready, url_ready, upi_ready = _ready("qr"), _ready("url"), _ready("upi")
    all_ok = qr_ready and url_ready and upi_ready
    return jsonify({"status": "healthy" if all_ok else "degraded",
                    "qr_ready": qr_ready, "url_ready": url_ready, "upi_ready": upi_ready,
                    "missing": missing}), (200 if (qr_ready or url_ready or upi_ready) else 503)


@flask_app.route("/models", methods=["GET"])
def model_status():
    return jsonify({"success": True, "models": _model_info(), "missing": missing})


def _probability_pair(result):
    """Return a complete safe/phishing percentage pair that sums to 100."""
    safe = result.get("s2_safe")
    phishing = result.get("s2_unsafe")

    def valid_number(value):
        try:
            number = float(value)
            if number != number or number in (float("inf"), float("-inf")):
                return None
            return max(0.0, min(100.0, number))
        except (TypeError, ValueError):
            return None

    safe = valid_number(safe)
    phishing = valid_number(phishing)
    if safe is None and phishing is not None:
        safe = 100.0 - phishing
    elif phishing is None and safe is not None:
        phishing = 100.0 - safe
    elif safe is not None and phishing is not None:
        total = safe + phishing
        if total > 0:
            phishing = 100.0 - safe if abs(total - 100.0) <= 1.0 else phishing * 100.0 / total
            safe = 100.0 - phishing
    if safe is None or phishing is None:
        return None, None
    phishing = round(phishing, 1)
    safe = round(100.0 - phishing, 1)
    return safe, phishing


def _result_fields(result, original_url=None):
    timing = result.get("timing", {})
    label = result.get("s2_label")
    cls = result.get("s2_cls")
    risk = ("UNSAFE" if cls == 1 else "SAFE") if cls is not None else "UNREADABLE"
    safe_probability, phishing_probability = _probability_pair(result)
    verify_payee = bool(result.get("verify_with_payee"))
    return {
        "payload_type": result.get("payload_type", "url"),
        "decoded_url": result.get("decoded_url", original_url),
        "url_label": label,
        "decision_source": "model" if cls is not None and not str(label).endswith("(rule)") else "rule" if cls is not None else None,
        "safe_probability": safe_probability,
        "phishing_probability": phishing_probability,
        "safe_probability_percent": safe_probability,
        "phishing_probability_percent": phishing_probability,
        "verdict": result.get("verdict"),
        "reason": _plain(result.get("reason", "")),
        "verify_with_payee": verify_payee,
        "verify_message": result.get("verify_message", VERIFY_PAYEE_NOTICE) if verify_payee else "",
        "payee_vpa": result.get("payee_vpa", ""),
        "payee_name": result.get("payee_name", ""),
        "payee_amount": result.get("payee_amount", ""),
        "risk_level": risk,
        "timing": timing,
    }


@flask_app.route("/predict/url", methods=["POST"])
def predict_url():
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"success": False, "error": "JSON object required"}), 400
        raw_input = str(data.get("url", "")).strip()
        if not raw_input:
            return jsonify({"success": False, "error": "URL or UPI link is required"}), 400
        if len(raw_input) > MAX_URL_CHARS:
            return jsonify({"success": False, "error": f"URL longer than {MAX_URL_CHARS} characters"}), 413

        normalized = _normalize_url_input(raw_input)
        is_upi = route_payload(normalized)["kind"] in ("upi", "emv")

        if is_upi and not _ready("upi"):
            return jsonify({"success": False, "error": "UPI model is not loaded", "missing": missing}), 503
        if not is_upi and not _ready("url"):
            return jsonify({"success": False, "error": "URL model is not loaded", "missing": missing}), 503

        t0 = time.time()
        result = eval_url(normalized, models)
        fields = _result_fields(result, normalized)
        fields["analysis_time"] = fields["timing"].get("stage2", round(time.time() - t0, 3))
        return jsonify({
            "success": True,
            "mode": "upi" if is_upi else "url",
            "url": fields["decoded_url"],
            **fields,
        })
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"success": False, "error": f"Prediction failed: {type(exc).__name__}"}), 500


@flask_app.route("/predict/qr", methods=["POST"])
def predict_qr():
    try:
        if not (_ready("qr") or _ready("upi")):
            return jsonify({"success": False, "error": "QR/UPI models are not loaded", "missing": missing}), 503
        if "image" not in request.files:
            return jsonify({"success": False, "error": "No QR image received (field name: image)"}), 400
        image_file = request.files["image"]
        if not image_file.filename:
            return jsonify({"success": False, "error": "No image selected"}), 400
        img_bytes = image_file.read(MAX_IMAGE_BYTES + 1)
        if not img_bytes:
            return jsonify({"success": False, "error": "Image is empty"}), 400
        if len(img_bytes) > MAX_IMAGE_BYTES:
            return jsonify({"success": False, "error": "Image exceeds 8 MB upload limit"}), 413

        result = eval_qr(img_bytes, models)
        s1_cls, risk = result.get("s1_cls"), result.get("risk_level")
        is_upi = result.get("payload_type") in ("upi", "emv")

        if result.get("qr_present") is False:
            qr_label = "NOT_A_QR"
        elif is_upi:
            qr_label = "BYPASSED_UPI"
        elif s1_cls is None:
            qr_label = "UNKNOWN"
        else:
            qr_label = "MALICIOUS" if int(s1_cls) == 1 else "SAFE"

        fields = _result_fields(result)
        return jsonify({
            "success": True,
            "mode": "upi_qr" if is_upi else "qr",
            "payload_type": fields["payload_type"],
            "qr_present": result.get("qr_present"),
            "qr_label": qr_label,
            "qr_tier": None if is_upi else models.get("qr_tier"),
            "qr_safe_probability": result.get("s1_safe"),
            "qr_malicious_probability": result.get("s1_unsafe"),
            "url_label": fields["url_label"],
            "decision_source": fields["decision_source"],
            "safe_probability": fields["safe_probability"],
            "phishing_probability": fields["phishing_probability"],
            "verdict": fields["verdict"],
            "reason": fields["reason"],
            "verify_with_payee": fields["verify_with_payee"],
            "verify_message": fields["verify_message"],
            "payee_vpa": fields["payee_vpa"],
            "payee_name": fields["payee_name"],
            "payee_amount": fields["payee_amount"],
            "decoded_url": result.get("decoded_url"),
            "risk_level": risk,
            "timing": result.get("timing", {}),
        })
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception as exc:
        traceback.print_exc()
        return jsonify({"success": False, "error": f"QR prediction failed: {type(exc).__name__}"}), 500


@flask_app.errorhandler(413)
def too_large(_e):
    return jsonify({"success": False, "error": "Request exceeds the 8 MB upload limit"}), 413


if __name__ == "__main__":
    print("Starting Flask server on http://127.0.0.1:5000 (CTRL+C to stop)\n")
    flask_app.run(host="127.0.0.1", port=5000, debug=False, threaded=False)