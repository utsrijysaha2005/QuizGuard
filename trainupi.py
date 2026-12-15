#!/usr/bin/env python3
"""
trainupi.py  -  Unified UPI payload router, feature extractor, dataset generator,
                and risk model trainer/evaluator in ONE self-contained file.

    python trainupi.py                         # DEFAULT: train on synthetic data only, TEST on your real QRs
    python trainupi.py --real-in-training      # optional: also train on the real structures (5-fold cross-validated)
    python trainupi.py --csv path/to/golden_set.csv --seed 42 --runs 3 --out upi_model.pkl

Shared with app.py and apin.py via direct import:
    from trainupi import KNOWN_UPI_HANDLES, RISKY_SCHEMES, VPA_RE, FEATURES, extract, route_payload

Outputs: upi_model.pkl (logistic regression = default, random forest also saved), upi_dataset.csv, upi_eval_results.csv
"""
import argparse
import csv
import math
import os
import random
import re
import string
import sys
import types
from urllib.parse import parse_qsl, quote, unquote, urlencode

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ═══════════════════════════════════════════════════════════════════════════════
# PART 0 - SHARED ROUTER, EMV/BHARATQR PARSER & 43-FEATURE EXTRACTOR
# ═══════════════════════════════════════════════════════════════════════════════

VPA_RE = re.compile(r"^[A-Za-z0-9._\-]{2,64}@[A-Za-z0-9._\-]{2,32}$")
_URLISH_RE = re.compile(r"(?i)^(https?://|www\.)")
_BARE_DOMAIN_RE = re.compile(r"(?i)^[a-z0-9\-]+(\.[a-z0-9\-]+)*\.[a-z]{2,}(:\d+)?(/\S*)?$")
_SCHEME_RE = re.compile(r"^([A-Za-z][A-Za-z0-9+.\-]*):")

# QR actions that run code / open apps rather than show data.
RISKY_SCHEMES = {"javascript", "data", "file", "intent", "vbscript"}

KNOWN_UPI_HANDLES = {
    "okhdfcbank", "okicici", "oksbi", "okaxis", "ybl", "ibl", "axl", "axb", "paytm", "apl", "upi",
    "hdfcbank", "icici", "sbi", "axisbank", "boi", "cnrb", "pnb", "unionbankofindia", "idfcbank", "kotak",
    "yesbank", "federal", "indus", "rbl", "jio", "airtel", "freecharge", "mairtel", "okbizaxis", "yono",
    "bhim", "phonepe", "googlepay", "gpay", "amazonpay", "whatsapppay", "naviapp",
    "pty", "ptsbi", "ptyes", "pthdfc", "ptaxis", "iob", "indianbk", "mbk", "ikwik",
    "waicici", "wahdfcbank", "waaxis", "wasbi", "fbl",
}

BRAND_HANDLES = {
    "phonepe": {"ybl", "ibl", "axl"},
    "paytm": {"paytm", "ptsbi", "ptyes", "pthdfc", "ptaxis", "pty"},
    "google": {"okaxis", "okhdfcbank", "okicici", "oksbi"},
    "gpay": {"okaxis", "okhdfcbank", "okicici", "oksbi"},
    "amazon": {"apl", "yapl"},
    "flipkart": {"fkaxis"},
    "sbi": {"sbi", "oksbi"},
    "hdfc": {"hdfcbank", "okhdfcbank"},
    "icici": {"icici", "okicici", "ibl"},
    "axis": {"axisbank", "okaxis", "axl", "axb"},
    "kotak": {"kotak"},
    "pnb": {"pnb"},
    "irctc": set(),
    "npci": set(),
    "bhim": {"upi"},
}

LURE_WORDS = {"refund", "refunds", "cashback", "prize", "reward", "rewards", "lottery", "winner", "offer", "claim",
              "bonus", "gift", "voucher", "coupon", "free", "scratch", "lucky"}
URGENT_WORDS = {"urgent", "immediately", "blocked", "suspended", "suspend", "expire", "expires", "expiry", "final",
                "deactivate", "deactivated", "penalty", "kyc", "verify", "verification", "update", "limited"}
AUTH_WORDS = {"support", "helpdesk", "help", "care", "customer", "official", "team", "dept", "department", "desk",
              "service", "services", "agent", "executive"}
RISKY_MCC = {"6010", "6011", "6012", "6051", "6540", "4829", "7995", "7801", "7802"}

FEATURES = [
    "known_handle", "handle_dist", "handle_lookalike", "handle_len", "handle_confusable",
    "local_len", "local_digit_ratio", "local_has_sep", "local_scamword",
    "has_pn", "pn_len", "pn_words", "pn_has_digit", "pn_lure", "pn_urgent", "pn_auth", "pn_brand_hits", "brand_mismatch",
    "has_mc", "mc_is_0000", "mc_risky",
    "has_am", "am_log", "am_tiny", "am_large",
    "has_tn", "tn_len", "tn_lure", "tn_urgent", "tn_auth",
    "has_tr", "has_cu", "has_mode", "has_purpose", "n_fields",
    "has_url_field", "url_is_http", "url_len",
    "path_collect_or_mandate", "text_len", "pct_encodings", "non_ascii", "dup_fields",
]


def crc16_ccitt(text):
    """CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) as used by EMVCo QR."""
    crc = 0xFFFF
    for b in text.encode("ascii", "ignore"):
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else (crc << 1)
            crc &= 0xFFFF
    return crc


def parse_tlv(s):
    """[(tag, value), ...] for an EMV TLV string, or None if it is malformed."""
    out, i = [], 0
    while i < len(s):
        if i + 4 > len(s):
            return None
        tag, ln = s[i:i + 2], s[i + 2:i + 4]
        if not (tag.isdigit() and ln.isdigit()):
            return None
        n = int(ln)
        val = s[i + 4:i + 4 + n]
        if len(val) != n:
            return None
        out.append((tag, val))
        i += 4 + n
    return out


def parse_emv(text):
    """Extract the UPI ID and merchant fields from a BharatQR / EMVCo payload."""
    info = {"ok": False, "crc_ok": None, "vpa": "", "name": "", "mcc": "",
            "currency": "", "country": "", "amount": "", "static": None}
    top = parse_tlv(text)
    if not top:
        return info
    info["ok"] = True
    if text[-8:-4] == "6304":
        info["crc_ok"] = (f"{crc16_ccitt(text[:-4]):04X}" == text[-4:].upper())
    d = {}
    for tag, val in top:
        d.setdefault(tag, val)
    info.update(name=d.get("59", ""), mcc=d.get("52", ""), currency=d.get("53", ""),
                country=d.get("58", ""), amount=d.get("54", ""))
    if d.get("01") in ("11", "12"):
        info["static"] = (d["01"] == "11")
    for tag, val in top:
        if "02" <= tag <= "51":
            for _stag, sval in (parse_tlv(val) or []):
                if VPA_RE.match(sval):
                    info["vpa"] = sval
                    return info
    return info


def _upi_url_from_emv(e):
    q = {"pa": e["vpa"]}
    if e["name"]:
        q["pn"] = e["name"]
    if e["mcc"]:
        q["mc"] = e["mcc"]
    if e["currency"] == "356":
        q["cu"] = "INR"
    if e["amount"]:
        q["am"] = e["amount"]
    return "upi://pay?" + urlencode(q)


def route_payload(payload):
    """Classify a decoded QR payload into 'empty' | 'upi' | 'emv' | 'url' | 'other'."""
    text = payload.strip() if isinstance(payload, str) else ""
    info = {"kind": "empty", "subtype": "", "action": "", "raw": text, "fields": {}, "vpa": "",
            "handle": "", "vpa_valid": False, "url": "", "flags": [], "emv": None}
    if not text:
        return info

    # --- UPI deep link --------------------------------------------------------
    if text[:4].lower() == "upi:":
        rest = text[4:]
        rest = rest[2:] if rest.startswith("//") else rest
        _path, _, query = rest.partition("?")
        fields = {}
        for k, v in parse_qsl(query, keep_blank_values=True):
            k = k.strip().lower()
            if k in fields and fields[k] != v:
                info["flags"].append(f"field '{k}' appears twice with different values")
            fields.setdefault(k, v)
        vpa = fields.get("pa", "").strip()
        info.update(kind="upi", action=_path.strip("/").lower(), fields=fields, vpa=vpa,
                    handle=vpa.split("@", 1)[1].lower() if "@" in vpa else "",
                    vpa_valid=bool(VPA_RE.match(vpa)))
        return info

    # --- BharatQR / EMVCo -----------------------------------------------------
    if text.startswith("000201") and text.isascii():
        e = parse_emv(text)
        info["kind"], info["emv"] = "emv", e
        if not e["ok"]:
            info["flags"].append("EMV payload is malformed")
            return info
        if e["crc_ok"] is False:
            info["flags"].append("EMV checksum (CRC) does not match: the code was altered or hand-made")
        fields = {}
        if e["vpa"]:
            fields = dict(parse_qsl(_upi_url_from_emv(e).split("?", 1)[1], keep_blank_values=True))
        info.update(action="pay", fields=fields, vpa=e["vpa"],
                    handle=e["vpa"].split("@", 1)[1].lower() if "@" in e["vpa"] else "",
                    vpa_valid=bool(e["vpa"]))
        return info

    # --- Web URL --------------------------------------------------------------
    if _URLISH_RE.match(text):
        info.update(kind="url", url=text)
        return info
    m = re.search(r"(?i)https?://", text)
    if m and " " not in text[m.start():]:
        info.update(kind="url", url=text[m.start():])
        info["flags"].append("junk text before the URL was ignored")
        return info
    if _BARE_DOMAIN_RE.match(text):
        info.update(kind="url", url=text)
        return info

    # --- Everything else ------------------------------------------------------
    sm = _SCHEME_RE.match(text)
    sub = sm.group(1).lower() if sm else "text"
    if text[:6].upper() == "BEGIN:":
        sub = "vcard"
    info.update(kind="other", subtype=sub)
    return info


def levenshtein(a, b, cap=6):
    if a == b:
        return 0
    if abs(len(a) - len(b)) >= cap:
        return cap
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return min(prev[-1], cap)


def _parse(payload):
    """-> (path, fields, dup_flag). Uses route_payload directly for UPI and BharatQR/EMV."""
    r = route_payload(payload)
    if r["kind"] in ("upi", "emv"):
        return r["action"], dict(r["fields"]), bool(r["flags"])
    return "", {}, False


def _words(s):
    return re.findall(r"[a-z0-9]+", (s or "").lower())


def _hits(words, lex):
    return sum(1 for w in words if w in lex)


def extract(payload):
    """Return a list of floats, aligned with FEATURES."""
    path, f, dup = _parse(payload)
    text = (payload or "")
    vpa = unquote(f.get("pa", "")).strip().lower()
    local, _, handle = vpa.partition("@")
    pn = unquote(f.get("pn", ""))
    tn = unquote(f.get("tn", ""))
    pn_w, tn_w, loc_w = _words(pn), _words(tn), _words(re.sub(r"[._\-0-9]+", " ", local))

    known = handle in KNOWN_UPI_HANDLES
    dist = 0 if known else min((levenshtein(handle, h) for h in KNOWN_UPI_HANDLES), default=6)
    confus = bool(re.search(r"[a-z][01][a-z]|[a-z]1$|^0[a-z]|rn[a-z]|vv", handle))

    brands = [b for b in BRAND_HANDLES if b in pn_w or b in "".join(pn_w)]
    mismatch = any(handle not in BRAND_HANDLES[b] for b in brands) if brands else False

    try:
        am = float(f.get("am", "") or 0)
    except ValueError:
        am = 0.0
    url_val = f.get("url", "")
    mc = f.get("mc", "")

    row = {
        "known_handle": known, "handle_dist": dist, "handle_lookalike": (not known) and 0 < dist <= 2,
        "handle_len": len(handle), "handle_confusable": confus,
        "local_len": len(local), "local_digit_ratio": (sum(c.isdigit() for c in local) / len(local)) if local else 0,
        "local_has_sep": any(c in local for c in "._-"),
        "local_scamword": _hits(loc_w, LURE_WORDS | URGENT_WORDS | AUTH_WORDS),
        "has_pn": bool(pn), "pn_len": len(pn), "pn_words": len(pn_w), "pn_has_digit": any(c.isdigit() for c in pn),
        "pn_lure": _hits(pn_w, LURE_WORDS), "pn_urgent": _hits(pn_w, URGENT_WORDS), "pn_auth": _hits(pn_w, AUTH_WORDS),
        "pn_brand_hits": len(brands), "brand_mismatch": mismatch,
        "has_mc": bool(mc), "mc_is_0000": mc == "0000", "mc_risky": mc in RISKY_MCC,
        "has_am": am > 0, "am_log": math.log1p(am), "am_tiny": 0 < am <= 10, "am_large": am >= 5000,
        "has_tn": bool(tn), "tn_len": len(tn), "tn_lure": _hits(tn_w, LURE_WORDS),
        "tn_urgent": _hits(tn_w, URGENT_WORDS), "tn_auth": _hits(tn_w, AUTH_WORDS),
        "has_tr": "tr" in f, "has_cu": "cu" in f, "has_mode": "mode" in f, "has_purpose": "purpose" in f,
        "n_fields": len(f),
        "has_url_field": bool(url_val) or any(re.match(r"(?i)^(https?:)?//|^www\.", v or "") for v in f.values()),
        "url_is_http": url_val.lower().startswith("http:"), "url_len": len(url_val),
        "path_collect_or_mandate": path in ("collect", "mandate"),
        "text_len": len(text), "pct_encodings": text.count("%"), "non_ascii": any(ord(c) > 127 for c in text),
        "dup_fields": dup,
    }
    return [float(row[name]) for name in FEATURES]


# ═══════════════════════════════════════════════════════════════════════════════
# PART 1 - DATA GENERATOR
# ═══════════════════════════════════════════════════════════════════════════════

PATTERNS = ["lure_refund", "lookalike_handle", "brand_mismatch", "embedded_url",
            "urgency_kyc", "unknown_handle", "verify_tiny_amount", "collect_mandate"]

_SURNAMES = ["Sharma", "Verma", "Gupta", "Singh", "Patel", "Reddy", "Nair", "Das", "Khan", "Joshi", "Mehta", "Iyer",
             "Rao", "Yadav", "Mishra", "Pandey", "Banerjee", "Chatterjee", "Ghosh", "Kumar"]
_FIRST = ["Amit", "Priya", "Rahul", "Sneha", "Vikram", "Anita", "Rohan", "Kavya", "Arjun", "Meera", "Suresh", "Pooja",
          "Imran", "Neha", "Karan", "Divya"]
_SHOPS = ["Kirana", "Stores", "General Store", "Bakery", "Sweets", "Medical", "Pharmacy", "Tea Stall", "Fruits",
          "Vegetables", "Mobile Shop", "Electricals", "Hardware", "Stationery", "Dairy", "Tailors", "Salon",
          "Fast Food", "Cafe", "Traders", "Enterprises", "Provision Store"]
_LEGIT_TN = ["Order {n}", "Invoice {n}", "Fees", "Rent", "Bill payment", "Table {n}", "Subscription", "School fee",
             "Booking {n}", "Recharge", "Groceries", "Thanks", "Lunch share", "Monthly dues"]
_MCCS = ["5411", "5812", "5499", "5732", "8999", "4121", "5311", "5912", "5814", "0000"]
_LURE_NAMES = ["Refund Dept", "Cashback Offer", "Reward Center", "Prize Claim", "Lucky Draw Winner", "Gift Voucher Desk",
               "Refund Processing", "Cashback Claim"]
_LURE_TN = ["Claim cashback", "Refund claim", "Prize amount", "Reward payout", "Scratch card reward", "Lottery winner fee"]
_URGENT_NAMES = ["KYC Update", "Account Verification", "Bank Account Update", "Urgent Support", "Account Blocked Help",
                 "Verification Desk"]
_URGENT_TN = ["Urgent KYC", "Account blocked pay now", "Verify account", "Final notice", "Update KYC immediately",
              "Penalty payment"]
_BRAND_NAMES = [("Amazon Refund Support", "amazon"), ("SBI KYC Desk", "sbi"), ("Flipkart Customer Care", "flipkart"),
                ("HDFC Bank Helpdesk", "hdfc"), ("Paytm Support Team", "paytm"), ("PhonePe Rewards Team", "phonepe"),
                ("Google Pay Cashback", "google"), ("IRCTC Refund Desk", "irctc"), ("ICICI Bank Official", "icici"),
                ("Axis Bank Service", "axis")]
_TINY_NAMES = ["Bank Verify", "Account Check", "Verification Service", "Security Deposit"]
_TINY_TN = ["Verification charge", "KYC verify", "Account check fee"]
_UNKNOWN_HANDLES = ["upi-secure", "payfast", "quickpay", "securepay", "rapidpay", "fastupi", "bankupi", "verifypay",
                    "paysafe", "upicash", "okpaysecure", "ybl-pay", "paytm-care", "sbi-upi", "hdfc-verify",
                    "axis-secure", "bharatsecure", "gpaycare", "pay-now", "upi-refund"]
_URL_WORDS = ["kyc", "update", "secure", "verify", "pay", "refund", "bank", "login", "account", "reward"]
_TLDS = [".xyz", ".top", ".tk", ".click", ".info", ".online", ".site"]


def _token(rng, lo=8, hi=14):
    return "".join(rng.choice(string.ascii_lowercase + string.digits) for _ in range(rng.randint(lo, hi)))


def _merchant_local(rng):
    style = rng.randint(0, 4)
    if style == 0:
        return "q" + "".join(rng.choice(string.digits) for _ in range(9))
    if style == 1:
        return "".join(rng.choice(string.digits) for _ in range(10))
    if style == 2:
        return rng.choice(["paytmqr", "bharatpe.", "gpay-", "merchant"]) + "".join(rng.choice(string.digits) for _ in range(rng.randint(6, 12)))
    if style == 3:
        return rng.choice(_SURNAMES).lower() + rng.choice(["store", "shop", "traders", ""]) + str(rng.randint(1, 999))
    return rng.choice(["vyapar", "shop", "store"]) + _token(rng, 5, 9)


def _personal_local(rng):
    f, s = rng.choice(_FIRST).lower(), rng.choice(_SURNAMES).lower()
    return rng.choice([f"{f}.{s}", f"{f}{s}{rng.randint(1, 99)}", f"{f}{rng.randint(1000, 9999)}", f"{s}.{f}",
                       "".join(rng.choice(string.digits) for _ in range(10))])


def _legit_name(rng, handle):
    if handle in ("ybl", "ibl", "axl") and rng.random() < 0.3:
        return "PhonePe Merchant"
    if handle in ("paytm", "ptsbi", "ptyes", "pthdfc", "ptaxis", "pty") and rng.random() < 0.3:
        return "Paytm Merchant"
    return f"{rng.choice(_SURNAMES)} {rng.choice(_SHOPS)}"


def _build(path, fields):
    return f"upi://{path}?" + "&".join(f"{k}={quote(str(v), safe='@._-:/')}" for k, v in fields)


def _note(rng):
    return rng.choice(_LEGIT_TN).format(n=rng.randint(10, 9999))


def _lookalike(handle, rng):
    swaps = {"l": "1", "i": "l", "o": "0", "s": "5", "a": "4", "b": "6", "k": "x"}
    for _ in range(50):
        h, op = handle, rng.randint(0, 4)
        if op == 0:
            idx = [i for i, c in enumerate(h) if c in swaps]
            if idx:
                i = rng.choice(idx); h = h[:i] + swaps[h[i]] + h[i + 1:]
        elif op == 1 and len(h) > 2:
            i = rng.randrange(len(h) - 1); h = h[:i] + h[i + 1] + h[i] + h[i + 2:]
        elif op == 2:
            i = rng.randrange(len(h)); h = h[:i] + h[i] + h[i:]
        elif op == 3 and len(h) > 3:
            i = rng.randrange(len(h)); h = h[:i] + h[i + 1:]
        else:
            h = h + rng.choice(["s", "x", "1", "l"])
        if h != handle and h not in KNOWN_UPI_HANDLES and len(h) >= 2:
            return h
    return handle + "x"


def _unknown_handle(rng):
    pool = [h for h in _UNKNOWN_HANDLES if h not in KNOWN_UPI_HANDLES]
    if rng.random() < 0.7:
        return rng.choice(pool)
    return rng.choice(["pay", "upi", "secure", "bank", "fast"]) + rng.choice(["", "-"]) + rng.choice(["care", "now", "hub", "link", "verify"])


def _bad_url(rng):
    host = "-".join(rng.sample(_URL_WORDS, rng.randint(2, 3))) + rng.choice(_TLDS)
    return f"https://{host}/{_token(rng, 4, 10)}"


_SPEC_MODES = ["00", "01", "02", "03", "04", "05", "06", "11", "12", "13", "14", "15", "16"]
_RESERVED_KEYS = {"pa", "pn", "mc", "am", "tn", "url", "cu", "tr", "tid", "mode", "purpose", "orgid", "recur", "mam"}


def generic_templates(n=40, seed=7):
    """Hand-written structures of common UPI payment links, NOT copied from any real QR you scanned."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        items = [("pa", "<v>"), ("pn", "<name>")]
        opt = []
        if rng.random() < 0.8:
            opt.append(("mc", rng.choice(_MCCS)))
        if rng.random() < 0.5:
            opt.append(("mode", rng.choice(_SPEC_MODES)))
        if rng.random() < 0.4:
            opt.append(("purpose", "00"))
        if rng.random() < 0.3:
            opt.append((rng.choice(["tr", "tid"]), "<v>"))
        if rng.random() < 0.2:
            opt.append(("cu", "INR"))
        if rng.random() < 0.1:
            opt.append(("orgid", "<v>"))
        for _k in range(rng.randint(0, 4)):
            key = "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(2, 5)))
            if key not in _RESERVED_KEYS:
                opt.append((key, "<v>"))
        rng.shuffle(opt)
        out.append({"items": items + opt, "handle": rng.choice(sorted(KNOWN_UPI_HANDLES))})
    return out


def load_templates(csv_path):
    """Unique structures of real UPI rows in golden_set.csv: ordered fields + handle."""
    out, seen = [], set()
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("kind") != "real_upi":
                continue
            query = row["payload_masked"].split("?", 1)[1]
            items = tuple(parse_qsl(query, keep_blank_values=True))
            pa = dict(items).get("pa", "")
            handle = pa.split("@")[-1].lower() if "@" in pa else "ybl"
            sig = (handle, items)
            if sig not in seen:
                seen.add(sig)
                out.append({"items": list(items), "handle": handle})
    if not out:
        raise ValueError(f"no real_upi rows found in {csv_path}")
    return out


def real_test_payloads(csv_path, rng, per_row=30):
    """UNSEEN legitimate TEST rows: unique structure of each real UPI QR in the masked CSV, random identifiers."""
    return [(legit_static(t, rng), "real_structure") for t in load_templates(csv_path) for _ in range(per_row)]


def _from_template(t, rng):
    fields = []
    for k, v in t["items"]:
        if k == "pa":
            v = _merchant_local(rng) + "@" + t["handle"]
        elif k == "pn":
            v = _legit_name(rng, t["handle"])
        elif v.startswith("<"):
            v = _token(rng)
        fields.append((k, v))
    return fields


def legit_static(t, rng):
    return _build("pay", _from_template(t, rng))


def legit_dynamic(templates, rng):
    handle = rng.choice(templates)["handle"] if rng.random() < 0.7 else rng.choice(sorted(KNOWN_UPI_HANDLES))
    fields = [("pa", _merchant_local(rng) + "@" + handle), ("pn", _legit_name(rng, handle)), ("mc", rng.choice(_MCCS)),
              ("am", rng.choice([rng.randint(10, 999), round(rng.uniform(10, 5000), 2), rng.randint(500, 20000)])),
              ("cu", "INR"), ("tn", _note(rng)), ("tr", _token(rng))]
    return _build("pay", fields)


def legit_personal(rng):
    handle = rng.choice(sorted(KNOWN_UPI_HANDLES))
    fields = [("pa", _personal_local(rng) + "@" + handle), ("pn", f"{rng.choice(_FIRST)} {rng.choice(_SURNAMES)}")]
    if rng.random() < 0.3:
        fields.append(("tn", _note(rng)))
    return _build("pay", fields)


def _base(templates, rng):
    t = rng.choice(templates)
    f = dict(_from_template(t, rng))
    f.pop("pa", None)
    return t, f


def scam(pattern, templates, rng):
    t, f = _base(templates, rng)
    h = t["handle"]
    vpa_addr = lambda hh: (_personal_local(rng) if rng.random() < 0.6 else _merchant_local(rng)) + "@" + hh
    path = "pay"
    if pattern == "lure_refund":
        f.update(pn=rng.choice(_LURE_NAMES), am=rng.choice([rng.randint(99, 9999), rng.randint(1, 50)]),
                 tn=rng.choice(_LURE_TN), cu="INR")
        fields = [("pa", vpa_addr(h))] + list(f.items())
    elif pattern == "lookalike_handle":
        fields = [("pa", vpa_addr(_lookalike(h, rng)))] + list(f.items())
    elif pattern == "brand_mismatch":
        name, brand = rng.choice(_BRAND_NAMES)
        wrong = rng.choice([x for x in sorted(KNOWN_UPI_HANDLES) if x not in BRAND_HANDLES[brand]])
        f["pn"] = name
        if rng.random() < 0.5:
            f["am"] = rng.randint(50, 5000)
        fields = [("pa", vpa_addr(wrong))] + list(f.items())
    elif pattern == "embedded_url":
        f["url"] = _bad_url(rng)
        if rng.random() < 0.5:
            f["tn"] = rng.choice(["Complete payment", "Confirm", "Secure payment"])
        fields = [("pa", vpa_addr(h))] + list(f.items())
    elif pattern == "urgency_kyc":
        f.update(pn=rng.choice(_URGENT_NAMES), tn=rng.choice(_URGENT_TN))
        if rng.random() < 0.6:
            f["am"] = rng.randint(1, 3000)
        fields = [("pa", vpa_addr(h))] + list(f.items())
    elif pattern == "unknown_handle":
        fields = [("pa", vpa_addr(_unknown_handle(rng)))] + list(f.items())
    elif pattern == "verify_tiny_amount":
        f.update(pn=rng.choice(_TINY_NAMES), am=rng.randint(1, 10), tn=rng.choice(_TINY_TN))
        fields = [("pa", vpa_addr(h))] + list(f.items())
    elif pattern == "collect_mandate":
        path = rng.choice(["collect", "mandate"])
        f.update(am=rng.randint(99, 4999), tn=rng.choice(["Autopay setup", "Subscription", "Membership"]))
        if path == "mandate":
            f["recur"] = rng.choice(["monthly", "weekly", "daily"])
        fields = [("pa", vpa_addr(h))] + list(f.items())
    else:
        raise ValueError(pattern)
    return _build(path, fields)


def gen_legit(templates, rng, per_template=30, n_dynamic=150, n_personal=100):
    rows = [(legit_static(t, rng), "legit_static") for t in templates for _ in range(per_template)]
    rows += [(legit_dynamic(templates, rng), "legit_dynamic") for _ in range(n_dynamic)]
    rows += [(legit_personal(rng), "legit_personal") for _ in range(n_personal)]
    return rows


def gen_scams(pattern, templates, rng, n=100):
    return [(scam(pattern, templates, rng), pattern) for _ in range(n)]


def build_dataset(templates, seed=42, per_template=30, n_dynamic=150, n_personal=100, n_scam=100):
    """-> list of (payload, label, family).  Pass generic_templates(), never the real ones."""
    rng = random.Random(seed)
    rows = [(p, 0, fam) for p, fam in gen_legit(templates, rng, per_template, n_dynamic, n_personal)]
    for pat in PATTERNS:
        rows += [(p, 1, fam) for p, fam in gen_scams(pat, templates, rng, n_scam)]
    return rows


gen = types.SimpleNamespace(**{k: v for k, v in globals().items() if not k.startswith("__")})

# ═══════════════════════════════════════════════════════════════════════════════
# PART 2 - TRAINING AND EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ("LR", "RF")


def rules_flag(payload):
    """Deterministic high-precision rules for UPI payloads: 1 = flagged SUSPICIOUS."""
    path, f, _dup = _parse(payload)
    if path in ("collect", "mandate"):
        return 1
    vpa = f.get("pa", "").strip()
    if not vpa or not VPA_RE.match(vpa):
        return 1
    if vpa.split("@", 1)[1].lower() not in KNOWN_UPI_HANDLES:
        return 1
    if "url" in f or any(re.match(r"(?i)^(https?:)?//|^www\.", v or "") for v in f.values()):
        return 1
    return 0


def feats(rows):
    return np.array([extract(p) for p, _fam in rows], dtype=float)


def make_models(seed):
    return {
        "LR": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed)),
        "RF": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                     random_state=seed, n_jobs=-1),
    }


def evaluate(csv_path, seeds, real_in_training=True, folds=5, n_scam=100, n_scam_real=40):
    P = gen.PATTERNS
    real = gen.load_templates(csv_path)
    M = ("rules", "LR", "RF", "R+LR", "R+RF")
    acc = {k: {p: {m: [] for m in M} for p in P} for k in ("lopo", "seen")}
    acc_real_base = {m: [] for m in M}
    auc = {p: {m: [] for m in MODELS} for p in P}
    fpr = {k: {m: [] for m in M} for k in ("real", "synthetic")}
    fpr_seen = {k: {m: [] for m in M} for k in ("real", "synthetic")}

    for seed in seeds:
        idx = list(range(len(real)))
        random.Random(seed).shuffle(idx)
        parts = [idx[i::folds] for i in range(folds)] if real_in_training else [idx]
        for fi, held in enumerate(parts):
            real_tr = [real[i] for i in range(len(real)) if i not in held] if real_in_training else []
            real_te = [real[i] for i in held]
            fold_seed = seed * 1000 + fi
            r_tr = random.Random(fold_seed)
            r_te = random.Random(fold_seed + 500)
            gen_tr = gen.generic_templates(40, seed=fold_seed)
            gen_te = gen.generic_templates(20, seed=fold_seed + 999)
            legit_tr = gen.gen_legit(gen_tr, r_tr)
            if real_tr:
                legit_tr += gen.gen_legit(real_tr, r_tr, per_template=30, n_dynamic=0, n_personal=0)
            scam_tr = {p: gen.gen_scams(p, gen_tr, r_tr, n_scam) + (gen.gen_scams(p, real_tr, r_tr, n_scam_real) if real_tr else [])
                       for p in P}
            scam_te_g = {p: gen.gen_scams(p, gen_te, r_te, 40) for p in P}
            scam_te_r = {p: gen.gen_scams(p, real_te, r_te, 40) for p in P}
            legit_te = {"real": [(gen.legit_static(t, r_te), "real_structure") for t in real_te for _ in range(30)],
                        "synthetic": gen.gen_legit(gen_te, r_te, per_template=10, n_dynamic=100, n_personal=100)}
            Xl_tr = feats(legit_tr)
            Xs_tr = {p: feats(scam_tr[p]) for p in P}
            Xs_te = {p: np.vstack([feats(scam_te_g[p]), feats(scam_te_r[p])]) for p in P}
            Xs_te_r = {p: feats(scam_te_r[p]) for p in P}
            Xl_te = {k: feats(v) for k, v in legit_te.items()}
            rs = {p: np.array([rules_flag(x) for x, _ in scam_te_g[p] + scam_te_r[p]], bool) for p in P}
            rs_r = {p: np.array([rules_flag(x) for x, _ in scam_te_r[p]], bool) for p in P}
            rl = {k: np.array([rules_flag(x) for x, _ in v], bool) for k, v in legit_te.items()}

            def score(models, p, store):
                store[p]["rules"].append(float(rs[p].mean()))
                for n, m in models.items():
                    pred = m.predict(Xs_te[p]) == 1
                    store[p][n].append(float(pred.mean()))
                    store[p]["R+" + n].append(float((pred | rs[p]).mean()))

            def fp_update(models, store):
                for k in ("real", "synthetic"):
                    store[k]["rules"].append(float(rl[k].mean()))
                    for n, m in models.items():
                        pl = m.predict(Xl_te[k]) == 1
                        store[k][n].append(float(pl.mean()))
                        store[k]["R+" + n].append(float((pl | rl[k]).mean()))

            for pi, held_p in enumerate(P):
                X = np.vstack([Xl_tr] + [Xs_tr[q] for q in P if q != held_p])
                y = np.array([0] * len(Xl_tr) + [1] * (len(X) - len(Xl_tr)))
                models = {n: m.fit(X, y) for n, m in make_models(fold_seed + pi).items()}
                score(models, held_p, acc["lopo"])
                fp_update(models, fpr)
                acc_real_base["rules"].append(float(rs_r[held_p].mean()))
                for n, m in models.items():
                    pr = m.predict(Xs_te_r[held_p]) == 1
                    acc_real_base[n].append(float(pr.mean()))
                    acc_real_base["R+" + n].append(float((pr | rs_r[held_p]).mean()))
                    auc[held_p][n].append(roc_auc_score([1] * len(Xs_te[held_p]) + [0] * len(Xl_te["real"]),
                                                        np.concatenate([m.predict_proba(Xs_te[held_p])[:, 1],
                                                                        m.predict_proba(Xl_te["real"])[:, 1]])))
            X = np.vstack([Xl_tr] + [Xs_tr[q] for q in P])
            y = np.array([0] * len(Xl_tr) + [1] * (len(X) - len(Xl_tr)))
            models = {n: m.fit(X, y) for n, m in make_models(fold_seed + 100).items()}
            for p in P:
                score(models, p, acc["seen"])
            fp_update(models, fpr_seen)
    return acc, auc, fpr, fpr_seen, acc_real_base


def pct(x):
    return f"{100 * float(np.mean(x)):5.1f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=None, help="golden_set.csv (default: tests/golden_set.csv or ./golden_set.csv)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--runs", type=int, default=3, help="random seeds to average over")
    ap.add_argument("--real-in-training", action="store_true",
                    help="also train on the real QR structures (evaluated by 5-fold CV); default: real QRs are test-only")
    ap.add_argument("--out", default=os.path.join(HERE, "upi_model.pkl"))
    a = ap.parse_args()
    csv_path = a.csv or next((p for p in (os.path.join(HERE, "tests", "golden_set.csv"),
                                          os.path.join(HERE, "golden_set.csv")) if os.path.exists(p)), None)
    if not csv_path:
        sys.exit("golden_set.csv not found: pass --csv path/to/golden_set.csv")
    real = gen.load_templates(csv_path)
    real_in = a.real_in_training
    print(f"\nunique real UPI QR structures: {len(real)} from {os.path.basename(csv_path)}")
    print("real QRs are USED IN TRAINING, evaluated by 5-fold cross-validation over unique real structures" if real_in
          else "real QRs are an UNSEEN TEST set only (not used in training)")

    acc, auc, fpr, fpr_seen, acc_rb = evaluate(csv_path, [a.seed + i for i in range(a.runs)], real_in_training=real_in)
    cols = ("rules", "LR", "RF", "R+LR", "R+RF")
    out_rows = []
    print("\n" + "=" * 96)
    print(f"A. LEAVE-ONE-PATTERN-OUT (scam family never in training), mean of {a.runs} runs   scam recall @ 0.5")
    print("=" * 96)
    print(f"{'held-out scam pattern':22s} " + " ".join(f"{c:>8s}" for c in cols) + f"  {'LR auc':>7s} {'RF auc':>7s}")
    for p in gen.PATTERNS:
        print(f"{p:22s} " + " ".join(f"{pct(acc['lopo'][p][c]):>8s}" for c in cols)
              + f"  {np.mean(auc[p]['LR']):7.3f} {np.mean(auc[p]['RF']):7.3f}")
        out_rows += [["leave_one_pattern_out", p, c, round(float(np.mean(acc['lopo'][p][c])), 4)] for c in cols]
    print(f"{'MEAN':22s} " + " ".join(f"{pct([np.mean(acc['lopo'][p][c]) for p in gen.PATTERNS]):>8s}" for c in cols))
    for k, short, label in (("real", "FPR held-out real QRs", "legitimate QRs flagged: real QR structures NOT seen in that fold"),
                            ("synthetic", "FPR synthetic legit", "legitimate QRs flagged: synthetic invoice / person-to-person QRs")):
        print(f"{short:22s} " + " ".join(f"{pct(fpr[k][c]):>8s}" for c in cols) + f"   <- {label}")
        out_rows += [["leave_one_pattern_out", "FPR_" + k, c, round(float(np.mean(fpr[k][c])), 4)] for c in cols]
    print(f"{'recall, real-based scams':22s} " + " ".join(f"{pct(acc_rb[c]):>8s}" for c in cols)
          + "   <- scam families built on held-out REAL structures")
    out_rows += [["leave_one_pattern_out", "RECALL_real_based_scams", c, round(float(np.mean(acc_rb[c])), 4)] for c in cols]
    print("\n" + "=" * 96)
    print("B. SEEN-PATTERN (easy: every family in training)   scam recall @ 0.5")
    print("=" * 96)
    for p in gen.PATTERNS:
        print(f"{p:22s} " + " ".join(f"{pct(acc['seen'][p][c]):>8s}" for c in cols))
        out_rows += [["seen_pattern", p, c, round(float(np.mean(acc['seen'][p][c])), 4)] for c in cols]
    for k in ("real", "synthetic"):
        print(f"{'FPR ' + k:22s} " + " ".join(f"{pct(fpr_seen[k][c]):>8s}" for c in cols))
        out_rows += [["seen_pattern", "FPR_" + k, c, round(float(np.mean(fpr_seen[k][c])), 4)] for c in cols]

    rows = [(p, l, f, "generic template") for p, l, f in gen.build_dataset(gen.generic_templates(40, seed=a.seed), seed=a.seed)]
    if real_in:
        rows += [(p, l, f, "structure of a real shop QR (masked; random identifiers)")
                 for p, l, f in gen.build_dataset(real, seed=a.seed + 1, per_template=30, n_dynamic=0, n_personal=0, n_scam=40)]
    X = feats([(p, f) for p, _l, f, _s in rows])
    y = np.array([l for _p, l, _f, _s in rows])
    fin = {n: m.fit(X, y) for n, m in make_models(a.seed).items()}
    joblib.dump({"model": fin["LR"], "model_rf": fin["RF"], "features": FEATURES, "threshold": 0.5,
                 "sklearn": sklearn.__version__, "default": "LR",
                 "trained_on": ("synthetic UPI payloads: generic templates" + (" + structures of the real shop QRs" if real_in else "; real QRs not used")
                                + " (scam side synthetic)")}, a.out)
    coef = fin["LR"][-1].coef_[0]
    top = sorted(zip(FEATURES, coef), key=lambda x: -abs(x[1]))[:10]
    print("\nfinal models trained on %d rows (%d legit / %d scam); default = LR -> %s" % (len(y), int((y == 0).sum()), int((y == 1).sum()), a.out))
    print("LR top features (standardised weight, + = more scam-like):", ", ".join(f"{n} {v:+.2f}" for n, v in top))
    with open(os.path.join(HERE, "upi_dataset.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["payload", "label", "family", "source"])
        w.writerows([[p, l, fam, "synthetic; random identifiers; base = " + src] for p, l, fam, src in rows])
    with open(os.path.join(HERE, "upi_eval_results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["protocol", "pattern", "model", "scam_recall_or_fpr"])
        w.writerows(out_rows)
    print("saved: upi_dataset.csv, upi_eval_results.csv")


if __name__ == "__main__":
    main()