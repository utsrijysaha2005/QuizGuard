#!/usr/bin/env python3
"""
run_golden.py  -  measure the QR / URL / UPI pipeline on a fixed, labelled test set.

Run from your project root (the folder that contains app.py):

    # 1) Evaluate payloads + optional QR images:
    python tests/run_golden.py --tag after_merge --images path/to/your_qr_photos

Two sets are scored:
  A. golden_set.csv  - masked real UPI payloads + synthetic scams + URL cases.
  B. --images FOLDER - real QR photos run through the FULL app.eval_qr() path
                       (decoder + QR-image model + UPI/URL router + rules).
                       All are assumed legitimate shop QRs (change with --images-expect scam).

Outputs a summary and tests/results_<tag>.csv. Nothing is printed that contains a
UPI ID or merchant name.
"""
import argparse
import csv
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


# ── tiny EMV (BharatQR) builder: the CSV stores a spec, not a real payload ───────
def _crc16(s):
    crc = 0xFFFF
    for b in s.encode("ascii"):
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else (crc << 1)
            crc &= 0xFFFF
    return crc


def _tlv(tag, val):
    return f"{tag}{len(val):02d}{val}"


def build_emv(vpa, mcc="5462", cur="356", country="IN", name="TEST MERCHANT", city="CITY", bad_crc=False):
    body = (_tlv("00", "01") + _tlv("01", "11") +
            _tlv("26", _tlv("00", "A000000524") + _tlv("01", vpa)) +
            _tlv("52", mcc) + _tlv("53", cur) + _tlv("58", country) +
            _tlv("59", name) + _tlv("60", city) + "6304")
    crc = f"{_crc16(body):04X}"
    if bad_crc:
        crc = "0000" if crc != "0000" else "FFFF"
    return body + crc


def payload_from_row(row):
    p = row["payload_masked"]
    if p.startswith("EMV:"):
        spec = dict(kv.split("=", 1) for kv in p[4:].split(";") if "=" in kv)
        return build_emv(
            spec["vpa"],
            spec.get("mcc", "5462"),
            spec.get("cur", "356"),
            spec.get("country", "IN"),
            bad_crc=(spec.get("crc") == "bad"),
        )
    return p


# ── verdict -> comparable level (aligned with app.py) ──────────────────────────
def level_of(res):
    if res.get("risk_level"):
        return res["risk_level"]
    v = (res.get("verdict") or "").upper()
    if v == "SAFE":
        return "SAFE"
    if v.startswith("UNSAFE"):
        return "UNSAFE"
    if v.startswith("NOT A QR"):
        return "UNREADABLE"
    return "OTHER"


def is_pass(expected, level):
    if expected == "legit":
        return level in ("SAFE", "CHECK", "UNREADABLE")
    if expected == "scam":
        return level in ("SUSPICIOUS", "UNSAFE")
    return None  # 'uncertain': reported, not scored


def _kind_hint(text):
    t = (text or "").strip().lower()
    if not t:
        return "none"
    if t.startswith("upi:"):
        return "upi"
    if t.startswith("000201"):
        return "emv"
    if t.startswith(("http://", "https://", "www.")):
        return "url"
    return "other"


def _resolve_csv_path(csv_arg):
    if csv_arg and os.path.isfile(csv_arg):
        return csv_arg
    for candidate in (os.path.join(HERE, "golden_set.csv"), os.path.join(ROOT, "golden_set.csv")):
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(f"Could not find golden_set.csv (checked {csv_arg}, {HERE}, and {ROOT})")


def run(app_mod, models, csv_path, images_dir=None, images_expect="legit", tag="run", out_dir=None):
    url_ok = bool(models.get("url_model"))
    qr_ok = bool(models.get("qr_model"))
    upi_ok = bool(models.get("upi_bundle"))
    print("\napp.py version  : MERGED (QR + URL + UPI router)")
    print(f"models loaded   : url={url_ok}  qr={qr_ok}  upi={upi_ok}\n")
    results = []

    # ---- A) payload set -------------------------------------------------------------
    def eval_payload(p):
        res = app_mod.eval_url(app_mod.clean_url(p), models)
        level = level_of(res)
        verdict = res.get("verdict") or ""
        source = f"{res.get('payload_type', _kind_hint(p))}; {res.get('s2_label') or ''}"
        return level, verdict, source

    with open(csv_path, encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            if row.get("kind") == "real_undecodable":
                results.append(("payload", row["id"], row["expected"], "SKIP", "needs the image (see --images)", ""))
                continue
            try:
                level, verdict, source = eval_payload(payload_from_row(row))
            except Exception as e:
                level, verdict, source = "ERROR", type(e).__name__, str(e)[:60]
            results.append(("payload", row["id"], row["expected"], level, verdict, source))

    # ---- B) real images through the full eval_qr() path ---------------------------------
    if images_dir:
        files = sorted(
            f for f in glob.glob(os.path.join(images_dir, "*"))
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp"))
        )
        for i, f in enumerate(files, 1):
            try:
                with open(f, "rb") as img_fh:
                    res = app_mod.eval_qr(img_fh.read(), models)
                level = level_of(res)
                kind = res.get("payload_type") or _kind_hint(res.get("decoded_url"))
                if not res.get("decoded_url"):
                    kind = "none"
                results.append((
                    "image",
                    f"img_{i:02d}",
                    images_expect,
                    level,
                    res.get("verdict") or "",
                    f"{kind}; {res.get('s2_label') or ''}",
                ))
            except Exception as e:
                results.append(("image", f"img_{i:02d}", images_expect, "ERROR", type(e).__name__, str(e)[:60]))

    # ---- report ----------------------------------------------------------------------------
    for group, title in (("payload", "A. golden_set.csv (payload level)"), ("image", "B. real QR images (full eval_qr)")):
        rows = [r for r in results if r[0] == group]
        if not rows:
            continue
        print("=" * 78 + f"\n{title}\n" + "=" * 78)
        legit = [r for r in rows if r[2] == "legit" and r[3] != "SKIP"]
        scam = [r for r in rows if r[2] == "scam"]
        fp = [r for r in legit if r[3] in ("SUSPICIOUS", "UNSAFE", "ERROR")]
        unread = [r for r in legit if r[3] == "UNREADABLE"]
        caught = [r for r in scam if r[3] in ("SUSPICIOUS", "UNSAFE")]
        if legit:
            print(f"legit rows    : {len(legit):3d} | falsely flagged: {len(fp):3d} "
                  f"({100.0 * len(fp) / len(legit):.0f}%) | unreadable: {len(unread)}")
        if scam:
            print(f"scam rows     : {len(scam):3d} | caught         : {len(caught):3d} "
                  f"({100.0 * len(caught) / len(scam):.0f}%)")
        for r in fp:
            print(f"   FALSE POSITIVE  {r[1]:34s} -> {r[3]:10s} {r[4]} | {r[5]}")
        for r in scam:
            if r[3] not in ("SUSPICIOUS", "UNSAFE"):
                print(f"   MISSED SCAM     {r[1]:34s} -> {r[3]:10s} {r[4]} | {r[5]}")
        for r in unread:
            print(f"   unreadable      {r[1]:34s} -> {r[3]:10s} {r[4]}")
        for r in rows:
            if r[2] == "uncertain":
                print(f"   (uncertain)     {r[1]:34s} -> {r[3]:10s} {r[4]}")
        print()

    out_dir = out_dir or HERE
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"results_{tag}.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["set", "id", "expected", "level", "verdict", "source"])
        w.writerows(results)
    print(f"saved: {out_path}")
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=os.path.join(HERE, "golden_set.csv"))
    ap.add_argument("--images", default=None, help="folder of real QR photos to run through eval_qr()")
    ap.add_argument("--images-expect", default="legit", choices=["legit", "scam"])
    ap.add_argument("--tag", default="run", help="name for results_<tag>.csv, e.g. baseline / after_merge")
    a = ap.parse_args()

    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    import app

    csv_path = _resolve_csv_path(a.csv)
    models, missing = app.load_models()
    for it in missing:
        print(f"WARNING [missing] {it}")
    run(app, models, csv_path, a.images, a.images_expect, a.tag)


if __name__ == "__main__":
    main()