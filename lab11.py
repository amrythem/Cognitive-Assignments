"""
Task 1: Cognitive Assistant for Reading Medicine Bottle Labels
Pipeline: image -> preprocessing -> OCR (EasyOCR) -> information extraction
          -> safety checks (expiry) -> spoken/printed summary.

Usage:
    python lab11_medicine_label_reader.py --image sample.jpg --speak
"""
import argparse
import difflib
import json
import re
from datetime import datetime

import cv2

# A small reference list used to correct OCR errors in drug names (extend as needed).
KNOWN_DRUGS = [
    "paracetamol", "ibuprofen", "amoxicillin", "azithromycin", "cetirizine",
    "metformin", "atorvastatin", "amlodipine", "omeprazole", "pantoprazole",
    "aspirin", "diclofenac", "ciprofloxacin", "levothyroxine", "losartan",
    "dolo", "crocin", "calpol", "augmentin", "montelukast",
]

DOSAGE_RE = re.compile(r"(\d+(?:\.\d+)?)\s?(mg|mcg|µg|g|ml|iu)\b", re.I)
EXPIRY_RE = re.compile(
    r"(?:exp(?:iry)?\.?\s*(?:date)?|use\s*before)[:\-\s]*"
    r"(\d{1,2}\s?[/\-]\s?\d{2,4}|[A-Za-z]{3,9}\.?\s*[,\-/]?\s*\d{2,4})", re.I)
MFG_RE = re.compile(
    r"(?:mfg\.?|mfd\.?|manufactured)\s*(?:date)?[:\-\s]*"
    r"(\d{1,2}\s?[/\-]\s?\d{2,4}|[A-Za-z]{3,9}\.?\s*[,\-/]?\s*\d{2,4})", re.I)
BATCH_RE = re.compile(r"(?:batch\s*(?:no\.?)?|b\.?\s*no\.?|lot)[:.\-\s]*([A-Z0-9\-]{3,})", re.I)
MRP_RE = re.compile(r"(?:mrp|price)[:.\-\s]*(?:rs\.?|₹|inr)?\s*(\d+(?:\.\d+)?)", re.I)


# ------------------------------------------------------------------ preprocessing
def preprocess(img_bgr):
    """Upscale, denoise and boost contrast so curved/glossy labels read better."""
    h, w = img_bgr.shape[:2]
    scale = 1600 / max(h, w)
    if scale > 1:
        img_bgr = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    return clahe.apply(gray)


# ------------------------------------------------------------------ OCR
def run_ocr(img, reader, min_conf=0.3):
    """Returns list of dicts: text, confidence, height (box height used as 'font size')."""
    out = []
    for box, text, conf in reader.readtext(img):
        if conf < min_conf or not text.strip():
            continue
        ys = [p[1] for p in box]
        out.append({"text": text.strip(), "conf": float(conf), "height": max(ys) - min(ys)})
    return out


# ------------------------------------------------------------------ extraction
def guess_drug_name(items):
    """Fuzzy-match against known drugs, else fall back to the largest printed text."""
    best, best_score = None, 0.0
    for it in items:
        for word in re.findall(r"[A-Za-z]{4,}", it["text"]):
            match = difflib.get_close_matches(word.lower(), KNOWN_DRUGS, n=1, cutoff=0.75)
            if match:
                score = difflib.SequenceMatcher(None, word.lower(), match[0]).ratio()
                if score > best_score:
                    best, best_score = match[0].title(), score
    if best:
        return best
    alpha = [i for i in items if re.search(r"[A-Za-z]{4,}", i["text"])]
    return max(alpha, key=lambda i: i["height"])["text"] if alpha else None


def parse_month_year(s):
    s = s.strip().replace(" ", "")
    for fmt in ("%m/%Y", "%m/%y", "%m-%Y", "%m-%y", "%b%Y", "%b%y", "%B%Y", "%B%y",
                "%b.%Y", "%b.%y", "%b-%Y", "%b-%y", "%b/%Y", "%b/%y"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _search(rx, text):
    m = rx.search(text)
    return m.group(1) if m else None


def extract_fields(items):
    full = "\n".join(i["text"] for i in items)
    flat = " ".join(i["text"] for i in items)
    return {
        "drug_name": guess_drug_name(items),
        "dosages": sorted({f"{a}{u.lower()}" for a, u in DOSAGE_RE.findall(flat)}),
        "expiry": _search(EXPIRY_RE, flat),
        "manufactured": _search(MFG_RE, flat),
        "batch_no": _search(BATCH_RE, flat),
        "mrp": _search(MRP_RE, flat),
        "raw_text": full,
    }


def safety_check(fields):
    exp = parse_month_year(fields["expiry"]) if fields["expiry"] else None
    if exp is None:
        return "Could not verify the expiry date. Please check the label manually."
    # Medicines stay valid until the END of the printed month.
    y, m = (exp.year + 1, 1) if exp.month == 12 else (exp.year, exp.month + 1)
    if datetime(y, m, 1) <= datetime.now():
        return "WARNING: This medicine appears to be EXPIRED. Do not use it."
    return "Expiry date looks valid."


def build_message(fields):
    parts = [f"Medicine name: {fields['drug_name'] or 'not detected'}."]
    if fields["dosages"]:
        parts.append("Strength: " + ", ".join(fields["dosages"]) + ".")
    if fields["expiry"]:
        parts.append(f"Expiry: {fields['expiry']}.")
    if fields["batch_no"]:
        parts.append(f"Batch number: {fields['batch_no']}.")
    parts.append(safety_check(fields))
    parts.append("Always follow your doctor's or pharmacist's instructions.")
    return " ".join(parts)


def speak(text):
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
    except Exception as e:  # TTS is optional
        print(f"[TTS unavailable: {e}]")


def read_label(img, reader):
    items = run_ocr(preprocess(img), reader)
    items_raw = run_ocr(img, reader)  # also try raw image; keep the more confident result
    if sum(i["conf"] for i in items_raw) > sum(i["conf"] for i in items):
        items = items_raw
    return extract_fields(items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--speak", action="store_true", help="read the result aloud")
    ap.add_argument("--save", default=None, help="save result JSON to this path")
    args = ap.parse_args()

    import easyocr
    reader = easyocr.Reader(["en"], gpu=False)

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Cannot read image: {args.image}")

    fields = read_label(img, reader)
    message = build_message(fields)

    print(json.dumps({k: v for k, v in fields.items() if k != "raw_text"}, indent=2))
    print("\nAssistant says:\n" + message)
    if args.save:
        with open(args.save, "w") as f:
            json.dump({**fields, "message": message}, f, indent=2)
    if args.speak:
        speak(message)


if __name__ == "__main__":
    main()
