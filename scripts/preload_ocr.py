import os
from pathlib import Path

from rapidocr import LangDet, LangRec, OCRVersion, RapidOCR

cache_dir = Path(os.environ.get("OCR_CACHE_DIR", "tmp/ocr-cache"))
model_root_dir = cache_dir / "rapidocr"
model_root_dir.mkdir(parents=True, exist_ok=True)

ocr_language = os.environ.get("OCR_LANGUAGE", "en").strip().lower() or "en"
try:
    det_lang: LangDet | str = LangDet(ocr_language)
except ValueError:
    det_lang = ocr_language
try:
    rec_lang: LangRec | str = LangRec(ocr_language)
except ValueError:
    rec_lang = ocr_language

reader = RapidOCR(
    params={
        "Global.model_root_dir": str(model_root_dir),
        "Global.use_cls": False,
        "Global.log_level": "warning",
        "Det.ocr_version": OCRVersion.PPOCRV6,
        "Rec.ocr_version": OCRVersion.PPOCRV6,
        "Det.lang_type": det_lang,
        "Rec.lang_type": rec_lang,
    }
)
reader._load_det_model()
reader._load_rec_model()

print(f"RapidOCR PP-OCRv6 models ready in {model_root_dir}")
