"""Đọc lời dẫn bằng giọng clone của TTS-Edge (engine VieNeu, chạy CPU), nạp mô hình một lần cho cả lô.

Chạy bằng Python của TTS-Edge:  <TTS-Edge>/.venv311/Scripts/python video/tts_local.py <TTS-Edge> <clone_id> jobs.json
jobs.json: [[câu đọc, đường dẫn .wav ra], ...]; câu đã có tệp thì bỏ qua.
"""
import json
import re
import sys
from pathlib import Path

DIGIT = "không một hai ba bốn năm sáu bảy tám chín".split()


def so(n):
    """Số nguyên 0–9999 thành chữ: 205 → hai trăm linh năm, 845 → tám trăm bốn mươi lăm."""
    if n < 10:
        return DIGIT[n]
    if n < 100:
        t, u = divmod(n, 10)
        head = "mười" if t == 1 else DIGIT[t] + " mươi"
        tail = "" if u == 0 else " mốt" if u == 1 and t > 1 else " lăm" if u == 5 else " tư" if u == 4 and t > 1 else " " + DIGIT[u]
        return head + tail
    if n < 1000:
        h, r = divmod(n, 100)
        return DIGIT[h] + " trăm" + ("" if r == 0 else " linh " + DIGIT[r] if r < 10 else " " + so(r))
    th, r = divmod(n, 1000)
    return so(th) + " nghìn" + ("" if r == 0 else " không trăm " + ("linh " + DIGIT[r] if r < 10 else so(r)) if r < 100 else " " + so(r))


def doc(text):
    """Lớp đọc cho VieNeu: viết chữ số ra lời, phiên âm OCR. Phụ đề vẫn giữ nguyên chữ số."""
    text = re.sub(r"(\d+),(\d+)", lambda m: so(int(m[1])) + " phẩy " + (so(int(m[2])) if m[2][0] != "0" else " ".join(DIGIT[int(c)] for c in m[2])), text)
    text = re.sub(r"\d+", lambda m: so(int(m[0])), text)
    text = text.replace("PaddleOCR", "Pát đồ ô xê rờ").replace("VietOCR", "Việt ô xê rờ")
    return text.replace("OCR", "ô xê rờ").replace("%", " phần trăm")


assert doc("0,845") == "không phẩy tám trăm bốn mươi lăm", doc("0,845")
assert doc("205 văn bản, 9,0 giây") == "hai trăm linh năm văn bản, chín phẩy không giây"
assert doc("2026 và 21") == "hai nghìn không trăm hai mươi sáu và hai mươi mốt", doc("2026 và 21")
assert doc("PaddleOCR, VietOCR, OCR 2006") == "Pát đồ ô xê rờ, Việt ô xê rờ, ô xê rờ hai nghìn không trăm linh sáu", doc("PaddleOCR, VietOCR, OCR 2006")

if __name__ != "__main__":
    raise SystemExit
root, voice, jobs = Path(sys.argv[1]), sys.argv[2], json.loads(Path(sys.argv[3]).read_text(encoding="utf8"))
sys.path.insert(0, str(root))
from local_tts import LocalTTS  # noqa: E402

tts = LocalTTS(root / "data" / "voices")
for text, out in jobs:
    if Path(out).exists():
        continue
    # temperature thấp: giọng bám mẫu, nhịp đều hơn giữa các câu
    Path(out).write_bytes(tts.synthesize("vieneu", doc(text), voice, speed=1.05, temperature=0.5))
    print("ok", Path(out).name, flush=True)
