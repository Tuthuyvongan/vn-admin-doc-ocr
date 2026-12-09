"""Dựng video demo có giọng đọc và phụ đề.

Cần: app đang chạy ở http://127.0.0.1:7860, ffmpeg, edge-tts, playwright (Edge), số liệu trong results/.
Chạy:  py -3.11 video/make_video.py          → video/out/demo.mp4, demo.srt, kich-ban.txt
       py -3.11 video/make_video.py --text   chỉ in kịch bản để rà lời
"""
import asyncio
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "video/out"
sys.path.insert(0, str(ROOT / "report"))
import build_report as R  # noqa: E402  dùng chung số liệu với báo cáo

VOICE, RATE = "vi-VN-HoaiMyNeural", "+4%"
# Giọng clone "Hoàng Ngân" của TTS-Edge (VieNeu, chạy máy); không có thư mục TTS-Edge thì dùng giọng Edge ở trên
TTS_EDGE = Path("C:/Users/PC-Admin/Documents/GitHub/TTS-Edge")
CLONE = "clone_1a0b511220dd4ac69edda8653ef7ca4c"
GAP = 0.45            # nghỉ giữa hai câu (giây)
TAIL = 0.9            # nghỉ cuối cảnh
APP = "http://127.0.0.1:7860"
W, H = 1920, 1080


def say(sub, speak=None, act=None, pre=None):
    """Một câu: phụ đề, lời đọc (nếu khác phụ đề). pre: chờ trước khi đọc (kết quả hiện ra); act: thao tác SAU khi đọc xong."""
    return {"sub": sub, "speak": speak or sub, "act": act, "pre": pre}


def n(x, d=1):
    return R.num(x, d)


def scenes():
    t, b = R.get, "cascade"
    n_all = len(R.LABELS); n_scan = sum(not l["co_lop_chu"] for l in R.LABELS)
    det = next((d for d in R.DET if d["box_thresh"] == 0.6 and d["unclip_ratio"] == 1.5), None)
    return [
        {"slide": "title", "lines": [
            say("Đồ án so sánh các mô hình OCR phổ biến khi trích thông tin từ văn bản hành chính tiếng Việt."),
            say("Ba thông tin cần lấy là số ký hiệu, ngày ban hành và trích yếu."),
            say("Điều kiện đặt ra là chạy được trên máy tính thường, không có GPU.",
                "Điều kiện đặt ra là chạy được trên máy tính thường, không có gi pi u."),
            say("Máy ở cơ quan hiếm khi có card đồ họa. Văn bản nội bộ cũng không nên gửi lên đám mây."),
            say("Câu hỏi là, trên máy yếu, mô hình nào vừa đọc đúng tiếng Việt vừa đủ nhanh?"),
        ]},
        {"slide": "problem", "lines": [
            say("Đây là trang đầu một quyết định của Bộ Tài chính."),
            say("Ba thông tin đó nằm trong các ô được tô màu cam."),
            say("Số và ngày ở đây được viết tay vào chỗ trống trên mẫu in sẵn."),
            say("Bên cạnh còn dấu đến của văn thư và khối chữ ký số, dễ làm máy đọc nhầm."),
        ]},
        {"slide": "data", "lines": [
            say(f"Dữ liệu là {n_all} văn bản công khai trên cổng văn bản của Chính phủ."),
            say("Trang web ghi sẵn số, ngày và trích yếu, nên nhãn có sẵn, không phải gán tay."),
            say(f"{n_scan} văn bản là bản scan, bắt buộc phải nhận dạng chữ."),
            say(f"100 văn bản đầu dùng để chỉnh quy tắc. {n_all - 100} văn bản còn lại chỉ dùng để chấm điểm."),
        ]},
        {"slide": "pipeline", "lines": [
            say("Quy trình có hai bước học sâu."),
            say("Bước một, PaddleOCR tìm khung chữ trên nửa trên của trang."),
            say(f"Trên 58 văn bản có lớp chữ, bước này đạt Hmean {n(det['hmean'], 3) if det else '…'}.",
                f"Trên năm mươi tám văn bản có lớp chữ, bước này đạt điểm tổng hợp {n(det['hmean'], 3) if det else '…'}."),
            say("Bước hai, một mô hình đọc chữ trong từng khung. Đồ án so sánh PaddleOCR, Tesseract và VietOCR.",
                "Bước hai, một mô hình đọc chữ trong từng khung. Đồ án so sánh PaddleOCR, Tét-xơ-rát và Việt OCR."),
            say("Cuối cùng, quy tắc theo thể thức văn bản lấy ra ba trường cần."),
        ]},
        {"demo": True, "lines": [
            say("Đây là web app của đồ án. Bấm chọn một văn bản mẫu.", act=("click", '.samples button[data-name="212946.png"]')),
            say("Bấm Đọc văn bản, dùng PaddleOCR.", act=("click", "#run")),
            say("Khung chữ hiện trên ảnh, ba trường hiện bên phải.", pre=("wait", ".preview svg")),
            say("Số và ngày đúng, nhưng trích yếu mất nhiều chữ có dấu."),
            say("Chuyển sang VietOCR.", "Chuyển sang Việt OCR.", act=("click", '.seg button[data-rec="vietocr"]')),
            say("Bấm Đọc văn bản lần nữa.", act=("click", "#run")),
            say("Lần này trích yếu đúng từng dấu.", pre=("wait_text", "#f-ty", "Kế hoạch")),
            say("Riêng số viết tay lại bị đọc thành 230. Mỗi mô hình mạnh yếu một chỗ.",
                "Riêng số viết tay lại bị đọc thành hai trăm ba mươi. Mỗi mô hình mạnh yếu một chỗ."),
            say("Rê chuột lên một dòng chữ, khung tương ứng sáng lên trên ảnh.", act=("hover", "#rows li:nth-child(8)")),
            say("Chân trang ghi số request, tỉ lệ lỗi và độ trễ, để theo dõi dịch vụ.",
                "Chân trang ghi số lượt gọi, tỉ lệ lỗi và độ trễ, để theo dõi dịch vụ.", act=("scroll", "footer")),
        ]},
        {"slide": "results", "lines": [
            say(f"Kết quả trên {n_all - 100} văn bản test."),
            say(f"PaddleOCR nhanh nhất, {n(t('test', 'paddle', 'sec'))} giây một trang, nhưng xóa mất chữ có dấu chồng và đọc Đ thành D.",
                f"PaddleOCR nhanh nhất, {n(t('test', 'paddle', 'sec'))} giây một trang, nhưng xóa mất chữ có dấu chồng và đọc chữ đê có gạch thành đê thường."),
            say("Tesseract giữ được dấu, nhưng sai nhiều trên ảnh nhiễu.", "Tét-xơ-rát giữ được dấu, nhưng sai nhiều trên ảnh nhiễu."),
            say("VietOCR đọc đúng dấu, nhưng đọc cả trang thì quá chậm.", "Việt OCR đọc đúng dấu, nhưng đọc cả trang thì quá chậm."),
            say("Cascade cho PaddleOCR đọc trước, rồi chỉ đưa khoảng chục khung chữ cần trích cho VietOCR đọc lại.",
                "Cách chạy theo tầng cho PaddleOCR đọc trước, rồi chỉ đưa khoảng chục khung chữ cần trích cho Việt OCR đọc lại."),
            say(f"Trích yếu CER giảm từ {n(t('test', 'paddle', 'cer'), 3)} xuống {n(t('test', b, 'cer'), 3)}, mỗi trang {n(t('test', b, 'sec'))} giây.",
                f"Tỉ lệ lỗi ký tự của trích yếu giảm từ {n(t('test', 'paddle', 'cer'), 3)} xuống {n(t('test', b, 'cer'), 3)}, mỗi trang {n(t('test', b, 'sec'))} giây."),
        ]},
        {"slide": "errors", "lines": [
            say("Lỗi còn lại chủ yếu là ngày viết tay, mô hình nào cũng hay đọc sai."),
            say("Văn bản hợp nhất ghi số và ngày ở trang cuối, nên đọc trang đầu không lấy được."),
            say("Hướng tiếp theo là sinh văn bản giả có chữ viết tay để huấn luyện thêm VietOCR.",
                "Hướng tiếp theo là sinh văn bản giả có chữ viết tay để huấn luyện thêm Việt OCR."),
        ]},
        {"slide": "end", "lines": [
            say(f"Vậy trên máy không có GPU, kết hợp PaddleOCR với VietOCR cho kết quả tốt nhất, khoảng {n(t('test', b, 'sec'), 0)} giây mỗi trang.",
                f"Vậy trên máy không có gi pi u, kết hợp PaddleOCR với VietOCR cho kết quả tốt nhất, khoảng {n(t('test', b, 'sec'), 0)} giây mỗi trang."),
            say("Mã nguồn ở GitHub. Bản demo chạy được trên Google Colab.", "Mã nguồn ở Git Hắp. Bản demo chạy được trên Google Colab."),
        ]},
    ]


# ---------- Slide ----------
CSS = """
body{margin:0;width:1920px;height:1080px;background:#0b1120;color:#edf2fa;font-family:'Segoe UI',sans-serif;overflow:hidden}
body:before{content:"";position:absolute;inset:0;opacity:.35;background-image:linear-gradient(#29344a 1px,transparent 1px),linear-gradient(90deg,#29344a 1px,transparent 1px);background-size:64px 64px;mask-image:radial-gradient(ellipse at 50% 0,#000 20%,transparent 75%)}
.wrap{position:relative;padding:70px 120px 250px;height:100%;box-sizing:border-box;display:flex;flex-direction:column}
h1{font-size:76px;margin:0 0 20px;letter-spacing:-.02em;line-height:1.15} h1 span{color:#2dd4bf}
h2{font-size:54px;margin:0 0 36px} h2 small{display:block;font-size:26px;color:#a1aec4;font-weight:400;margin-top:8px}
p{font-size:32px;color:#a1aec4;margin:0}
.card{background:#fff;border-radius:20px;padding:24px;display:flex;justify-content:center;align-items:center;min-height:0;overflow:hidden}
.card img{max-width:100%;max-height:100%;min-height:0;object-fit:contain}
.stats{display:flex;gap:28px;margin-top:20px}
.stat{flex:1;background:#101728;border:1px solid #29344a;border-radius:20px;padding:34px;border-top:4px solid #2dd4bf}
.stat b{display:block;font-size:84px;color:#2dd4bf;font-family:Consolas,monospace} .stat span{font-size:28px;color:#a1aec4}
.badge{display:inline-block;padding:8px 18px;border:1px solid rgba(251,191,36,.4);color:#fbbf24;border-radius:999px;font-size:24px;margin-right:12px}
ul{font-size:34px;line-height:1.6;margin:10px 0 0;padding-left:40px} li::marker{color:#2dd4bf}
.links{font-family:Consolas,monospace;font-size:30px;color:#2dd4bf;line-height:1.8;margin-top:40px}
"""


def slide_html(kind):
    t = R.get
    det = next((d for d in R.DET if d["box_thresh"] == 0.6 and d["unclip_ratio"] == 1.5), None)
    n_all = len(R.LABELS); n_scan = sum(not l["co_lop_chu"] for l in R.LABELS)
    import base64   # set_content không nạp được file://, nhúng ảnh thẳng vào trang
    img = lambda name: "data:image/png;base64," + base64.b64encode((R.FIG / name).read_bytes()).decode()
    who = "" if R.INFO["ho_ten"].startswith("[") else f"<p style='margin-top:40px'>Học viên: <b style='color:#edf2fa'>{R.INFO['ho_ten']}</b></p>"
    body = {
        "title": f"""<div style="margin:auto 0"><span class="badge">Đồ án cuối khóa ML06 · CyberSoft</span><span class="badge">Text detection + recognition</span>
            <h1 style="margin-top:40px">Đọc <span>số ký hiệu, ngày ban hành</span><br>và <span>trích yếu</span> từ văn bản scan</h1>
            <p>PaddleOCR · Tesseract · VietOCR · chạy trên CPU</p>{who}</div>""",
        "problem": f"""<h2>Bài toán<small>Trang 1 văn bản hành chính: tìm và đọc ba trường</small></h2>
            <div class="card" style="flex:1"><img src="{img('sample_boxes.png')}"></div>""",
        "data": f"""<h2>Dữ liệu<small>Văn bản công khai trên vanban.chinhphu.vn, nhãn lấy từ metadata của trang</small></h2>
            <div class="stats"><div class="stat"><b>{n_all}</b><span>văn bản</span></div><div class="stat"><b>{n_scan}</b><span>bản scan</span></div>
            <div class="stat"><b>100</b><span>tập dev (chỉnh quy tắc)</span></div><div class="stat"><b>{n_all - 100}</b><span>tập test (chấm điểm)</span></div></div>
            <ul style="margin-top:50px"><li>Không phải gán nhãn tay</li><li>Không có thông tin cá nhân: đưa demo lên Internet được</li></ul>""",
        "pipeline": f"""<h2>Quy trình<small>Detection Hmean {R.num(det['hmean']) if det else '…'} (IoU ≥ 0,5, 58 văn bản có lớp chữ)</small></h2>
            <div class="card" style="flex:1"><img src="{img('pipeline.png')}"></div>""",
        "results": f"""<h2>Kết quả trên tập test<small>{n_all - 100} văn bản · cascade: CER trích yếu {R.num(t('test', 'cascade', 'cer'))}, {R.num(t('test', 'cascade', 'sec'), 1)} giây/trang</small></h2>
            <div class="card" style="flex:1"><img src="{img('compare.png')}"></div>""",
        "errors": """<h2>Lỗi còn lại và hướng tiếp theo</h2>
            <ul><li>Ngày viết tay vào chỗ trống của mẫu in</li><li>Văn bản hợp nhất: số và ngày ở trang cuối</li>
            <li>VietOCR đôi khi sinh thêm chữ cuối dòng</li><li style="color:#2dd4bf">Tiếp theo: sinh văn bản giả có chữ viết tay để fine-tune VietOCR</li></ul>""",
        "end": f"""<div style="margin:auto 0"><h1>Cảm ơn thầy và các bạn<span>.</span></h1>
            <div class="links">GitHub  github.com/Tuthuyvongan/vn-admin-doc-ocr<br>Colab   deploy_colab.ipynb trong repo</div></div>""",
    }[kind]
    return f"<!doctype html><html lang='vi'><meta charset='utf-8'><style>{CSS}</style><body><div class='wrap'>{body}</div></body></html>"


# ---------- Âm thanh ----------
async def tts(text, path):
    import asyncio
    import edge_tts
    for k in range(8):   # dịch vụ giọng đọc đôi khi trả rỗng hoặc treo kết nối: giới hạn 40 giây, thử lại
        try:
            return await asyncio.wait_for(edge_tts.Communicate(text, VOICE, rate=RATE).save(str(path)), 40)
        except (edge_tts.exceptions.NoAudioReceived, asyncio.TimeoutError, OSError):
            if k == 7:
                raise
            await asyncio.sleep(3 * (k + 1))


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True).stdout
    return float(out.strip())


def ff(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *map(str, args)], check=True)


def srt_time(s):
    h, s = divmod(s, 3600); m, s = divmod(s, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int(round((s % 1) * 1000)):03d}"


def main():
    sc = scenes()
    if "--text" in sys.argv:
        for s in sc:
            for l in s["lines"]:
                print(l["sub"])
        return
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "kich-ban.txt").write_text("\n".join(l["sub"] for s in sc for l in s["lines"]), encoding="utf8")

    # 1. Giọng đọc từng câu, san độ to trong câu
    lines = [l for s in sc for l in s["lines"]]
    # tệp giọng đặt tên theo nội dung câu: sửa, thêm câu thì chỉ đọc lại câu đổi
    key = lambda l: "v_" + hashlib.md5(l["speak"].encode("utf8")).hexdigest()[:12]
    local = (TTS_EDGE / "data/voices" / f"{CLONE}.wav").exists()
    if local:   # đọc cả lô một lần cho khỏi nạp lại mô hình
        jobs = [[l["speak"], str(OUT / f"{key(l)}.raw.wav")] for l in lines if not (OUT / f"{key(l)}.wav").exists()]
        if jobs:
            (OUT / "jobs.json").write_text(json.dumps(jobs, ensure_ascii=False), encoding="utf8")
            subprocess.run([str(TTS_EDGE / ".venv311/Scripts/python"), str(ROOT / "video/tts_local.py"), str(TTS_EDGE), CLONE,
                            str(OUT / "jobs.json")], check=True)
    k = 0
    for s in sc:
        for l in s["lines"]:
            raw, wav = OUT / (f"{key(l)}.raw.wav" if local else f"{key(l)}.mp3"), OUT / f"{key(l)}.wav"
            if not wav.exists():
                if not local:
                    asyncio.run(tts(l["speak"], raw))
                ff("-i", raw, "-af", "highpass=f=70,dynaudnorm=f=200:g=7:p=0.9:m=4", "-ar", "48000", "-ac", "1", wav)
            l["wav"], l["dur"] = wav, duration(wav)
            k += 1

    # 2. Hình từng cảnh
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        br = pw.chromium.launch(channel="msedge")
        for i, s in enumerate(sc):
            s["dur"] = sum(l["dur"] + GAP for l in s["lines"]) + TAIL
            if "slide" in s:
                pg = br.new_page(viewport={"width": W, "height": H})
                pg.set_content(slide_html(s["slide"])); pg.wait_for_timeout(400)
                s["png"] = OUT / f"s{i}.png"; pg.screenshot(path=str(s["png"])); pg.close()
            else:
                ctx = br.new_context(viewport={"width": 1440, "height": 810}, device_scale_factor=1,
                                     record_video_dir=str(OUT / "rec"), record_video_size={"width": 1440, "height": 810})   # bằng khung trang, ffmpeg phóng lên 1080p
                pg = ctx.new_page(); t_rec = time.time()
                pg.goto(APP); pg.wait_for_selector(".samples button"); pg.wait_for_timeout(800)
                t0 = time.time()
                s["skip"] = t0 - t_rec                # bỏ đoạn đầu lúc trang đang tải
                # mỗi câu: (chờ kết quả) → đọc (dur + GAP) → thao tác của câu
                for l in s["lines"]:
                    for a in [l["pre"]] if l["pre"] else []:
                        if a[0] == "wait":
                            pg.wait_for_selector(a[1], timeout=180000)
                        else:
                            pg.wait_for_function("([s, t]) => document.querySelector(s).textContent.includes(t)", arg=[a[1], a[2]], timeout=180000)
                        pg.wait_for_timeout(300)
                    l["start_at"] = time.time() - t0
                    pg.wait_for_timeout(int((l["dur"] + GAP) * 1000))
                    a = l["act"]
                    if not a:
                        continue
                    if a[0] == "click":
                        pg.click(a[1])
                    elif a[0] == "wait":
                        pg.wait_for_selector(a[1], timeout=120000)
                    elif a[0] == "wait_text":
                        pg.wait_for_function("([s, t]) => document.querySelector(s).textContent.includes(t)", arg=[a[1], a[2]], timeout=180000)
                    elif a[0] == "hover":
                        pg.hover(a[1])
                    elif a[0] == "scroll":
                        pg.locator(a[1]).scroll_into_view_if_needed()
                    l["at"] = time.time() - t0     # thời điểm thao tác xong, so với lúc bắt đầu quay
                pg.wait_for_timeout(int(TAIL * 1000))
                s["dur"] = time.time() - t0
                video = pg.video; ctx.close()
                s["clip"] = Path(video.path())
        br.close()

    # 3. Đường tiếng theo cảnh: câu nối câu; cảnh demo có chờ máy xử lý thì dời câu sau tới lúc thao tác xong
    cues, parts, tl = [], [], 0.0
    for s in sc:
        cur = 0.0
        for l in s["lines"]:
            start = l.get("start_at", cur)     # cảnh demo: đặt câu đúng thời điểm đã ghi lúc quay
            parts.append((tl + start, l["wav"]))
            cues.append((tl + start, tl + start + l["dur"], l["sub"]))
            cur = start + l["dur"] + GAP
        s["dur"] = max(s["dur"], cur + TAIL)
        tl += s["dur"]
    total = tl

    # 4. Ghép hình
    segs = []
    for i, s in enumerate(sc):
        seg = OUT / f"seg{i}.mp4"
        if "png" in s:
            ff("-loop", "1", "-i", s["png"], "-t", f"{s['dur']:.2f}", "-vf", f"scale={W}:{H},format=yuv420p,fps=30", "-c:v", "libx264", "-crf", "20", seg)
        else:
            ff("-ss", f"{s['skip']:.2f}", "-i", s["clip"], "-vf", f"scale={W}:{H},fps=30,tpad=stop_mode=clone:stop_duration=30,format=yuv420p", "-t", f"{s['dur']:.2f}",
               "-c:v", "libx264", "-crf", "20", "-an", seg)
        segs.append(seg)
    (OUT / "segs.txt").write_text("".join(f"file '{p.name}'\n" for p in segs), encoding="utf8")
    ff("-f", "concat", "-safe", "0", "-i", OUT / "segs.txt", "-c", "copy", OUT / "video_noaudio.mp4")

    # 5. Ghép tiếng: đặt từng câu đúng thời điểm, rồi tăng một mức cố định về -16 LUFS
    inputs, filt = [], []
    for j, (st, wav) in enumerate(parts):
        inputs += ["-i", wav]
        filt.append(f"[{j}]adelay={int(st * 1000)}:all=1[a{j}]")
    mix = "".join(f"[a{j}]" for j in range(len(parts)))
    filt.append(f"{mix}amix=inputs={len(parts)}:normalize=0,apad=whole_dur={total:.2f}[mx]")
    ff(*inputs, "-filter_complex", ";".join(filt), "-map", "[mx]", "-ar", "48000", OUT / "voice_raw.wav")
    meas = subprocess.run(["ffmpeg", "-i", OUT / "voice_raw.wav", "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
    lufs = float([l for l in meas.splitlines() if l.strip().startswith("I:")][-1].split()[1])
    gain = -16 - lufs
    ff("-i", OUT / "voice_raw.wav", "-af", f"volume={gain:.2f}dB,alimiter=limit=0.95", OUT / "voice.wav")

    # 6. Phụ đề + video cuối
    with (OUT / "demo.srt").open("w", encoding="utf8") as f:
        for j, (a, b, text) in enumerate(cues, 1):
            f.write(f"{j}\n{srt_time(a)} --> {srt_time(b)}\n{text}\n\n")
    style = "FontName=Segoe UI,FontSize=20,PrimaryColour=&H00FFFFFF,OutlineColour=&H80000000,BorderStyle=3,Outline=1,Shadow=0,MarginV=40"
    srt = str(OUT / "demo.srt").replace("\\", "/").replace(":", "\\:")
    ff("-i", OUT / "video_noaudio.mp4", "-i", OUT / "voice.wav", "-vf", f"subtitles='{srt}':force_style='{style}'",
       "-c:v", "libx264", "-crf", "23", "-preset", "medium", "-c:a", "aac", "-b:a", "128k", "-shortest", OUT / "demo.mp4")
    speech = sum(l["dur"] for s in sc for l in s["lines"])
    print(f"ok: {OUT / 'demo.mp4'}  {total:.0f} giây, giọng đọc {speech / total:.0%} thời lượng, đường tiếng {lufs:.1f} → -16 LUFS")


if __name__ == "__main__":
    main()
