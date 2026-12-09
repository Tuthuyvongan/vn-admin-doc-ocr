"""Sinh báo cáo đồ án (DOCX + PDF) từ số liệu trong results/.

Chạy (Python có python-docx, matplotlib, playwright):  py -3.11 report/build_report.py
Ra: report/BaoCao_DoAn_OCR_VanBan.docx và .pdf, hình ở report/fig/
Số liệu đọc từ results/*.csv, results/det_metrics.json, results/speed.json: chạy eval xong là chạy lại file này.
"""
import csv
import html
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report/fig"
OUT = ROOT / "report/BaoCao_DoAn_OCR_VanBan"

# ---------- Thông tin trang bìa: điền vào đây ----------
INFO = {
    "ho_ten": "Bùi Nguyễn Anh Thư",
    "lop": "ML06",
    "thoi_gian": "Tháng 12 năm 2026",
    "github": "https://github.com/Tuthuyvongan/vn-admin-doc-ocr",
    "colab": "https://colab.research.google.com/github/Tuthuyvongan/vn-admin-doc-ocr/blob/main/deploy_colab.ipynb",
    "video": "[Link video trên Google Drive]",
    "drive": "https://drive.google.com/drive/folders/1n215Mc19zdao1txAtca24tz2JsKVpW2x?usp=drive_link",
}
RECS = [("tesseract", "Tesseract 5 (vie)"), ("paddle", "PaddleOCR latin"), ("vietocr", "VietOCR"), ("cascade", "Cascade")]
TRECS = [x for x in RECS if x[0] != "vietocr"]   # VietOCR đọc cả trang chỉ chấm trên dev (xem mục 4.3)
COLORS = {"tesseract": "#257de0", "paddle": "#f47230", "vietocr": "#00b894", "cascade": "#f2a600"}   # dataviz: 4 slot đầu, đã kiểm CVD


# ---------- Số liệu ----------
VBHN = "Văn bản hợp nhất"   # số và ngày nằm ở trang cuối, không có trên trang 1


def summary(rec, split, keep=lambda r: True):
    f = ROOT / f"results/preds_{rec}_{split}.csv"
    if not f.exists():
        return None
    rows = [r for r in csv.DictReader(f.open(encoding="utf-8-sig")) if keep(r)]
    n = len(rows)
    if not n:
        return None
    avg = lambda k: sum(float(r[k]) if k.startswith(("ty_", "sec")) else r[k] == "True" for r in rows) / n
    return {"n": n, "so": avg("so_ok"), "so_bare": avg("so_ok_bare"), "ngay": avg("ngay_ok"), "cer": avg("ty_cer"),
            "cer_bare": avg("ty_cer_bare"), "cer01": sum(float(r["ty_cer"]) < 0.1 for r in rows) / n, "sec": avg("sec"), "rows": rows}


def load_json(name):
    f = ROOT / f"results/{name}"
    return json.loads(f.read_text(encoding="utf8")) if f.exists() else None


TEST = {k: summary(k, "test") for k, _ in RECS}
TEST_NOVB = {k: summary(k, "test", lambda r: r["loai"] != VBHN) for k, _ in RECS}
DEV = {k: summary(k, "dev") for k, _ in RECS}
SPEED = load_json("speed.json") or {}
DET = load_json("det_metrics.json") or []
LABELS = [json.loads(l) for l in (ROOT / "data/labels.jsonl").open(encoding="utf8")] if (ROOT / "data/labels.jsonl").exists() else []


def pct(x):
    return "…" if x is None else f"{x * 100:.1f}%".replace(".", ",")


def num(x, d=3):
    return "…" if x is None else f"{x:.{d}f}".replace(".", ",")


def get(split, rec, key):
    s = {"test": TEST, "novb": TEST_NOVB, "dev": DEV}[split].get(rec)
    if key == "sec" and rec in SPEED:
        return SPEED[rec]
    return s[key] if s else None


# ---------- Hình ----------
def make_figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666"})
    FIG.mkdir(parents=True, exist_ok=True)

    # Hình 1: quy trình
    fig, ax = plt.subplots(figsize=(10, 2.3))
    ax.set_xlim(0, 10); ax.set_ylim(0, 2.3); ax.axis("off")
    steps = [("Ảnh / PDF\ntrang 1", "#efefef"), ("Cắt nửa\ntrên trang", "#efefef"), ("Tìm khung chữ\nPP-OCRv5 det", "#cce3fd"),
             ("Đọc chữ\nPaddle / Tesseract\n/ VietOCR", "#cce3fd"), ("Gom hàng\ntheo toạ độ", "#efefef"), ("Luật thể thức\nNĐ 30/2020", "#efefef"),
             ("Số ký hiệu\nNgày ban hành\nTrích yếu", "#fde7cf")]
    w, gap = 1.22, 0.2
    for i, (t, c) in enumerate(steps):
        x = 0.1 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0.45), w, 1.4, boxstyle="round,pad=0.02,rounding_size=0.12", fc=c, ec="#666666", lw=0.8))
        ax.text(x + w / 2, 1.15, t, ha="center", va="center", fontsize=9)
        if i < len(steps) - 1:
            ax.annotate("", (x + w + gap - 0.02, 1.15), (x + w + 0.02, 1.15), arrowprops={"arrowstyle": "-|>", "color": "#666666", "lw": 1})
    ax.text(0.1 + 2.5 * (w + gap) + w / 2, 0.15, "phần mô hình học sâu (tô xanh)", ha="center", fontsize=8.5, color="#666666")
    fig.savefig(FIG / "pipeline.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # Hình 2: so sánh các cấu hình trên tập test, mỗi chỉ số một ô (không dùng 2 trục)
    panels = [("so", "Số ký hiệu đúng (%)", True), ("ngay", "Ngày ban hành đúng (%)", True),
              ("cer", "Trích yếu CER (thấp là tốt)", False)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1))
    for ax, (k, title, is_pct) in zip(axes, panels):
        vals = [get("test", r, k) for r, _ in TRECS]
        xs = range(len(TRECS))
        ax.bar(xs, [v * (100 if is_pct else 1) if v is not None else 0 for v in vals], width=0.62,
               color=[COLORS[r] for r, _ in TRECS], edgecolor="white", linewidth=2)
        for x, v in zip(xs, vals):
            if v is not None:
                lab = pct(v) if is_pct else num(v, 1 if k == "sec" else 3)
                ax.text(x, v * (100 if is_pct else 1), lab, ha="center", va="bottom", fontsize=8.5, color="#191919")
        ax.set_title(title, fontsize=10, loc="left", color="#191919")
        ax.set_xticks(list(xs), [n.replace(" ", "\n", 1) for _, n in TRECS], fontsize=8)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
        if is_pct:
            ax.set_ylim(0, 105)
    fig.tight_layout()
    fig.savefig(FIG / "compare.png", dpi=200, bbox_inches="tight"); plt.close(fig)


# ---------- Nội dung ----------
def content():
    B = []
    h1 = lambda t: B.append(("h1", t))
    h2 = lambda t: B.append(("h2", t))
    p = lambda t: B.append(("p", t))
    ul = lambda items: B.append(("ul", items))
    table = lambda head, rows, cap: B.append(("table", head, rows, cap))
    img = lambda path, cap, w=16: B.append(("img", path, cap, w))

    n_all = len(LABELS)
    n_scan = sum(not l["co_lop_chu"] for l in LABELS)
    loai = Counter(l["loai"] for l in LABELS).most_common()
    n_dev = 100
    n_test = n_all - n_dev
    best = "cascade"

    h1("1. Giới thiệu bài toán")
    h2("1.1. Bối cảnh")
    p("Văn thư ở các cơ quan nhà nước hằng ngày nhận văn bản đến dưới dạng bản scan hoặc PDF có chữ ký số. Với mỗi văn bản, "
      "văn thư phải đăng ký vào sổ văn bản đến trên phần mềm quản lý văn bản, tức là nhập tay số ký hiệu, ngày ban hành, cơ quan "
      "ban hành và trích yếu. Việc nhập này lặp lại, dễ gõ sai số ký hiệu và tốn thời gian khi văn bản đến nhiều.")
    p("Theo Nghị định 30/2020/NĐ-CP về công tác văn thư, các thành phần này luôn nằm ở vị trí cố định trên trang đầu: số ký hiệu "
      "dưới tên cơ quan bên trái, địa danh và ngày tháng bên phải, tên loại văn bản và trích yếu ở giữa. Bố cục cố định này cho "
      "phép tách bài toán thành hai bước: tìm và đọc chữ trên trang (OCR), rồi dùng quy tắc thể thức để lấy đúng trường cần.")
    h2("1.2. Mục tiêu và phạm vi")
    p("Đồ án xây dựng hệ thống nhận ảnh trang 1 của văn bản hành chính và trả về ba trường: số ký hiệu, ngày ban hành, trích yếu. "
      "Bài toán thuộc nhóm text detection kết hợp text recognition theo yêu cầu đồ án. Các câu hỏi cần trả lời:")
    ul(["Mô hình đọc chữ nào phù hợp với văn bản tiếng Việt scan: PaddleOCR, Tesseract hay VietOCR?",
        "Có cách nào giữ độ chính xác của mô hình tốt nhất mà vẫn đủ nhanh để chạy trên CPU?",
        "Lỗi còn lại nằm ở bước nào: tìm khung, đọc chữ hay quy tắc trích trường?"])
    p("Phạm vi: văn bản của cơ quan trung ương đăng công khai trên Cổng thông tin điện tử Chính phủ; chỉ xử lý trang 1; "
      "chạy trên CPU, không dùng dịch vụ trả phí.")

    h1("2. Dữ liệu")
    h2("2.1. Nguồn và cách gán nhãn")
    p(f"Dữ liệu gồm {n_all} văn bản lấy từ vanban.chinhphu.vn bằng script crawl.py. Mỗi trang văn bản trên cổng có sẵn bảng "
      "thông tin: số ký hiệu, ngày ban hành, loại văn bản, cơ quan ban hành, trích yếu. Bảng này được dùng làm nhãn, nên không "
      "phải gán nhãn tay. Trang 1 của tệp PDF đính kèm được chuyển thành ảnh ở 200 DPI.")
    p("Dữ liệu chọn từ nguồn công khai để có thể đưa mã nguồn, ảnh mẫu và bản demo lên Internet mà không làm lộ thông tin cá nhân. "
      "Ảnh gốc không đưa vào kho mã; chạy lại crawl.py sẽ tải được đúng bộ dữ liệu.")
    h2("2.2. Đặc điểm")
    table(["Loại văn bản", "Số lượng"], [[k, str(v)] for k, v in loai] + [["Tổng", str(n_all)]], "Bảng 1. Phân bố loại văn bản")
    p(f"Có {n_scan}/{n_all} văn bản là bản scan, không có lớp chữ, nên bắt buộc phải OCR. Các yếu tố gây khó cho mô hình:")
    ul(["Khối chữ ký số của Cổng thông tin chèn ở đầu trang, chứa ngày giờ ký dễ nhầm với ngày ban hành.",
        "Dấu \"ĐẾN\" của văn thư đóng cạnh trích yếu, có chữ viết tay.",
        "Số văn bản và ngày ký thường được viết tay vào chỗ để trống trên mẫu in sẵn.",
        "Phần \"Căn cứ…\" bên dưới chứa nhiều số ký hiệu và ngày tháng của văn bản khác."])
    h2("2.3. Chia tập")
    p(f"{n_dev} văn bản đầu là tập dev, dùng để quan sát lỗi và chỉnh quy tắc trích trường. {n_test} văn bản còn lại là tập test, "
      "chỉ dùng để báo cáo kết quả cuối. Cách chia này tránh việc chỉnh quy tắc trên chính tập dùng để chấm, làm số liệu đẹp hơn thực tế.")

    h1("3. Phương pháp")
    img(FIG / "pipeline.png", "Hình 1. Quy trình xử lý", 16.5)
    h2("3.1. Tìm khung chữ (text detection)")
    p("Dùng PP-OCRv5_mobile_det của PaddleOCR, kiến trúc DBNet: mạng dự đoán bản đồ xác suất từng điểm ảnh là chữ, rồi lấy "
      "đường bao của vùng chữ làm khung. Hai tham số chính: box_thresh (ngưỡng giữ khung) và unclip_ratio (độ nới khung để không cắt "
      "mất nét chữ). Chỉ xử lý nửa trên trang vì ba trường cần lấy đều nằm ở đây; cách này giảm khoảng một nửa thời gian.")
    h2("3.2. Đọc chữ (text recognition)")
    p("Mỗi khung được nắn thẳng bằng phép biến đổi phối cảnh rồi đưa vào mô hình đọc chữ. Ba mô hình được so sánh trên cùng các khung:")
    table(["Mô hình", "Kiến trúc", "Ghi chú"], [
        ["PaddleOCR latin_PP-OCRv5_mobile_rec", "CNN + CTC", "Nhanh; bộ ký tự latin thiếu nhiều chữ tiếng Việt có dấu chồng"],
        ["Tesseract 5 + gói vie", "LSTM", "Công cụ phổ biến, hệ thống UseAICheckDocs đang dùng; làm mốc so sánh"],
        ["VietOCR vgg-transformer", "VGG19 + Transformer", "Huấn luyện cho tiếng Việt; weights chính thức từ GitHub của tác giả"],
    ], "Bảng 2. Các mô hình đọc chữ")
    h2("3.3. Gom hàng và trích trường")
    p("Khung chữ được xếp thành hàng theo toạ độ (đã bù góc nghiêng của trang). Quy tắc trích trường dựa trên thể thức Nghị định 30/2020:")
    ul(["Phần đầu trang tính từ đầu tới dòng tên loại văn bản, \"Kính gửi\" hoặc \"Căn cứ\". Số và ngày chỉ tìm trong phần này.",
        "Số ký hiệu: ô chữ có dạng số/năm/ký hiệu, ví dụ 16/2025/TT-BCT. Không dựa vào chữ \"Số:\" vì OCR hay đọc sai thành \"S6\", \"Só\".",
        "Ngày ban hành: mẫu \"ngày … tháng … năm …\" trong phần đầu trang.",
        "Trích yếu: các dòng ngay dưới tên loại văn bản, dừng ở \"Căn cứ\" hoặc dòng in hoa (chức danh); với công văn là đoạn sau \"V/v\". "
        "Tên loại so khớp gần đúng ở dạng bỏ dấu (độ giống từ 0,85), vì PaddleOCR hay bỏ hẳn chữ có dấu chồng: \"QUYẾT ĐỊNH\" "
        "đọc thành \"QUYÉT ĐNH\". Chữ trong dấu \"ĐẾN\" được bỏ qua."])
    h2("3.4. Chế độ cascade")
    p("VietOCR đọc đúng dấu nhưng chậm khi phải đọc mọi khung trên trang. Chế độ cascade cho PaddleOCR đọc toàn bộ trước, "
      "dùng kết quả đó chọn các khung cần đọc chính xác: ô có dấu \"/\" (ứng viên số ký hiệu), ô có \"ngày, tháng, năm\" ở đầu trang, khối \"V/v\" của công văn, dòng tên loại và các dòng trích yếu ngay dưới. Chỉ các khung này, thường từ 8 đến 13 khung, được đưa cho VietOCR đọc lại. "
      "Phần \"Căn cứ\" phía dưới chiếm phần lớn số khung nhưng không cần đọc chính xác.")

    h1("4. Đánh giá")
    h2("4.1. Chỉ số")
    ul(["Text detection: Precision, Recall, Hmean với ngưỡng IoU 0,5, ghép một-một khung dự đoán với khung nhãn. Nhãn khung lấy "
        "từ lớp chữ của các PDF có lớp chữ.",
        "Số ký hiệu, ngày ban hành: tỉ lệ đúng hoàn toàn (exact match). Số ký hiệu có thêm tỉ lệ đúng khi coi Đ và D là một, "
        "để tách lỗi mất dấu khỏi lỗi đọc sai số.",
        "Trích yếu: CER (Character Error Rate) = số phép sửa ký tự ít nhất để biến kết quả thành nhãn, chia cho độ dài nhãn; "
        "cắt ở 1. Kèm CER khi bỏ dấu và tỉ lệ văn bản có CER dưới 0,1.",
        "Thời gian xử lý một trang trên CPU."])
    h2("4.2. Kết quả tìm khung chữ")
    if DET:
        d0 = next((d for d in DET if d["box_thresh"] == 0.6 and d["unclip_ratio"] == 1.5), DET[0])
        bestd = max(DET, key=lambda d: d["hmean"])
        p(f"Chấm trên {d0['docs']} văn bản có lớp chữ, {d0['gt_lines']} dòng nhãn ở nửa trên trang. Với tham số mặc định "
          f"(box_thresh 0,6; unclip_ratio 1,5): Precision {num(d0['precision'])}, Recall {num(d0['recall'])}, Hmean {num(d0['hmean'])}.")
        table(["box_thresh", "unclip_ratio", "Precision", "Recall", "Hmean"],
              [[num(d["box_thresh"], 1), num(d["unclip_ratio"], 1), num(d["precision"]), num(d["recall"]), num(d["hmean"])] for d in DET],
              "Bảng 3. Text detection theo tham số (IoU ≥ 0,5)")
        p(f"Hmean cao nhất là {num(bestd['hmean'])} ở box_thresh {num(bestd['box_thresh'], 1)}, unclip_ratio {num(bestd['unclip_ratio'], 1)}. "
          "Một phần khung bị tính sai do khác cách cắt dòng giữa nhãn và mô hình: lớp chữ PDF hay tách một dòng thành nhiều đoạn, "
          "hoặc gộp hai cột cùng hàng, nên Hmean ở đây là cận dưới của chất lượng thật.")
    head = ["Cấu hình", "Số ký hiệu đúng", "Số KH (Đ=D)", "Ngày đúng", "Trích yếu CER", "CER < 0,1"]
    row_of = lambda split, r, name: [name, pct(get(split, r, "so")), pct(get(split, r, "so_bare")), pct(get(split, r, "ngay")),
                                     num(get(split, r, "cer")), pct(get(split, r, "cer01"))]
    h2("4.3. Tốc độ")
    table(["Cấu hình", "Giây/trang"], [[name, num(SPEED.get(r), 1)] for r, name in RECS],
          "Bảng 4. Thời gian xử lý một trang trên CPU")
    p(f"Đo trên {SPEED.get('n', '…')} văn bản, từng cấu hình chạy lần lượt khi máy không chạy việc khác; không tính lần nạp mô hình đầu tiên. "
      "VietOCR đọc toàn bộ nửa trang chậm hơn nhiều so với các cấu hình còn lại, vì mô hình Transformer giải mã từng ký tự và phải đọc "
      "cả phần \"Căn cứ\" dài phía dưới.")
    h2("4.4. Kết quả trên tập dev")
    table(head, [row_of("dev", r, name) for r, name in RECS], f"Bảng 5. Kết quả trên tập dev ({n_dev} văn bản, đủ bốn cấu hình)")
    p("Trên tập dev, VietOCR đọc cả trang và cascade cho kết quả gần như nhau, vì quy tắc trích trường chỉ dùng các hàng ở đầu trang "
      "và vùng trích yếu, đúng phần cascade cho VietOCR đọc lại. Do đó trên tập test chỉ chấm cascade, không chấm VietOCR đọc cả trang "
      "(tốn thêm hơn một giờ CPU mà không thêm thông tin).")
    h2("4.5. Kết quả trên tập test")
    table(head, [row_of("test", r, name) for r, name in TRECS], f"Bảng 6. Kết quả trên tập test ({n_test} văn bản)")
    img(FIG / "compare.png", "Hình 2. So sánh các cấu hình trên tập test", 16)

    n_vb = sum(r["loai"] == VBHN for r in (TEST["paddle"]["rows"] if TEST.get("paddle") else []))
    p(f"Tập test có {n_vb} văn bản hợp nhất, loại không có trong tập dev. Văn bản hợp nhất không ghi số và ngày ở trang 1 "
      "(hai thông tin này nằm ở phần xác thực cuối văn bản), và dưới tên loại là danh sách các văn bản được hợp nhất, nên quy tắc "
      "lấy cả danh sách đó vào trích yếu. Phát hiện này đến từ tập test nên quy tắc không được sửa theo; bảng dưới chỉ tách riêng "
      "để thấy kết quả trên các loại văn bản đúng phạm vi, áp dụng như nhau cho cả ba cấu hình.")
    rows = []
    for r, name in TRECS:
        rows.append([name, pct(get("novb", r, "so")), pct(get("novb", r, "so_bare")), pct(get("novb", r, "ngay")),
                     num(get("novb", r, "cer")), pct(get("novb", r, "cer01"))])
    table(["Cấu hình", "Số ký hiệu đúng", "Số KH (Đ=D)", "Ngày đúng", "Trích yếu CER", "CER < 0,1"], rows,
          f"Bảng 7. Kết quả trên tập test, trừ văn bản hợp nhất ({n_test - n_vb} văn bản)")
    p(f"Với trích yếu, Tesseract gần bằng cascade (CER {num(get('novb', 'tesseract', 'cer'))} so với {num(get('novb', best, 'cer'))}) "
      f"vì trích yếu in rõ, cỡ chữ lớn. Khác biệt nằm ở số và ngày: các chữ số này thường viết tay hoặc in nhỏ cạnh dấu, Tesseract "
      f"đọc đúng số ký hiệu {pct(get('novb', 'tesseract', 'so'))} và ngày {pct(get('novb', 'tesseract', 'ngay'))}, còn cascade đạt "
      f"{pct(get('novb', best, 'so'))} và {pct(get('novb', best, 'ngay'))}. PaddleOCR latin đọc số tốt khi coi Đ và D là một "
      f"({pct(get('novb', 'paddle', 'so_bare'))}), nhưng gần như không văn bản nào có trích yếu CER dưới 0,1 vì mất dấu.")
    if TEST.get(best):
        g = {}
        for r in TEST[best]["rows"]:
            g.setdefault(r["loai"], []).append(r)
        rows = [[k, str(len(v)), pct(sum(x["so_ok"] == "True" for x in v) / len(v)), pct(sum(x["ngay_ok"] == "True" for x in v) / len(v)),
                 num(sum(float(x["ty_cer"]) for x in v) / len(v))] for k, v in sorted(g.items(), key=lambda kv: -len(kv[1]))]
        table(["Loại văn bản", "Số văn bản", "Số ký hiệu đúng", "Ngày đúng", "Trích yếu CER"], rows,
              "Bảng 8. Cấu hình cascade theo loại văn bản (tập test)")

    h1("5. Phân tích lỗi")
    img(FIG / "sample_boxes.png", "Hình 3. Khung chữ PP-OCRv5 tìm được (xanh) và các ô chứa trường cần trích (cam)", 16)
    ex = DEV.get("paddle")
    exrows = []
    if ex:
        by = {k: {r["docid"]: r for r in (DEV[k]["rows"] if DEV.get(k) else [])} for k, _ in RECS}
        for d in ["212947", "212946", "212945"]:
            if d in by["paddle"]:
                exrows.append([by["paddle"][d]["ty_gt"]] + [by[k].get(d, {}).get("ty_pred", "…") for k, _ in RECS])
    if exrows:
        table(["Nhãn"] + [n for _, n in RECS], exrows, "Bảng 9. Trích yếu do từng cấu hình đọc ra (ví dụ từ tập dev)")
    p("Các nhóm lỗi chính quan sát được:")
    ul(["Lỗi đọc chữ lan sang bước trích trường. Khi dòng tên loại bị đọc sai, quy tắc không tìm được trích yếu và trả về rỗng. "
        "Ban đầu tên loại chỉ so khớp đúng từng chữ sau khi bỏ dấu. Đổi sang so khớp gần đúng làm CER trích yếu trên tập dev của "
        "Tesseract giảm từ 0,441 xuống 0,120 và của PaddleOCR từ 0,257 xuống 0,214, không phải thay mô hình.",
        "PaddleOCR latin xoá hẳn ký tự có dấu chồng: \"Bộ\" thành \"B\", \"chức\" thành \"chc\", và đọc \"Đ\" thành \"D\". "
        "Phần lớn chênh lệch giữa cột \"Số ký hiệu đúng\" và \"Số KH (Đ=D)\" đến từ lỗi này.",
        "Tesseract giữ được dấu nhưng sai dấu và sai ký tự trên ảnh scan nhiễu: \"Đôc lập\", \"TT\" thành \"U1\".",
        "VietOCR đọc đúng dấu nhưng đôi khi sinh thêm chữ ở cuối dòng (\"…cạnh tranh thuận\"), lỗi thường gặp của bộ giải mã "
        "Transformer, và đọc sai số viết tay (\"290\" thành \"230\") mà PaddleOCR lại đọc đúng.",
        "Ngày viết tay vào chỗ trống của mẫu in là nguyên nhân chính khiến ngày ban hành sai ở mọi cấu hình.",
        "Nghị quyết của Quốc hội ghi ngày thông qua ở cuối văn bản, không có ở trang đầu, nên nằm ngoài khả năng của cách làm hiện tại."])

    h1("6. Triển khai")
    p("Mô hình được đóng gói thành web app FastAPI gồm: API POST /api/read nhận ảnh JPG, PNG hoặc PDF; trang giao diện cho kéo thả "
      "tệp, xem khung chữ chồng lên ảnh và chép từng trường; tài liệu API tự sinh ở /docs. Giao diện cho chọn hai chế độ: PaddleOCR "
      "(nhanh) và VietOCR (chạy theo kiểu cascade).")
    p("Theo dõi vận hành: API GET /api/metrics trả số request, tỉ lệ lỗi và độ trễ p50, p95 của 200 request gần nhất; chân trang giao "
      "diện hiển thị các số này. Lỗi do tệp đầu vào (quá 10 MB, không phải ảnh) trả mã 413/415 kèm câu hướng dẫn; lỗi bên trong "
      "trả 500 với câu ngắn cho người dùng, chi tiết ghi vào log máy chủ.")
    p("Bản demo chạy trên Google Colab: notebook deploy_colab.ipynb tải mã từ GitHub, cài thư viện, chạy máy chủ và mở đường hầm "
      "Cloudflare để có địa chỉ công khai. Dockerfile đi kèm cho phép đưa lên HuggingFace Space hoặc máy chủ có Docker.")
    if (FIG / "ui.png").exists():
        img(FIG / "ui.png", "Hình 4. Giao diện web app", 16)

    h1("7. Hạn chế và hướng phát triển")
    ul(["Quy tắc trích trường được chỉnh trên văn bản trung ương; văn bản cấp tỉnh, cấp xã có thể khác chi tiết thể thức và cần kiểm tra thêm.",
        "Chưa tinh chỉnh (fine-tune) mô hình. Hướng tiếp: sinh văn bản giả theo thể thức Nghị định 30 với chữ viết tay ở chỗ số và ngày, "
        "dùng để fine-tune VietOCR cho số viết tay.",
        "Nhãn detection lấy từ lớp chữ PDF nên lệch cách tách dòng với mô hình; muốn số chính xác cần gán khung tay cho một tập nhỏ.",
        "Có thể thay Tesseract trong hệ thống UseAICheckDocs bằng chế độ cascade nếu kết quả giữ được trên văn bản của địa phương."])

    h1("8. Kết luận")
    p(f"Đồ án xây dựng được quy trình đọc số ký hiệu, ngày ban hành và trích yếu từ ảnh scan văn bản hành chính, chấm trên {n_test} "
      f"văn bản công khai chưa dùng để chỉnh quy tắc. Bước đọc chữ quyết định chất lượng: PaddleOCR latin nhanh nhưng mất chữ tiếng Việt, "
      f"VietOCR đọc đúng dấu nhưng chậm. Chế độ cascade đạt trích yếu CER {num(get('test', best, 'cer'))} và số ký hiệu đúng "
      f"{pct(get('test', best, 'so'))}, trong {num(get('test', best, 'sec'), 1)} giây mỗi trang trên CPU.")

    h1("Phụ lục. Sản phẩm nộp")
    table(["Sản phẩm", "Đường dẫn"], [
        ["Mã nguồn (GitHub)", INFO["github"]],
        ["Demo chạy trên Colab", INFO["colab"]],
        ["Báo cáo, dữ liệu, video (Google Drive)", INFO["drive"]],
    ], "Bảng 10. Đường dẫn sản phẩm")
    return B


# ---------- Trang bìa ----------
def cover_html():
    """Bìa A4 dựng bằng HTML: nền tím than có tia sáng, minh họa trang văn bản với khung nhận dạng, khối tiêu đề tím."""
    import math
    e = html.escape
    cx, cy = 300, 430
    rays = []
    for i in range(220):
        a = i / 220 * 2 * math.pi
        r1 = 190 + (i * 37 % 60)
        r2 = r1 + 90 + (i * 53 % 230)
        op = 0.10 + (i * 29 % 50) / 160
        col = "#7c83ff" if i % 3 else "#c084fc"
        rays.append(f'<line x1="{cx + r1 * math.cos(a):.1f}" y1="{cy + r1 * math.sin(a):.1f}" x2="{cx + r2 * math.cos(a):.1f}" '
                    f'y2="{cy + r2 * math.sin(a):.1f}" stroke="{col}" stroke-opacity="{op:.2f}" stroke-width="1"/>')
    dots = "".join(f'<circle cx="{(i * 97) % 794}" cy="{(i * 211) % 760}" r="{0.6 + (i % 3) * 0.5}" fill="#a5b4fc" '
                   f'fill-opacity="{0.15 + (i % 5) / 12:.2f}"/>' for i in range(160))
    waves = "".join(f'<path d="M -20 {980 + k * 9} C 200 {900 + k * 14}, 420 {1080 - k * 6}, 820 {930 + k * 11}" '
                    f'fill="none" stroke="#8b5cf6" stroke-opacity="{0.10 + k / 60:.2f}" stroke-width="1.2"/>' for k in range(14))
    # trang văn bản thu nhỏ, các khung nhận dạng
    lines = [(-100, -120, 80), (20, -120, 90), (-95, -90, 60), (20, -90, 90), (-20, -45, 80), (-70, -25, 150), (-60, -5, 130),
             (-110, 30, 220), (-110, 50, 220), (-110, 70, 180), (-110, 95, 220), (-110, 115, 200)]
    doc_svg = "".join(f'<rect x="{cx + x}" y="{cy + y}" width="{w}" height="11" rx="2" fill="#2dd4bf" fill-opacity=".14" '
                      f'stroke="{"#fbbf24" if k in (2, 3, 5, 6) else "#2dd4bf"}" stroke-width="1.3"/>' for k, (x, y, w) in enumerate(lines))
    return f"""<!doctype html><html lang="vi"><meta charset="utf-8"><style>
    @page {{ size: A4; margin: 0; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; width: 794px; height: 1123px; overflow: hidden; font-family: 'Segoe UI', Arial, sans-serif; color: #eef0ff;
           background: radial-gradient(ellipse at 38% 38%, #1c1a5e 0%, #110f3d 45%, #0a0826 100%); position: relative; }}
    svg.bg {{ position: absolute; inset: 0; }}
    .brand {{ position: absolute; top: 58px; right: 60px; text-align: right; }}
    .brand b {{ display: block; font-size: 25px; letter-spacing: .14em; font-weight: 700; }}
    .brand span {{ font-size: 11.5px; letter-spacing: .18em; color: #c7cbff; }}
    .box {{ position: absolute; left: 70px; right: 60px; top: 655px; padding: 34px 40px 30px; background: rgba(81, 70, 229, .92);
           box-shadow: 0 0 60px rgba(124, 131, 255, .35); }}
    .box:before, .box:after {{ content: ""; position: absolute; left: 12%; right: 12%; height: 2px;
           background: linear-gradient(90deg, transparent, #e0e7ff, transparent); }}
    .box:before {{ top: -1px; }} .box:after {{ bottom: -1px; }}
    .kind {{ font-size: 17px; font-weight: 300; letter-spacing: .22em; margin: 0 0 12px; color: #e0e7ff; }}
    h1 {{ margin: 0; font-size: 37px; line-height: 1.16; font-weight: 800; letter-spacing: -.005em; text-wrap: balance; }}
    .sub {{ margin: 14px 0 0; font-size: 16px; font-style: italic; color: #e0e7ff; }}
    .who {{ position: absolute; left: 70px; top: 985px; font-size: 15px; line-height: 1.75; color: #c7cbff; }}
    .who b {{ color: #fff; font-weight: 600; }}
    .when {{ position: absolute; right: 60px; bottom: 52px; font-size: 15px; color: #c7cbff; }}
    </style><body>
    <svg class="bg" width="794" height="1123" viewBox="0 0 794 1123">
      <defs><radialGradient id="g" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#6366f1" stop-opacity=".35"/>
      <stop offset="1" stop-color="#6366f1" stop-opacity="0"/></radialGradient></defs>
      {dots}
      <circle cx="{cx}" cy="{cy}" r="330" fill="url(#g)"/>
      {''.join(rays)}
      <circle cx="{cx}" cy="{cy}" r="185" fill="none" stroke="#60a5fa" stroke-opacity=".55" stroke-width="10" stroke-dasharray="60 14 120 10 30 18"/>
      <circle cx="{cx}" cy="{cy}" r="168" fill="none" stroke="#a78bfa" stroke-opacity=".35" stroke-width="3"/>
      <rect x="{cx - 125}" y="{cy - 150}" width="250" height="300" rx="6" fill="#f8fafc" fill-opacity=".07" stroke="#c7d2fe" stroke-opacity=".7" stroke-width="1.5"/>
      {doc_svg}
      {waves}
    </svg>
    <div class="brand"><b>CYBERSOFT ACADEMY</b><span>MACHINE &amp; DEEP LEARNING 06</span></div>
    <div class="box"><p class="kind">BÁO CÁO ĐỒ ÁN CUỐI KHÓA</p>
      <h1>Đọc số ký hiệu, ngày ban hành và trích yếu từ ảnh scan văn bản hành chính</h1>
      <p class="sub">Text detection và text recognition với PaddleOCR, Tesseract, VietOCR</p></div>
    <div class="who">Học viên&nbsp;&nbsp;<b>{e(INFO['ho_ten'])}</b><br>Lớp&nbsp;&nbsp;<b>{e(INFO['lop'])}</b></div>
    <div class="when">{e(INFO['thoi_gian'])}</div>
    </body></html>"""


def make_cover():
    """Ra report/fig/cover.png (chèn DOCX) và cover.pdf tạm (ghép vào đầu PDF)."""
    from playwright.sync_api import sync_playwright
    tmp = FIG / "cover.html"
    tmp.write_text(cover_html(), encoding="utf8")
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="msedge")
        try:
            pg = b.new_page(viewport={"width": 794, "height": 1123}, device_scale_factor=3)
            pg.goto(tmp.as_uri())
            pg.screenshot(path=str(FIG / "cover.png"))
            pg.pdf(path=str(FIG / "cover.pdf"), width="210mm", height="297mm", print_background=True,
                   margin={"top": "0", "bottom": "0", "left": "0", "right": "0"})
        finally:
            b.close()
    tmp.unlink()


# ---------- Xuất DOCX ----------
def to_docx(blocks, path):
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    doc = Document()
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21)
    sec.top_margin, sec.bottom_margin, sec.left_margin, sec.right_margin = Cm(2), Cm(2), Cm(3), Cm(2)
    for sname in ["Normal", "Heading 1", "Heading 2", "List Bullet", "Caption"]:
        st = doc.styles[sname]
        st.font.name = "Times New Roman"
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        st.font.color.rgb = RGBColor(0, 0, 0)
    doc.styles["Normal"].font.size = Pt(13)
    doc.styles["Normal"].paragraph_format.space_after = Pt(6)
    doc.styles["Normal"].paragraph_format.line_spacing = 1.2
    doc.styles["Heading 1"].font.size = Pt(15)
    doc.styles["Heading 2"].font.size = Pt(13.5)

    def red_if_placeholder(run, text):
        if text.startswith("["):
            run.font.color.rgb = RGBColor(0xC0, 0, 0)

    # trang bìa: ảnh tràn trang, section riêng không lề, không số trang
    from docx.enum.section import WD_SECTION
    sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Cm(0)
    sec.header_distance = sec.footer_distance = Cm(0)
    sec.different_first_page_header_footer = True
    para = doc.paragraphs[0] if doc.paragraphs else doc.add_paragraph()
    para.paragraph_format.space_after = Pt(0); para.paragraph_format.line_spacing = 1
    para.add_run().add_picture(str(FIG / "cover.png"), width=Cm(21), height=Cm(29.6))
    body = doc.add_section(WD_SECTION.NEW_PAGE)
    body.top_margin, body.bottom_margin, body.left_margin, body.right_margin = Cm(2), Cm(2), Cm(3), Cm(2)
    body.header_distance = body.footer_distance = Cm(1.2)
    body.different_first_page_header_footer = False
    body.footer.is_linked_to_previous = False
    pg = body._sectPr.makeelement(qn("w:pgNumType"), {qn("w:start"): "1"}); body._sectPr.append(pg)

    for b in blocks:
        kind = b[0]
        if kind in ("h1", "h2"):
            doc.add_heading(b[1], level=1 if kind == "h1" else 2)
        elif kind == "p":
            para = doc.add_paragraph(b[1]); para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            para.paragraph_format.first_line_indent = Cm(1)
        elif kind == "ul":
            for it in b[1]:
                para = doc.add_paragraph(it, style="List Bullet"); para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        elif kind == "table":
            _, head, rows, cap = b
            c = doc.add_paragraph(cap, style="Caption"); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
            t = doc.add_table(rows=1, cols=len(head)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
            for i, h in enumerate(head):
                cell = t.rows[0].cells[i]; cell.text = ""
                r = cell.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(11)
            for row in rows:
                cells = t.add_row().cells
                for i, v in enumerate(row):
                    cells[i].text = ""
                    r = cells[i].paragraphs[0].add_run(v); r.font.size = Pt(11); red_if_placeholder(r, v)
            doc.add_paragraph()
        elif kind == "img":
            _, ipath, cap, w = b
            if Path(ipath).exists():
                para = doc.add_paragraph(); para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                para.add_run().add_picture(str(ipath), width=Cm(min(w, 16)))
                c = doc.add_paragraph(cap, style="Caption"); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    # số trang ở chân trang
    fp = doc.sections[-1].footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = fp.add_run()
    for tag, text in [("begin", None), (None, "PAGE"), ("end", None)]:
        if tag:
            el = run._r.makeelement(qn("w:fldChar"), {qn("w:fldCharType"): tag}); run._r.append(el)
        else:
            el = run._r.makeelement(qn("w:instrText"), {}); el.text = text; run._r.append(el)
    doc.save(path)


# ---------- Xuất HTML → PDF ----------
def to_pdf(blocks, path):
    e = html.escape
    ph = lambda s: f'<span class="ph">{e(s)}</span>' if s.startswith("[") else e(s)
    parts = []
    for b in blocks:
        kind = b[0]
        if kind == "h1":
            parts.append(f"<h2>{e(b[1])}</h2>")
        elif kind == "h2":
            parts.append(f"<h3>{e(b[1])}</h3>")
        elif kind == "p":
            parts.append(f"<p>{e(b[1])}</p>")
        elif kind == "ul":
            parts.append("<ul>" + "".join(f"<li>{e(i)}</li>" for i in b[1]) + "</ul>")
        elif kind == "table":
            _, head, rows, cap = b
            parts.append(f'<p class="cap">{e(cap)}</p><table class="t"><tr>' + "".join(f"<th>{e(h)}</th>" for h in head) + "</tr>"
                         + "".join("<tr>" + "".join(f"<td>{ph(v)}</td>" for v in r) + "</tr>" for r in rows) + "</table>")
        elif kind == "img":
            _, p, cap, w = b
            if Path(p).exists():
                parts.append(f'<figure><img src="{Path(p).as_uri()}" style="width:{w}cm;max-width:100%"><figcaption>{e(cap)}</figcaption></figure>')
    doc = f"""<!doctype html><html lang="vi"><meta charset="utf-8"><style>
    @page {{ size: A4; margin: 2cm 2cm 2cm 3cm; }}
    body {{ font: 13pt/1.45 "Times New Roman", serif; color: #000; }}
    .cover p {{ text-indent: 0; }}
    .cover {{ text-align: center; height: 25cm; page-break-after: always; display: flex; flex-direction: column; }}
    .org {{ font-weight: bold; font-size: 13.5pt; margin: 0; }}
    .kind {{ font-weight: bold; font-size: 20pt; margin: 5cm 0 0.5cm; }}
    .title {{ font-size: 16pt; margin: 0 0 0.3cm; }}
    .subt {{ margin: 0; }}
    .who {{ margin: 3cm auto 0; text-align: left; border: 0; }}
    .who td {{ padding: 2px 8px; border: 0; }}
    .when {{ margin-top: auto; font-style: italic; }}
    h2 {{ font-size: 15pt; margin: 18pt 0 6pt; page-break-after: avoid; }}
    h3 {{ font-size: 13.5pt; margin: 12pt 0 4pt; page-break-after: avoid; }}
    p {{ text-align: justify; text-indent: 1cm; margin: 0 0 6pt; }}
    li {{ text-align: justify; margin-bottom: 3pt; }}
    .cap {{ text-indent: 0; text-align: center; font-style: italic; margin: 10pt 0 4pt; page-break-after: avoid; }}
    table.t {{ border-collapse: collapse; margin: 0 auto 10pt; font-size: 11pt; page-break-inside: avoid; }}
    table.t th, table.t td {{ border: 1px solid #000; padding: 3px 6px; vertical-align: top; }}
    table.t th {{ background: #f0f0f0; }}
    figure {{ margin: 10pt 0; text-align: center; page-break-inside: avoid; }}
    figcaption {{ font-style: italic; margin-top: 4pt; }}
    .ph {{ color: #c00000; }}
    </style><body>{''.join(parts)}</body></html>"""
    tmp = path.with_suffix(".html")
    tmp.write_text(doc, encoding="utf8")
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="msedge")
        pg = b.new_page()
        pg.goto(tmp.as_uri())
        pg.pdf(path=str(path), format="A4", display_header_footer=True, header_template="<span></span>",
               footer_template='<div style="width:100%;text-align:center;font-size:10pt;font-family:Times New Roman">'
                               '<span class="pageNumber"></span></div>',
               margin={"top": "2cm", "bottom": "2cm", "left": "3cm", "right": "2cm"})
        b.close()
    tmp.unlink()
    import fitz   # ghép trang bìa vào đầu
    out = fitz.open(FIG / "cover.pdf"); out.insert_pdf(fitz.open(path)); body_bytes = out.tobytes(); out.close()
    path.write_bytes(body_bytes)


if __name__ == "__main__":
    make_figures()
    make_cover()
    blocks = content()
    to_docx(blocks, OUT.with_suffix(".docx"))
    to_pdf(blocks, OUT.with_suffix(".pdf"))
    print("ok:", OUT.with_suffix(".docx"), OUT.with_suffix(".pdf"))
