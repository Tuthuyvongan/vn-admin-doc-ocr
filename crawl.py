"""Gom văn bản công khai từ vanban.chinhphu.vn: ảnh trang 1 + nhãn lấy từ metadata của trang.

Chạy:  python crawl.py 212900 300        (docid bắt đầu, số văn bản; đi lùi theo docid)
Ra:    data/images/<docid>.png   ảnh trang 1, 200 DPI
       data/labels.jsonl         mỗi dòng: docid, so_ky_hieu, ngay, loai, co_quan, trich_yeu, pdf, co_lop_chu
"""
import html
import json
import re
import sys
import time
from pathlib import Path

import pymupdf
import requests

OUT = Path(__file__).parent / "data"
IMG = OUT / "images"
LABELS = OUT / "labels.jsonl"
URL = "https://vanban.chinhphu.vn/?pageid=27160&docid={}"
FIELDS = {"Số ký hiệu": "so_ky_hieu", "Ngày ban hành": "ngay", "Loại văn bản": "loai",
          "Cơ quan ban hành": "co_quan", "Trích yếu": "trich_yeu"}
s = requests.Session()
s.headers["User-Agent"] = "Mozilla/5.0 (course project crawler)"


def parse(page_html):
    lines = [html.unescape(l).strip() for l in re.sub(r"<[^>]+>", "\n", page_html).splitlines()]
    lines = [l for l in lines if l]
    meta = {}
    for i, l in enumerate(lines[:-1]):
        if l in FIELDS and FIELDS[l] not in meta:   # lấy lần xuất hiện đầu, phần sau là menu lọc
            meta[FIELDS[l]] = lines[i + 1]
    m = re.search(r'https://datafiles\.chinhphu\.vn/cpp/files/vbpq/[^"]+?\.pdf', page_html)
    meta["pdf"] = m.group(0) if m else None
    return meta


def main(start, count):
    IMG.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["docid"] for l in LABELS.open(encoding="utf8")} if LABELS.exists() else set()
    got, docid = 0, start
    while got < count and docid > start - count * 5:
        docid -= 1
        if docid in done:
            continue
        try:
            meta = parse(s.get(URL.format(docid), timeout=30).text)
            if not meta["pdf"] or "so_ky_hieu" not in meta or "trich_yeu" not in meta:
                continue
            doc = pymupdf.open(stream=s.get(meta["pdf"], timeout=60).content, filetype="pdf")
            page = doc[0]
            # PDF ký số luôn có vài dòng chữ ký; trên 300 ký tự mới tính là có lớp chữ thật
            meta["co_lop_chu"] = len(page.get_text()) > 300
            page.get_pixmap(dpi=200).save(IMG / f"{docid}.png")
        except Exception as e:   # mạng chập chờn, PDF hỏng: bỏ qua, chạy lại sẽ thử tiếp
            print(docid, "lỗi:", e)
            continue
        finally:
            time.sleep(1)        # lịch sự với máy chủ
        with LABELS.open("a", encoding="utf8") as f:
            f.write(json.dumps({"docid": docid, **meta}, ensure_ascii=False) + "\n")
        got += 1
        print(f"{got}/{count} {docid} {meta['so_ky_hieu']} scan={not meta['co_lop_chu']}")


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
