"""
Rebuilds the presentation files from sunum.html:
    sunum.pdf          - printed with headless Microsoft Edge (16:9 pages)
    BYM303_Sunum.pptx  - one full-slide image per page + speaker notes from konusmaci_notlari.md

    python sunum/build_sunum.py
"""
import io
import os
import re
import subprocess

import pymupdf
from pptx import Presentation
from pptx.util import Emu

HERE = os.path.dirname(os.path.abspath(__file__))
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def main():
    html = os.path.join(HERE, "sunum.html")
    pdf = os.path.join(HERE, "sunum.pdf")
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=8000",
                    f"--print-to-pdf={pdf}", "file:///" + html.replace("\\", "/")], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    text = open(os.path.join(HERE, "konusmaci_notlari.md"), encoding="utf-8").read()
    notes = {int(n): body.strip() for n, body in re.findall(r"## Slayt (\d+)\n(.*?)(?=\n## Slayt|\Z)", text, re.S)}

    prs = Presentation()
    prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)  # 16:9
    doc = pymupdf.open(pdf)
    for i, page in enumerate(doc, 1):
        png = page.get_pixmap(dpi=144).tobytes("png")
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        slide.shapes.add_picture(io.BytesIO(png), 0, 0, prs.slide_width, prs.slide_height)
        if notes.get(i):
            slide.notes_slide.notes_text_frame.text = notes[i]
    prs.core_properties.title = "BYM303 – CIFAR-10 Zaman, Bellek, Enerji ve Performans Analizi"
    prs.save(os.path.join(HERE, "BYM303_Sunum.pptx"))
    print(f"{len(doc)} slides -> sunum.pdf, BYM303_Sunum.pptx")


if __name__ == "__main__":
    main()
