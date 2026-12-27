"""Сборка pres.odp из шаблона ИТМО.

Запуск: .venv/bin/python create_presentation.py
"""
from __future__ import annotations

import copy
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_ODP = ROOT / "Шаблон презентации_ИТМО_на русском языке.pptx.odp"
BUILD_DIR = Path(tempfile.gettempdir()) / "pres_build"
BUILD_DIR.mkdir(parents=True, exist_ok=True)

WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK = RGBColor(0x22, 0x22, 0x22)
GRAY = RGBColor(0x66, 0x66, 0x66)
LIGHT = RGBColor(0xDD, 0xDD, 0xDD)
BLUE = RGBColor(0x00, 0x5C, 0xA8)
RED = RGBColor(0xC0, 0x39, 0x2B)
PURPLE = RGBColor(0x7B, 0x2F, 0xBE)
CYAN = RGBColor(0x00, 0xAE, 0xEF)
FONT = "Arial"


def convert_template() -> Path:
    """ODP -> PPTX, чтобы python-pptx мог редактировать шаблон."""
    out = BUILD_DIR / (TEMPLATE_ODP.name + ".pptx")
    if out.exists():
        return out
    if not TEMPLATE_ODP.exists():
        raise FileNotFoundError(f"Шаблон не найден: {TEMPLATE_ODP}")
    subprocess.run(
        ["soffice", "--headless", "--convert-to", "pptx",
         str(TEMPLATE_ODP), "--outdir", str(BUILD_DIR)],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    # LibreOffice добавляет .pptx к имени: "....odp.pptx"
    for p in BUILD_DIR.glob("*.pptx"):
        if p.name.startswith(TEMPLATE_ODP.stem):
            return p
    raise FileNotFoundError("Не удалось конвертировать шаблон в PPTX")


def duplicate_slide(prs: Presentation, source, drop_pictures: bool = True):
    """Копия слайда с сохранением дизайна."""
    dst = prs.slides.add_slide(source.slide_layout)
    for shp in list(dst.shapes):
        shp._element.getparent().remove(shp._element)
    for shp in source.shapes:
        el = copy.deepcopy(shp._element)
        if drop_pictures and el.tag == qn("p:pic"):
            continue
        dst.shapes._spTree.insert_element_before(el, "p:extLst")
    return dst


def delete_slides(prs: Presentation, indices: list[int]) -> None:
    sld_ids = list(prs.slides._sldIdLst)
    for idx in sorted(indices, reverse=True):
        el = sld_ids[idx]
        prs.part.drop_rel(el.rId)
        prs.slides._sldIdLst.remove(el)


def reorder_slides(prs: Presentation, ordered) -> None:
    # slide_id нужно прочитать до очистки sldIdLst: после удаления элементов
    # python-pptx не может найти part по id.
    order_ids = [slide.slide_id for slide in ordered]
    sld_ids = list(prs.slides._sldIdLst)
    by_id = {el.id: el for el in sld_ids}
    for el in sld_ids:
        prs.slides._sldIdLst.remove(el)
    for sid in order_ids:
        prs.slides._sldIdLst.append(by_id[sid])


def _bullet(p) -> None:
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", "150000")
    pPr.set("indent", "-150000")
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum", "a:buFont", "a:buClr"):
        for e in pPr.findall(qn(tag)):
            pPr.remove(e)
    bu_font = etree.SubElement(pPr, qn("a:buFont"))
    bu_font.set("typeface", "Arial")
    bu_char = etree.SubElement(pPr, qn("a:buChar"))
    bu_char.set("char", "•")


def set_paragraphs(shape, paragraphs, align=PP_ALIGN.LEFT,
                   anchor=MSO_ANCHOR.TOP, margins=None) -> None:
    """paragraphs: список dict(text,size,bold,color,bullet,space_after,italic)."""
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    if margins:
        tf.margin_left = Inches(margins[0])
        tf.margin_right = Inches(margins[1])
        tf.margin_top = Inches(margins[2])
        tf.margin_bottom = Inches(margins[3])
    for i, spec in enumerate(paragraphs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = spec["text"]
        p.alignment = align
        p.space_after = Pt(spec.get("space_after", 5))
        if spec.get("bullet"):
            _bullet(p)
        for run in p.runs:
            run.font.name = FONT
            run.font.size = Pt(spec.get("size", 14))
            run.font.bold = spec.get("bold", False)
            run.font.italic = spec.get("italic", False)
            run.font.color.rgb = spec.get("color", DARK)


def title_shape(slide):
    for sh in slide.shapes:
        if sh.is_placeholder and sh.placeholder_format.type == 1:
            return sh
    raise RuntimeError("title placeholder not found")


def set_title(slide, text: str, color=DARK, size=22) -> None:
    set_paragraphs(title_shape(slide), [
        {"text": text, "size": size, "bold": True, "color": color},
    ])


def body_shapes(slide):
    return [sh for sh in slide.shapes
            if sh.is_placeholder and sh.placeholder_format.type == 7]


def pics(slide):
    return [sh for sh in slide.shapes if sh._element.tag == qn("p:pic")]


def drop_pics(slide) -> None:
    for sh in pics(slide):
        sh._element.getparent().remove(sh._element)


def add_picture_fit(slide, path: Path, box, border=GRAY, border_pt=1.0):
    """Вписывает картинку в прямоугольник с сохранением пропорций."""
    x, y, w, h = box
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(w / iw, h / ih)
    nw, nh = int(iw * scale), int(ih * scale)
    left = int(x + (w - nw) / 2)
    top = int(y + (h - nh) / 2)
    pic = slide.shapes.add_picture(str(path), left, top, nw, nh)
    pic.line.color.rgb = border
    pic.line.width = Pt(border_pt)
    return pic


def add_textbox(slide, left, top, width, height, paragraphs,
                align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(left, top, width, height)
    set_paragraphs(box, paragraphs, align=align, anchor=anchor)
    return box


def add_source_note(slide, text, color=GRAY, top=5.40, size=6.8, left=0.55):
    add_textbox(
        slide, Inches(left), Inches(top), Inches(9.2 - left), Inches(0.16),
        [{"text": text, "size": size, "color": color}],
    )


def fill_title_slide(slide) -> None:
    set_paragraphs(title_shape(slide), [
        {"text": "От U-Net к UDT:", "size": 32, "bold": True, "color": WHITE},
        {"text": "слияние токенов в диффузии", "size": 32, "bold": True, "color": WHITE},
    ], align=PP_ALIGN.CENTER)
    add_textbox(slide, Inches(1.0), Inches(3.98), Inches(8.0), Inches(0.40), [
        {"text": "Курсовая работа по диффузионным моделям",
         "size": 16, "color": WHITE, "bold": False},
    ], align=PP_ALIGN.CENTER)
    add_textbox(slide, Inches(1.0), Inches(4.38), Inches(8.0), Inches(0.32), [
        {"text": "Выполнил: ФИО, группа ________",
         "size": 12, "color": LIGHT},
    ], align=PP_ALIGN.CENTER)
    add_textbox(slide, Inches(1.0), Inches(4.68), Inches(8.0), Inches(0.32), [
        {"text": "Научный руководитель: ________",
         "size": 12, "color": LIGHT},
    ], align=PP_ALIGN.CENTER)
    add_textbox(slide, Inches(1.0), Inches(5.04), Inches(8.0), Inches(0.28), [
        {"text": "ИТМО · 2026", "size": 10.5, "color": RGBColor(0xBB, 0xBB, 0xBB)},
    ], align=PP_ALIGN.CENTER)


def fill_plan(slide) -> None:
    set_title(slide, "План", color=WHITE)
    set_paragraphs(body_shapes(slide)[0], [
        {"text": "От U-Net к диффузионным трансформерам: U-Net → DDPM → DiT/U-DiT → UDT",
         "size": 15.5, "bullet": True, "space_after": 9},
        {"text": "U-Net: сегментация Oxford-IIIT Pet — архитектура и результаты",
         "size": 15.5, "bullet": True, "space_after": 9},
        {"text": "DDPM: генерация на CIFAR-10 — архитектура и результаты",
         "size": 15.5, "bullet": True, "space_after": 9},
        {"text": "DiT и U-DiT: обзор архитектур; запуски — в работе",
         "size": 15.5, "bullet": True, "space_after": 9},
        {"text": "UDT: token merging — гипотезы H1/H2, устойчивость и репликация",
         "size": 15.5, "bullet": True, "space_after": 0},
    ])


def fill_unet_arch(slide) -> None:
    set_title(slide, "U-Net: архитектура", color=WHITE)
    drop_pics(slide)
    add_picture_fit(slide, ROOT / "out" / "unet_arch.png",
                    (Inches(0.50), Inches(1.02), Inches(5.04), Inches(4.20)),
                    border=WHITE, border_pt=4)
    set_paragraphs(body_shapes(slide)[0], [
        {"text": "U-образная схема: encoder → bottleneck → decoder",
         "size": 11.5, "bullet": True, "space_after": 6},
        {"text": "DoubleConv: Conv 3×3 → BN → ReLU (×2); Down: MaxPool 2×2; Up: ConvTranspose 2×2 + concat",
         "size": 11.5, "bullet": True, "space_after": 6},
        {"text": "depth=3, каналы 64→128→256; вход RGB 128×128, выход 3 класса trimap",
         "size": 11.5, "bullet": True, "space_after": 6},
        {"text": "Оригинал (2015): 1→2 канала, 64→1024, valid-conv; здесь RGB→3 класса, 64→256, same-padding + BN",
         "size": 11.5, "bullet": True, "space_after": 6},
        {"text": "Loss: CrossEntropy; AdamW; метрика IoU",
         "size": 11.5, "bullet": True, "space_after": 0},
    ])
    add_source_note(slide, "[1] Ronneberger et al., MICCAI 2015 · arXiv:1505.04597",
                    color=WHITE, top=5.30)


def fill_unet_results(slide) -> None:
    set_title(slide, "U-Net: обучение и результаты")
    drop_pics(slide)
    add_picture_fit(slide, ROOT / "out" / "unet_val_results.png",
                    (Inches(0.50), Inches(1.03), Inches(2.77), Inches(2.06)),
                    border=RGBColor(0xDD, 0xDD, 0xDD), border_pt=0.75)
    add_picture_fit(slide, ROOT / "out" / "unet_examples_trim.png",
                    (Inches(0.50), Inches(3.21), Inches(2.77), Inches(2.06)),
                    border=RGBColor(0xDD, 0xDD, 0xDD), border_pt=0.75)
    set_paragraphs(body_shapes(slide)[0], [
        {"text": "Данные: Oxford-IIIT Pet, trimap (3 класса), resize 128×128, split 80/20",
         "size": 13.5, "bullet": True, "space_after": 8},
        {"text": "26 эпох, batch 64, AdamW, CrossEntropy; early stopping по val loss",
         "size": 13.5, "bullet": True, "space_after": 8},
        {"text": "Лучший чекпоинт: val loss 0.344, IoU 0.705 (эпоха 22)",
         "size": 13.5, "bullet": True, "space_after": 8},
        {"text": "Примеры: силуэт животного выделяется уверенно; ошибки — на границах и мелких деталях",
         "size": 13.5, "bullet": True, "space_after": 8},
        {"text": "Код: src/diffusion_models/u-net/ (unet.py, model.py, train.py)",
         "size": 13.5, "bullet": True, "space_after": 0},
    ])


def fill_ddpm_arch(slide) -> None:
    set_title(slide, "DDPM: архитектура и обучение")
    clear_slide(slide)
    add_picture_fit(
        slide, ROOT / "experiments/udt_merging/results/figs/ddpm_formulas.png",
        (Inches(0.70), Inches(1.16), Inches(8.6), Inches(2.38)),
        border=WHITE, border_pt=0,
    )
    add_textbox(slide, Inches(0.80), Inches(3.76), Inches(8.4), Inches(1.05), [
        {"text": "Denoiser U-Net ε_θ(x_t, t): depth=3, base=64, time embedding 128, skip-connections",
         "size": 10.5, "bullet": True, "space_after": 4},
        {"text": "1000 шагов; AdamW, lr=2×10⁻⁴, EMA весов; CIFAR-10 32×32",
         "size": 10.5, "bullet": True, "space_after": 4},
        {"text": "Сеть предсказывает шум ε, а не само изображение.",
         "size": 10.5, "bullet": True, "space_after": 0},
    ])
    add_source_note(slide, "[2] Ho et al., NeurIPS 2020 · arXiv:2006.11239",
                    top=4.88, left=0.80)


def fill_ddpm_results(slide) -> None:
    set_title(slide, "DDPM: результаты")
    drop_pics(slide)
    boxes = [
        (Inches(0.51), Inches(1.03), Inches(2.82), Inches(2.06)),
        (Inches(3.52), Inches(1.03), Inches(2.82), Inches(2.06)),
        (Inches(6.54), Inches(1.03), Inches(2.82), Inches(2.06)),
    ]
    add_picture_fit(slide, ROOT / "out" / "ddpm_loss.png", boxes[0],
                    border=RGBColor(0xDD, 0xDD, 0xDD), border_pt=0.75)
    add_picture_fit(slide, ROOT / "out" / "ddpm_samples.png", boxes[1],
                    border=RGBColor(0xDD, 0xDD, 0xDD), border_pt=0.75)
    add_picture_fit(slide, ROOT / "out" / "ddpm_reconstruction_trim.png", boxes[2],
                    border=RGBColor(0xDD, 0xDD, 0xDD), border_pt=0.75)

    caps = body_shapes(slide)[:3]
    bodies = body_shapes(slide)[3:]
    for shape, text in zip(caps, ["Кривая ошибки", "Сэмплы (EMA)", "Восстановление x0, t=250"]):
        set_paragraphs(shape, [{"text": text, "size": 9.5, "bold": True, "color": DARK}],
                       align=PP_ALIGN.CENTER)
    texts = [
        "val MSE 0.0526 → 0.034 за 46 эпох; лучший — 0.0316 (эпоха 39)",
        "16 сэмплов из N(0, I): читаются классы и цветовые блоки, детали размыты",
        "При t=250 композиция восстанавливается, мелкая текстура теряется",
    ]
    for shape, text in zip(bodies, texts):
        set_paragraphs(shape, [{"text": text, "size": 9.5, "color": DARK}],
                       align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.TOP)
    add_textbox(slide, Inches(0.5), Inches(4.35), Inches(9.0), Inches(0.35), [
        {"text": "Итог: глобальная структура выучена, но 46 эпох мало для резких деталей.",
         "size": 11.5, "italic": True, "color": GRAY},
    ], align=PP_ALIGN.CENTER)


def fill_dit(slide) -> None:
    fill_wide_result(
        slide,
        "DiT → U-DiT → UDT",
        "Ключевое отличие: где сохраняется пространственная информация и сколько токенов идёт через блоки",
        "architectures.png",
        [
            "DiT [3]: плоский трансформер, adaLN-Zero(t, y), N = 256 везде",
            "U-DiT [4] Encoder: стек U_DiTBlock + Downsample (Conv + PixelUnshuffle)",
            "U-DiT [4] Decoder: Upsample (Conv + PixelShuffle) + concat skip + Conv 1×1 + U_DiTBlock",
            "UDT [5]: сетка 16×16, 14+14 UDTBlock, ToMe [6] r=12: 256 → 112, затем unmerge",
        ],
    )
    add_source_note(
        slide,
        "[3] Peebles & Xie, ICCV 2023 · [4] Tian et al., NeurIPS 2024 · [5] Yun et al., 2026 · [6] Bolya et al., ICLR 2023",
        top=5.42, size=6.5,
    )


def fill_udt_hypotheses(slide) -> None:
    set_title(slide, "UDT: гипотезы H1 и H2")
    shapes = body_shapes(slide)
    # порядок OBJECT-плейсхолдеров: body1, subtitle1, body2, subtitle2
    set_paragraphs(shapes[1], [
        {"text": "H1 · Слияние предпочитает гладкие токены",
         "size": 15, "bold": True, "color": BLUE},
    ])
    set_paragraphs(shapes[0], [
        {"text": "Слияние предпочитает гладкие, низкоинформативные токены.",
         "size": 12.5, "bullet": True, "space_after": 5},
        {"text": "Эффект сильнее при малых t, когда латент сохраняет структуру изображения.",
         "size": 12.5, "bullet": True, "space_after": 0},
    ])
    set_paragraphs(shapes[3], [
        {"text": "H2 · Слияние пространственно локально",
         "size": 15, "bold": True, "color": RED},
    ])
    set_paragraphs(shapes[2], [
        {"text": "Пара src → dst пространственно локальна в сетке 16×16.",
         "size": 12.5, "bullet": True, "space_after": 5},
        {"text": "Это адаптивный local pooling, а не глобальное смешивание.",
         "size": 12.5, "bullet": True, "space_after": 0},
    ])


def clear_slide(slide) -> None:
    """Убирает все фигуры, кроме титульного плейсхолдера."""
    title_el = title_shape(slide)._element
    for sh in list(slide.shapes):
        if sh._element is not title_el:
            sh._element.getparent().remove(sh._element)


def fill_wide_result(slide, title, subtitle, img_name, bullets):
    set_title(slide, title)
    clear_slide(slide)

    add_textbox(slide, Inches(0.50), Inches(0.90), Inches(9.0), Inches(0.25), [
        {"text": subtitle, "size": 9.5, "color": GRAY},
    ])
    add_picture_fit(
        slide, ROOT / "experiments/udt_merging/results/figs" / img_name,
        (Inches(0.50), Inches(1.15), Inches(9.0), Inches(3.05)),
        border=RGBColor(0xDD, 0xDD, 0xDD), border_pt=0.75,
    )
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(0.50), Inches(4.28), Inches(9.0), Inches(1.12),
    )
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = PURPLE
    card.line.width = Pt(1)
    paragraphs = [
        {
            "text": b, "size": 10.5, "bullet": True,
            "space_after": 3 if i < len(bullets) - 1 else 0,
        }
        for i, b in enumerate(bullets)
    ]
    set_paragraphs(card, paragraphs, anchor=MSO_ANCHOR.MIDDLE,
                   margins=(0.14, 0.14, 0.04, 0.04))


def fill_udt_h1(slide) -> None:
    fill_wide_result(
        slide,
        "UDT: H1 и проверка устойчивости",
        "200 ImageNet-val × 5 уровней t · 1.14M токенов · 144k пар · ε фиксирован, cfg=1",
        "h1_replication.png",
        [
            "Лапласиан: d = −0.067 [−0.088; −0.046], p = 0.0033, OR = 0.93 — гладкие сливаются чаще",
            "Градиент (exploratory): d = −0.219 [−0.240; −0.196], OR = 0.80 — тот же знак, эффект сильнее",
            "Репликация (seed=1): d = −0.059 (лапласиан), −0.206 (градиент); тренд по t сохраняется",
        ],
    )
    add_source_note(slide, "[5] Yun et al., NeurIPS 2026 · [6] Bolya et al., ICLR 2023",
                    top=5.42, size=6.5)


def fill_udt_h2(slide) -> None:
    fill_wide_result(
        slide,
        "UDT: H2 и визуализация слияний",
        "Красные — src (поглощённые), синие — dst (принимающие); 12 пар в слое, t = 0.5",
        "h2_overlay.png",
        [
            "Среднее расстояние src → dst = 1.56 клетки [1.54; 1.58] против нуля 7.77; равномерное 8.33",
            "75.3% пар ≤ 1.5 клетки; 89.6% ≤ 2.5; по слоям 1.00 (L1) → 2.29 (L12), всё ≪ нуля",
            "Репликация (seed=1): 1.553 клетки, нуль 7.72 — content-adaptive local pooling",
        ],
    )
    add_source_note(slide, "[5] Yun et al., NeurIPS 2026 · [6] Bolya et al., ICLR 2023",
                    top=5.42, size=6.5)


def fill_conclusions(slide) -> None:
    set_title(slide, "Выводы")
    set_paragraphs(body_shapes(slide)[0], [
        {"text": "U-Net: компактная реализация классической схемы; IoU 0.705 на Oxford-IIIT Pet",
         "size": 14, "bullet": True, "space_after": 8},
        {"text": "DDPM: val MSE ≈0.032 (лучший 0.0316); сэмплы передают класс-цветовую структуру",
         "size": 14, "bullet": True, "space_after": 8},
        {"text": "H1: гладкие токены сливаются чаще; эффект устойчив к градиентной метрике и seed=1",
         "size": 14, "bullet": True, "space_after": 8},
        {"text": "H2: слияние локально — 1.56 клетки против нуля 7.77; на seed=1 тоже 1.553",
         "size": 14, "bullet": True, "space_after": 8},
        {"text": "Token merging в UDT — адаптивное локальное прореживание избыточных областей",
         "size": 14, "bullet": True, "space_after": 8},
        {"text": "Ограничения: 200 изображений на выборку, один чекпоинт, 5 значений t",
         "size": 13, "bullet": True, "color": GRAY, "space_after": 0},
    ])
    add_textbox(slide, Inches(0.6), Inches(4.62), Inches(7.4), Inches(0.40), [
        {"text": "Главный результат: merging в UDT — локальный и content-aware, а не случайный.",
         "size": 12.5, "italic": True, "color": BLUE},
    ], align=PP_ALIGN.CENTER)


def fill_sources(slide) -> None:
    set_title(slide, "Источники")
    clear_slide(slide)
    entries = [
        "[1] U-Net — Ronneberger, Fischer, Brox. «U-Net: Convolutional Networks "
        "for Biomedical Image Segmentation». MICCAI 2015. arXiv:1505.04597",
        "[2] DDPM — Ho, Jain, Abbeel. «Denoising Diffusion Probabilistic Models». "
        "NeurIPS 2020. arXiv:2006.11239",
        "[3] DiT — Peebles, Xie. «Scalable Diffusion Models with Transformers». "
        "ICCV 2023. arXiv:2212.09748",
        "[4] U-DiT — Tian, Tu, Chen, Hu, Xu, Wang. «U-DiTs: Downsample Tokens "
        "in U-Shaped Diffusion Transformers». NeurIPS 2024. arXiv:2405.02730",
        "[5] UDT — Yun, Alçalar, Akçakaya. «UDT: Reconciling U-Nets and Diffusion "
        "Transformers with Data-Adaptive Token Reduction». NeurIPS 2026. "
        "arXiv:2608.01298",
        "[6] ToMe — Bolya, Fu, Dai, Zhang, Feichtenhofer, Hoffman. «Token Merging: "
        "Your ViT But Faster». ICLR 2023. arXiv:2210.09461",
    ]
    add_textbox(
        slide, Inches(0.65), Inches(1.05), Inches(8.7), Inches(3.8),
        [{"text": t, "size": 10.0, "space_after": 4} for t in entries],
    )
    add_textbox(slide, Inches(0.55), Inches(4.92), Inches(9.0), Inches(0.25), [
        {"text": "Код UDT: third_party/UDT (Yun et al., 2026) · шаблон презентации: ИТМО",
         "size": 8, "color": GRAY},
    ], align=PP_ALIGN.CENTER)


def fill_thanks(slide) -> None:
    set_paragraphs(title_shape(slide), [
        {"text": "Спасибо", "size": 44, "bold": True, "color": WHITE},
        {"text": "за внимание!", "size": 44, "bold": True, "color": WHITE},
    ], align=PP_ALIGN.CENTER)
    for sh in slide.shapes:
        if sh.has_text_frame and "Ваши контакты" in sh.text_frame.text:
            set_paragraphs(sh, [
                {"text": "ФИО · группа · email", "size": 11, "color": WHITE},
            ], align=PP_ALIGN.RIGHT)


def main() -> None:
    template_pptx = convert_template()
    prs = Presentation(str(template_pptx))

    title_slide = prs.slides[0]
    plan = prs.slides[1]
    unet_arch = prs.slides[2]
    udt_hyp = prs.slides[3]
    ddpm_arch = prs.slides[5]
    unet_res = prs.slides[7]
    ddpm_res = prs.slides[8]
    thanks = prs.slides[11]

    dit = duplicate_slide(prs, unet_res, drop_pictures=True)
    udt_h1 = duplicate_slide(prs, unet_res, drop_pictures=True)
    udt_h2 = duplicate_slide(prs, unet_res, drop_pictures=True)
    conclusions = duplicate_slide(prs, ddpm_arch, drop_pictures=False)
    sources = duplicate_slide(prs, ddpm_arch, drop_pictures=False)

    fill_title_slide(title_slide)
    fill_plan(plan)
    fill_unet_arch(unet_arch)
    fill_unet_results(unet_res)
    fill_ddpm_arch(ddpm_arch)
    fill_ddpm_results(ddpm_res)
    fill_dit(dit)
    fill_udt_hypotheses(udt_hyp)
    fill_udt_h1(udt_h1)
    fill_udt_h2(udt_h2)
    fill_conclusions(conclusions)
    fill_sources(sources)
    fill_thanks(thanks)

    delete_slides(prs, [4, 6, 9, 10, 12, 13, 14])

    ordered = [
        title_slide, plan, unet_arch, unet_res, ddpm_arch, ddpm_res,
        dit, udt_hyp, udt_h1, udt_h2, conclusions, sources, thanks,
    ]
    reorder_slides(prs, ordered)

    prs.core_properties.title = "От U-Net к UDT: слияние токенов в диффузии"
    prs.core_properties.author = "ФИО"

    build_pptx = BUILD_DIR / "pres_from_template.pptx"
    prs.save(str(build_pptx))
    # повторная упаковка: удалённые слайды оставляют осиротевшие части,
    # из-за которых LibreOffice отказывается открывать файл.
    repacked = BUILD_DIR / "pres_from_template_repack.pptx"
    Presentation(str(build_pptx)).save(str(repacked))
    repacked.replace(build_pptx)
    prs = Presentation(str(build_pptx))
    print(f"PPTX собран: {build_pptx} ({len(prs.slides)} слайдов)")

    out_odp = ROOT / "pres.odp"
    subprocess.run(
        ["soffice", "--headless", "--convert-to", "odp",
         str(build_pptx), "--outdir", str(BUILD_DIR)],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    produced = BUILD_DIR / (build_pptx.stem + ".odp")
    shutil.move(str(produced), str(out_odp))
    print(f"ODP сохранён: {out_odp}")


if __name__ == "__main__":
    main()