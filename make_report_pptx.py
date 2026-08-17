#!/usr/bin/env python3
"""Generate a short 16:9 PPT briefing on remaining-lifetime prediction."""

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from lxml import etree

# --- palette ---
NAVY = RGBColor(0x12, 0x2B, 0x45)
NAVY2 = RGBColor(0x1B, 0x3F, 0x63)
TEAL = RGBColor(0x1F, 0x8A, 0x7A)
TEAL_DK = RGBColor(0x16, 0x6B, 0x5E)
INK = RGBColor(0x1C, 0x24, 0x2E)
MUTED = RGBColor(0x5B, 0x67, 0x75)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CREAM = RGBColor(0xF6, 0xF4, 0xF0)
CARD = RGBColor(0xEE, 0xF3, 0xF6)
LINE = RGBColor(0xD5, 0xDE, 0xE5)
ACCENT = RGBColor(0xC4, 0x5C, 0x26)
OK = RGBColor(0x2E, 0x7D, 0x4F)

FONT = "微软雅黑"
W, H = Inches(13.333), Inches(7.5)


def _set_run_font(run, size, color, bold=False):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = etree.SubElement(rPr, qn("a:ea"))
    ea.set("typeface", FONT)
    cs = rPr.find(qn("a:cs"))
    if cs is None:
        cs = etree.SubElement(rPr, qn("a:cs"))
    cs.set("typeface", FONT)


def add_run(paragraph, text, size, color, bold=False):
    run = paragraph.add_run()
    run.text = text
    _set_run_font(run, size, color, bold)
    return run


def set_tf(tf, word_wrap=True):
    tf.word_wrap = word_wrap
    tf.auto_size = None


def box(slide, l, t, w, h, fill=None, line=None):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, l, t, w, h)
    sh.line.fill.background()
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    if line is not None:
        sh.line.fill.solid()
        sh.line.color.rgb = line
        sh.line.width = Pt(1)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def round_box(slide, l, t, w, h, fill):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, l, t, w, h)
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    sh.shadow.inherit = False
    # slightly less round
    try:
        sh.adjustments[0] = 0.08
    except Exception:
        pass
    return sh


def tb(slide, l, t, w, h, text, size, color, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    sp = slide.shapes.add_textbox(l, t, w, h)
    tf = sp.text_frame
    set_tf(tf)
    tf.anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    p.clear()
    add_run(p, text, size, color, bold)
    return sp


def multi(slide, l, t, w, h, lines, size=16, color=INK, bold=False, spacing=1.15, align=PP_ALIGN.LEFT):
    """lines: list of str or (text, size, color, bold)"""
    sp = slide.shapes.add_textbox(l, t, w, h)
    tf = sp.text_frame
    set_tf(tf)
    for i, item in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(6)
        p.line_spacing = spacing
        if isinstance(item, str):
            add_run(p, item, size, color, bold)
        else:
            txt, sz, col, b = item
            add_run(p, txt, sz, col, b)
    return sp


def footer(slide, page, n=9):
    box(slide, Inches(0), Inches(7.28), W, Inches(0.22), NAVY)
    tb(slide, Inches(0.45), Inches(7.28), Inches(9), Inches(0.22),
       "KV Cache Chunk 剩余寿命预测", 10, WHITE, anchor=MSO_ANCHOR.MIDDLE)
    tb(slide, Inches(11.2), Inches(7.28), Inches(1.7), Inches(0.22),
       f"{page}  /  {n}", 10, WHITE, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)


def header_bar(slide, title, subtitle=None):
    box(slide, Inches(0), Inches(0), W, Inches(1.12), NAVY)
    box(slide, Inches(0), Inches(1.12), W, Inches(0.08), TEAL)
    tb(slide, Inches(0.5), Inches(0.18), Inches(12.3), Inches(0.52),
       title, 26, WHITE, True, anchor=MSO_ANCHOR.MIDDLE)
    if subtitle:
        tb(slide, Inches(0.5), Inches(0.66), Inches(12.3), Inches(0.36),
           subtitle, 13, RGBColor(0xB8, 0xCB, 0xD9), anchor=MSO_ANCHOR.TOP)


def card(slide, l, t, w, h, title, body_lines, title_color=TEAL_DK):
    round_box(slide, l, t, w, h, CARD)
    tb(slide, l + Inches(0.18), t + Inches(0.12), w - Inches(0.3), Inches(0.36),
       title, 15, title_color, True)
    multi(slide, l + Inches(0.18), t + Inches(0.48), w - Inches(0.32), h - Inches(0.58),
          body_lines, size=13, color=INK, spacing=1.12)


def add_table(slide, l, t, w, h, rows, col_w=None, header=True):
    n_r, n_c = len(rows), len(rows[0])
    table_shape = slide.shapes.add_table(n_r, n_c, l, t, w, h)
    table = table_shape.table
    if col_w:
        for i, cw in enumerate(col_w):
            table.columns[i].width = cw
    for i, row in enumerate(rows):
        for j, cell_text in enumerate(row):
            cell = table.cell(i, j)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT
            p.clear()
            is_header = header and i == 0
            col = WHITE if is_header else INK
            add_run(p, str(cell_text), 12 if is_header else 13, col, is_header)
            fill = NAVY if is_header else (CARD if i % 2 else WHITE)
            cell.fill.solid()
            cell.fill.fore_color.rgb = fill
    return table_shape


def build():
    prs = Presentation()
    prs.slide_width = W
    prs.slide_height = H
    blank = prs.slide_layouts[6]

    # ========== 1 cover ==========
    s = prs.slides.add_slide(blank)
    box(s, 0, 0, W, H, NAVY)
    box(s, 0, 0, Inches(0.18), H, TEAL)
    tb(s, Inches(0.7), Inches(1.85), Inches(12), Inches(0.4),
       "阶段进展汇报", 16, TEAL)
    tb(s, Inches(0.7), Inches(2.3), Inches(12), Inches(1.2),
       "KV Cache Chunk 剩余寿命预测", 36, WHITE, True)
    tb(s, Inches(0.7), Inches(3.6), Inches(12), Inches(0.7),
       "最后一轮 query 上的 chunk 剩余寿命预测", 18, RGBColor(0xC5, 0xD5, 0xE0))
    multi(s, Inches(0.7), Inches(4.7), Inches(11), Inches(1.2), [
        ("数据：packet_c16    模型参数：53,810    目标：remaining@score_time", 15, RGBColor(0x9A, 0xB4, 0xC4), False),
        ("2026-08-13", 14, RGBColor(0x7A, 0x93, 0xA6), False),
    ])
    tb(s, Inches(0.7), Inches(6.55), Inches(12), Inches(0.35),
       "问题理解  ·  实验设计初衷  ·  结果  ·  未来改进（含问题定义）", 13, RGBColor(0x8A, 0xA4, 0xB5))

    # ========== 2 intent vs given task ==========
    s = prs.slides.add_slide(blank)
    box(s, 0, 0, W, H, CREAM)
    header_bar(s, "对问题的理解", "课题初衷是写盘时预测整段对话剩余寿命；当前数据将问题收为最后一轮")
    footer(s, 2)

    card(s, Inches(0.5), Inches(1.5), Inches(6.0), Inches(3.55), "课题初衷", [
        "每次 KV cache chunk 写入 SSD 时，",
        "预测该 chunk 在整段对话中的剩余寿命，",
        "直到最后一次相关 KV entry 被激活。",
        "用于 GPU–SSD 分层调度中的卸载排序。",
    ])
    card(s, Inches(6.75), Inches(1.5), Inches(6.05), Inches(3.55), "给定的简化", [
        "只预测多轮对话中最后一轮的 query。",
        "生成长度 T = 64，chunk_size = 16。",
        "先观察 obs = 16 步，再在 score_time 预测。",
        "当前工作对象就是这一简化问题。",
    ], TEAL_DK)

    round_box(s, Inches(0.5), Inches(5.3), Inches(12.3), Inches(1.65), WHITE)
    tb(s, Inches(0.75), Inches(5.45), Inches(11.8), Inches(0.35),
       "因此本实验要回答的问题", 15, TEAL_DK, True)
    tb(s, Inches(0.75), Inches(5.85), Inches(11.8), Inches(0.9),
       "在最后一轮中，给定 chunk 出生后 16 步注意力，预测 score_time 起还剩多少步会被最后一次命中。",
       16, INK)

    # ========== 3 label ==========
    s = prs.slides.add_slide(blank)
    box(s, 0, 0, W, H, CREAM)
    header_bar(s, "当前问题的定义", "在最后一轮内，于 score_time 预测剩余寿命，而不是从出生起的全寿命")
    footer(s, 3)

    round_box(s, Inches(0.5), Inches(1.45), Inches(12.3), Inches(2.7), WHITE)
    tb(s, Inches(0.75), Inches(1.55), Inches(12), Inches(0.32), "最后一轮中单个 chunk 的时间轴", 14, TEAL_DK, True)

    labels = [("birth", 1.1), ("score_time\n≈ birth+16", 4.6), ("last_hit", 8.4), ("T = 64", 11.3)]
    box(s, Inches(1.1), Inches(2.55), Inches(10.9), Inches(0.06), NAVY)
    for name, x in labels:
        xx = Inches(x)
        box(s, xx, Inches(2.42), Inches(0.08), Inches(0.32), TEAL)
        tb(s, xx - Inches(0.7), Inches(2.78), Inches(1.7), Inches(0.7),
           name, 12, INK, True, align=PP_ALIGN.CENTER)

    tb(s, Inches(4.2), Inches(3.5), Inches(5.2), Inches(0.4),
       "remaining = max(0, last_hit − score_time)", 16, TEAL_DK, True, align=PP_ALIGN.CENTER)

    items = [
        ("输入", "出生后 obs=16 步注意力轨迹\n11 维时序 + 11 维静态特征"),
        ("输出", "score_time 起的剩余步数\n从未命中或此后不再命中记 0"),
        ("评价", "主指标：nonzero Spearman\n辅：Spearman、MAE、Evict Recall"),
    ]
    for i, (ti, body) in enumerate(items):
        x = Inches(0.5) + i * Inches(4.15)
        card(s, x, Inches(4.4), Inches(3.95), Inches(2.5), ti, body.split("\n"))

    # ========== 4 design ==========
    s = prs.slides.add_slide(blank)
    box(s, 0, 0, W, H, CREAM)
    header_bar(s, "实验设计初衷", "把简化问题定义为剩余寿命回归，并按调度需要优化非零样本排序")
    footer(s, 4)

    items = [
        ("任务", "回归：remaining@score_time\n分类：观察窗后 16 步内是否命中\n对照：观察窗命中次数（Dummy）"),
        ("指标", "早停：validation nonzero Spearman\n全体 Spearman 易受零值比例影响\n关注决策后仍存活样本的排序"),
        ("模型", "按 chunk 独立编码\nGRU 最后隐状态 + mask 均值池化 + meta\n参数量 53,810（约束 ≤ 100K）"),
        ("训练", "SmoothL1(log1p)，非零样本加权 3 倍\n非零样本 pairwise ranking\ncosine，40 epoch；不用测试集调参"),
    ]
    for i, (ti, body) in enumerate(items):
        x = Inches(0.5) + (i % 2) * Inches(6.4)
        y = Inches(1.5) + (i // 2) * Inches(2.7)
        round_box(s, x, y, Inches(6.15), Inches(2.5), WHITE)
        box(s, x, y, Inches(0.12), Inches(2.5), TEAL)
        tb(s, x + Inches(0.35), y + Inches(0.2), Inches(5.6), Inches(0.4), ti, 18, NAVY, True)
        multi(s, x + Inches(0.35), y + Inches(0.7), Inches(5.55), Inches(1.6),
              body.split("\n"), size=15, color=INK)

    # ========== 5 results ==========
    s = prs.slides.add_slide(blank)
    box(s, 0, 0, W, H, CREAM)
    header_bar(s, "实验结果", "best@epoch 34 · 参数量 53,810 · remaining@score_time")
    footer(s, 5)

    rows = [
        ["指标", "Validation", "Test", "说明"],
        ["Spearman", "0.661", "0.661", "全体排序，含大量 remaining = 0"],
        ["nonzero Spearman", "0.286", "0.286", "决策后仍存活样本上的排序"],
        ["AUPRC / AUROC", "0.930 / 0.964", "0.930 / 0.964", "分类；正类比例约 0.27"],
        ["Recall@30%", "0.871", "0.874", "取分数最高的 30% 时的正类召回"],
        ["MAE", "7.42", "7.39", "平均绝对误差（步）"],
        ["Evict Recall@30%", "—", "0.408", "驱逐分数最低的 30% 中短命样本比例"],
    ]
    add_table(
        s, Inches(0.45), Inches(1.45), Inches(12.4), Inches(5.55),
        rows, col_w=[Inches(2.6), Inches(2.15), Inches(2.15), Inches(5.5)],
    )

    # ========== 6 analysis ==========
    s = prs.slides.add_slide(blank)
    box(s, 0, 0, W, H, CREAM)
    header_bar(s, "结果说明", "全体排序主要来自零与非零的分离；非零剩余寿命仍是难点")
    footer(s, 6)

    points = [
        ("1", "零与非零已较易分开", "全体 Spearman 0.661，分类 AUPRC 0.930。大量 remaining = 0 使全体排序看起来较好。"),
        ("2", "非零样本排序偏弱", "nonzero Spearman 仅 0.286。决策后仍会被命中的 chunk 之间，谁更长寿尚未排稳。"),
        ("3", "驱逐指标不足", "Evict Recall@30% 为 0.408。按分数淘汰最不该保留的 30% 时，短命样本召回有限。"),
        ("4", "数值校准一般", "MAE 约 7.4 步。当前损失更偏向排序，剩余寿命的绝对误差仍然较大。"),
    ]
    for i, (num, ti, body) in enumerate(points):
        y = Inches(1.45) + i * Inches(1.35)
        round_box(s, Inches(0.5), y, Inches(12.3), Inches(1.22), WHITE)
        tb(s, Inches(0.7), y + Inches(0.32), Inches(0.55), Inches(0.55), num, 22, TEAL, True, anchor=MSO_ANCHOR.MIDDLE)
        tb(s, Inches(1.4), y + Inches(0.12), Inches(11.0), Inches(0.4), ti, 17, NAVY, True)
        tb(s, Inches(1.4), y + Inches(0.52), Inches(11.0), Inches(0.58), body, 14, MUTED)

    # ========== 7 improve this task ==========
    s = prs.slides.add_slide(blank)
    box(s, 0, 0, W, H, CREAM)
    header_bar(s, "未来改进：问题定义", "仍在最后一轮内，把任务从单点回归改成更符合调度的定义")
    footer(s, 7)

    defs = [
        ("零膨胀", "先定义「score_time 之后还会不会被命中」，再定义「若会命中，还剩多少步」。避免零值主导单一回归。"),
        ("排序优先于点估计", "卸载决策需要的是相对顺序。可将主任务定义为 remaining > 0 子集上的排序，而不是精确步数。"),
        ("截尾", "T = 64 处的 last_hit 应定义为右截尾，而不是确定的剩余寿命。评估时与未截尾样本分开。"),
        ("chunk 内部异质", "一个 chunk 含 16 个 token。可定义为预测 chunk 内寿命分布或最晚 last_hit，而不是单一标量。"),
        ("与分类标签对齐", "windowed hit 只覆盖未来 16 步。问题定义上应明确：分类是辅助，主目标仍是本轮剩余寿命。"),
    ]
    for i, (ti, body) in enumerate(defs):
        y = Inches(1.40) + i * Inches(1.10)
        box(s, Inches(0.5), y, Inches(0.12), Inches(0.95), TEAL if i == 0 else NAVY2)
        round_box(s, Inches(0.62), y, Inches(12.18), Inches(0.95), WHITE)
        tb(s, Inches(0.85), y + Inches(0.06), Inches(11.7), Inches(0.32), ti, 15, NAVY, True)
        tb(s, Inches(0.85), y + Inches(0.40), Inches(11.7), Inches(0.48), body, 13, MUTED)

    # ========== 8 plan ==========
    s = prs.slides.add_slide(blank)
    box(s, 0, 0, W, H, CREAM)
    header_bar(s, "未来改进：模型与训练", "在上述问题定义下，把最后一轮剩余寿命的主指标做上去")
    footer(s, 8)

    round_box(s, Inches(0.45), Inches(1.45), Inches(6.35), Inches(5.4), WHITE)
    tb(s, Inches(0.7), Inches(1.62), Inches(5.9), Inches(0.4), "方法", 16, TEAL_DK, True)
    multi(s, Inches(0.7), Inches(2.15), Inches(5.85), Inches(4.4), [
        "两阶段 / 零膨胀模型",
        "listwise 排序，针对 remaining > 0",
        "同一样本内相邻 chunk 与 cluster 特征",
        "在 100K 约束内加宽编码器",
        "右截尾损失与分位数回归",
    ], size=16)

    round_box(s, Inches(7.0), Inches(1.45), Inches(5.85), Inches(5.4), WHITE)
    tb(s, Inches(7.25), Inches(1.62), Inches(5.4), Inches(0.4), "仍在当前问题上评价", 16, TEAL_DK, True)
    road = [
        ("主指标", "nonzero Spearman（现 0.286）"),
        ("驱逐", "Evict Recall@30%（现 0.408）"),
        ("校准", "非零样本 MAE"),
        ("约束", "参数量 ≤ 100K"),
        ("范围", "packet_c16，最后一轮"),
    ]
    for i, (k, v) in enumerate(road):
        y = Inches(2.25) + i * Inches(0.8)
        tb(s, Inches(7.3), y, Inches(1.55), Inches(0.55), k, 14, TEAL, True, anchor=MSO_ANCHOR.MIDDLE)
        tb(s, Inches(8.9), y, Inches(3.65), Inches(0.55), v, 15, INK, anchor=MSO_ANCHOR.MIDDLE)

    # ========== 9 v3 vs v5 ==========
    s = prs.slides.add_slide(blank)
    box(s, 0, 0, W, H, CREAM)
    header_bar(s, "v3 → v5 改进对比", "任务定义不变；特征、模型与训练策略升级，主指标 nonzero Spearman 提升")
    footer(s, 9)

    cmp_rows = [
        ["", "v3", "v5", "变化"],
        ["参数量", "53,810", "80,324", "仍 ≤ 100K"],
        ["输入特征", "traj + meta", "+ extra 8 维", "观察窗统计"],
        ["预测方式", "直接回归", "sigmoid(nz) × reg", "两阶段 hurdle"],
        ["nonzero Spearman", "0.286", "0.379", "+0.093"],
        ["Spearman（全体）", "0.661", "0.668", "+0.007"],
        ["MAE", "7.39", "7.95", "略升"],
        ["Evict Recall@30%", "0.408", "0.409", "≈ 不变"],
    ]
    add_table(
        s, Inches(0.45), Inches(1.45), Inches(12.4), Inches(3.55),
        cmp_rows, col_w=[Inches(2.8), Inches(2.5), Inches(2.5), Inches(4.6)],
    )

    round_box(s, Inches(0.45), Inches(5.25), Inches(12.4), Inches(1.75), WHITE)
    tb(s, Inches(0.7), Inches(5.38), Inches(11.9), Inches(0.35),
       "主要改动摘要", 15, TEAL_DK, True)
    multi(s, Inches(0.7), Inches(5.78), Inches(11.9), Inches(1.1), [
        "v5 在 v4 基础上热启动微调：extra 特征 + 注意力池化 + remaining>0 分类头；回归仅在非零样本上训练。",
        "排序损失加强（pairwise + ListNet + 难例优先 + 全体排序）；截尾样本用 hinge 处理。",
        "收益集中在「还会被命中」样本内部的相对排序；Evict Recall 受零值比例限制，提升空间有限。",
    ], size=13, color=MUTED, spacing=1.12)

    out = "/root/autodl-tmp/kv-cache-lifetime/report.pptx"
    prs.save(out)
    print("wrote", out)


if __name__ == "__main__":
    build()
