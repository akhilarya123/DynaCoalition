"""Rewrite Akhil's deck into the 10-slide lightning talk, keeping his design.

Everything in the source is plain text boxes on BLANK layouts (a Google Slides
export), so we edit in place: delete the slides we cut, rewrite the text of the
ones we keep, and swap the figures. Theme, fonts and accent shapes survive.
"""
from copy import deepcopy
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from PIL import Image

SRC = "RL Akhil & Abhishek.pptx"
DST = "DynaCoalition Lightning Talk.pptx"
FIG = "figures/talk"

prs = Presentation(SRC)

# ---------- helpers ----------
def drop_slides(prs, keep_1indexed):
    lst = prs.slides._sldIdLst
    ids = list(lst)
    for i, sid in enumerate(ids, 1):
        if i not in keep_1indexed:
            rid = sid.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
            prs.part.drop_rel(rid)
            lst.remove(sid)

def by_id(slide, shape_id):
    for sh in slide.shapes:
        if sh.shape_id == shape_id:
            return sh
    raise KeyError(f"shape {shape_id} not on slide")

def kill(slide, *ids):
    for i in ids:
        try:
            sh = by_id(slide, i)
        except KeyError:
            continue
        sh._element.getparent().remove(sh._element)

def put(slide, shape_id, text, size=None, bold=None):
    """Replace a text box's text, keeping its first run's formatting."""
    sh = by_id(slide, shape_id)
    tf = sh.text_frame
    p0 = tf.paragraphs[0]
    proto = p0.runs[0]._r if p0.runs else None
    # clear every paragraph but the first, and every run but the first
    for p in list(tf.paragraphs[1:]):
        p._p.getparent().remove(p._p)
    for r in list(p0.runs[1:]):
        r._r.getparent().remove(r._r)
    if not p0.runs:
        p0.add_run()
    run = p0.runs[0]
    run.text = text
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    return sh

def fit(slide, path, left, top, max_w, max_h):
    """Place an image centred in the box, preserving aspect."""
    w_px, h_px = Image.open(path).size
    ar = w_px / h_px
    w, h = max_w, max_w / ar
    if h > max_h:
        h, w = max_h, max_h * ar
    return slide.shapes.add_picture(path, Inches(left + (max_w - w) / 2),
                                    Inches(top + (max_h - h) / 2),
                                    Inches(w), Inches(h))

S = prs.slides
s1, s2, s3, s4, s5, s6, s8, s10, s12, s13 = (
    S[0], S[1], S[2], S[3], S[4], S[5], S[7], S[9], S[11], S[12])

# ================= 1 · TITLE =================
put(s1, 85, "CS839 REINFORCEMENT LEARNING  •  LIGHTNING TALK", 13)
put(s1, 87, "Does team TD error improve dynamic coalition formation in cooperative MARL?", 20)
put(s1, 88, "Akhil Arya & Abhishek Sharma   |   Value-Factorized MARL & VMAS Multi-Package Transport", 13)

# ================= 2 · GOAL =================
put(s2, 94, "01 / THE QUESTION", 13)
put(s2, 95, "Who Should Decide Which Robots Team Up?", 28.5)
put(s2, 96, "The task", 20)
put(s2, 98, "Six robots, four packages of different weights, one goal zone.", 17)
put(s2, 99, "Heavy packages do not move at all below a minimum crew size.", 17)
put(s2, 100, "So the team has to split into right-sized groups to deliver anything.", 17)
kill(s2, 97, 102, 103, 104, 105, 93)
for sid, top in ((96, 1.80), (98, 2.42), (99, 3.10), (100, 3.95)):
    sh = by_id(s2, sid); sh.top, sh.left, sh.width = Inches(top), Inches(0.67), Inches(6.5)
    sh.height = Inches(0.78)
put(s2, 101, "Two versions, identical in every way but one: the team's REWARD shapes the "
             "grouping \u2014 or only PROXIMITY does.", 17)
_h = by_id(s2, 101); _h.top, _h.left, _h.width, _h.height = Inches(5.00), Inches(0.67), Inches(6.5), Inches(1.1)
fit(s2, f"{FIG}/gif/task.gif", 7.6, 1.55, 5.4, 4.9)

# ================= 3 · MDP =================
put(s3, 112, "02 / THE MDP", 13)
put(s3, 113, "Cooperative Multi-Robot Transport, Built in VMAS", 28.5)
kill(s3, 111, 110)
rows = [("State", "positions and velocities of 6 robots, 4 packages, and the goal"),
        ("Observation", "own state plus the 2 nearest packages  (partial)"),
        ("Action", "5 discrete moves — stay, up, down, left, right"),
        ("Reward", "shared: progress toward the goal, plus a bonus per delivery"),
        ("Episode", "400 steps, γ = 0.99, packages respawn when delivered")]
tbl = s3.shapes.add_table(5, 2, Inches(0.67), Inches(1.75), Inches(12.0), Inches(3.3)).table
tbl.columns[0].width, tbl.columns[1].width = Inches(2.6), Inches(9.4)
for r, (k, v) in enumerate(rows):
    for c, txt in enumerate((k, v)):
        cell = tbl.cell(r, c)
        cell.text = txt
        pr = cell.text_frame.paragraphs[0]
        pr.runs[0].font.size = Pt(17)
        pr.runs[0].font.bold = (c == 0)
box = s3.shapes.add_textbox(Inches(0.67), Inches(5.4), Inches(12.0), Inches(0.9))
tfb = box.text_frame; tfb.word_wrap = True
tfb.paragraphs[0].add_run().text = (
    "Why we built our own task: it gives ground-truth groups for free — which package "
    "each robot is touching. SMAC and MPE cannot.")
tfb.paragraphs[0].runs[0].font.size = Pt(16)

# ================= 4 · METHOD =================
put(s4, 127, "03 / METHOD", 13)
put(s4, 128, "QMIX, With One Thing Changed", 28.5)
kill(s4, 119, 120, 121, 122, 123, 124, 125, 126, 130,
     132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 118)
fit(s4, f"{FIG}/fig1_architecture.png", 0.5, 1.45, 12.3, 4.0)
put(s4, 129, "Everything here is identical in both versions — except the red arrow: "
             "whether the team's TD error is allowed to train the grouping.", 17)
by_id(s4, 129).top, by_id(s4, 129).left = Inches(5.65), Inches(0.67)
by_id(s4, 129).width = Inches(12.0)
put(s4, 131, "Each robot still acts greedily on its own value — execution stays decentralised.", 15)
by_id(s4, 131).top, by_id(s4, 131).left = Inches(6.20), Inches(0.67)
by_id(s4, 131).width = Inches(12.0)

# ================= 5 · THE LADDER =================
put(s5, 153, "04 / EXPERIMENT DESIGN", 13)
put(s5, 154, "Swap Only the Grouping. Hold Everything Else Fixed.", 28.5)
put(s5, 155, "Same agent network, same replay, same target updates. If grouping matters, these four have to separate.", 16)
cols = [(156, 157, 158, "ORACLE", "Perfect", "Handed the true grouping: which package each robot is touching."),
        (159, 160, 161, "FULL", "Reward-trained", "Learns the grouping. The team's reward shapes it."),
        (162, 163, 164, "DETACHED", "Proximity-trained", "Learns the grouping. Only nearby-ness shapes it."),
        (165, 166, 167, "CONSTANT", "No information", "Every robot equally in every group, always.")]
for a, b, c, lab, head, body in cols:
    put(s5, a, lab, 13)
    put(s5, b, head, 17)
    put(s5, c, body, 15)
_cap = s5.shapes.add_textbox(Inches(0.67), Inches(1.33), Inches(12.0), Inches(0.32))
_cap.text_frame.word_wrap = True
_r = _cap.text_frame.paragraphs[0].add_run()
_r.text = ("S \u2014 how much each robot belongs to each coalition slot.  "
           "Rows are the 6 robots; columns are 5 slots + a background slot; every row sums to 1.")
_r.font.size = Pt(13)
fit(s5, f"{FIG}/fig5_S.png", 1.35, 1.72, 10.6, 2.30)
by_id(s5, 152).top = Inches(4.10)                       # the divider rule
for sid, card_top in ((148, 4.32), (149, 4.32), (150, 4.32), (151, 4.32)):
    sh = by_id(s5, sid); sh.top, sh.height = Inches(card_top), Inches(2.25)
for lab_id, head_id, body_id in ((156, 157, 158), (159, 160, 161), (162, 163, 164), (165, 166, 167)):
    by_id(s5, lab_id).top = Inches(4.55)
    by_id(s5, head_id).top = Inches(4.82)
    _b = by_id(s5, body_id); _b.top, _b.height = Inches(5.22), Inches(1.15)
_f = by_id(s5, 155); _f.top, _f.height = Inches(6.80), Inches(0.35)

# ================= 6 · RESULT 1 =================
put(s6, 174, "05 / RESULT 1", 13)
kill(s6, 172, 173, 175)
fit(s6, f"{FIG}/fig6_registered.png", 0.6, 0.95, 12.1, 5.5)
tb = s6.shapes.add_textbox(Inches(0.67), Inches(6.6), Inches(12.0), Inches(0.6))
tb.text_frame.word_wrap = True
tb.text_frame.paragraphs[0].add_run().text = (
    "The comparison the project was built around came back a wash — and it did the same on the earlier version of the task.")
tb.text_frame.paragraphs[0].runs[0].font.size = Pt(17)

# ================= 7 · RESULT 2 =================
kill(s8, 200)
sec = s8.shapes.add_textbox(Inches(0.67), Inches(0.5), Inches(12.67), Inches(0.3))
sec.text_frame.paragraphs[0].add_run().text = "06 / RESULT 2"
sec.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
sec.text_frame.paragraphs[0].runs[0].font.bold = True
fit(s8, f"{FIG}/fig7_ladder.png", 0.6, 0.95, 12.1, 5.5)
tb = s8.shapes.add_textbox(Inches(0.67), Inches(6.6), Inches(12.0), Inches(0.6))
tb.text_frame.word_wrap = True
tb.text_frame.paragraphs[0].add_run().text = (
    "The arm told nothing won. The arm handed the true answer came fourth. Flat QMIX — no coalitions at all — tied the winner.")
tb.text_frame.paragraphs[0].runs[0].font.size = Pt(17)

# ================= 8 · RESULT 3 =================
put(s10, 212, "07 / RESULT 3", 13)
kill(s10, 211, 213)
PANELS = [("oracle", "ORACLE \u2014 perfect grouping", "2.4 teams at a time"),
          ("full", "FULL \u2014 reward-trained", "1.4 teams at a time"),
          ("constant", "CONSTANT \u2014 no information", "no teams: every robot identical")]
_leg = s10.shapes.add_textbox(Inches(0.67), Inches(0.90), Inches(12.0), Inches(0.3))
_lr = _leg.text_frame.paragraphs[0].add_run()
_lr.text = ("Dot colour = which coalition a robot is in.  Number on a box = robots needed to move it at all; "
            "darker boxes are heavier.  Best of 32 episodes.")
_lr.font.size = Pt(12.5)
for j, (arm, head, foot) in enumerate(PANELS):
    x = 0.95 + j * 4.00
    hb = s10.shapes.add_textbox(Inches(x), Inches(1.30), Inches(3.75), Inches(0.35))
    hb.text_frame.word_wrap = True
    r = hb.text_frame.paragraphs[0].add_run(); r.text = head
    r.font.size, r.font.bold = Pt(15), True
    hb.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    fit(s10, f"{FIG}/gif/{arm}.gif", x, 1.72, 3.75, 4.05)
    fb = s10.shapes.add_textbox(Inches(x), Inches(5.84), Inches(3.75), Inches(0.4))
    fb.text_frame.word_wrap = True
    r = fb.text_frame.paragraphs[0].add_run(); r.text = foot
    r.font.size, r.font.bold = Pt(14.5), True
    fb.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
tb = s10.shapes.add_textbox(Inches(0.67), Inches(6.45), Inches(12.0), Inches(0.7))
tb.text_frame.word_wrap = True
tb.text_frame.paragraphs[0].add_run().text = (
    "The learned grouping collapses to one team, and the constant matrix never had one — "
    "yet all three deliver the same.  Match with the true grouping: full 0.18, constant 0.14.")
tb.text_frame.paragraphs[0].runs[0].font.size = Pt(17)

# ================= 9 · CHALLENGES =================
put(s12, 236, "08 / CHALLENGES", 13)
put(s12, 237, "The Hard Part Was Building a Task That Needs Teams", 28.5)
put(s12, 240, "1", 57)
put(s12, 241, "The robots just swarmed", 16)
put(s12, 242, "Friction is a fixed drag, so every extra robot pushing is worth more than the last. Piling everyone onto one package was genuinely optimal.", 14)
put(s12, 243, "2", 57)
put(s12, 244, "There was no real minimum crew", 16)
put(s12, 245, "VMAS friction only resists motion — it never holds a package still, so one robot could inch a heavy one home. We added static friction.", 14)
put(s12, 246, "3", 57)
put(s12, 247, "Then plain QMIX solved it anyway", 16)
put(s12, 248, "Paying 1 per package makes heavy ones a trap worth ignoring. We switched to paying by weight.", 14)
LEFTS = {0: 0.575, 1: 4.715, 2: 8.855}
for j, (num, head, body) in enumerate(((240, 241, 242), (243, 244, 245), (246, 247, 248))):
    for sid, top, h in ((num, 1.95, 0.95), (head, 2.97, 0.32), (body, 3.37, 1.25)):
        sh = by_id(s12, sid)
        sh.left, sh.width, sh.top, sh.height = (
            Inches(LEFTS[j]), Inches(3.90), Inches(top), Inches(h))
        sh.text_frame.word_wrap = True
by_id(s12, 234).top, by_id(s12, 234).height = Inches(4.98), Inches(1.45)
by_id(s12, 235).top = Inches(5.34)
for _sid in (238, 239):
    by_id(s12, _sid).top = Inches(5.27)
put(s12, 238, "So we stopped guessing: a scripted-policy gate scores how much grouping could possibly matter in a task — before training anything.", 15)
put(s12, 239, "It rejected three task designs in minutes instead of days of compute.", 15)

# ================= 10 · WHAT IT MEANS =================
put(s13, 259, "09 / WHAT IT MEANS & WHAT'S NEXT", 13)
put(s13, 260, "Grouping Didn't Matter Here — And We Can Say Why", 28.5)
put(s13, 261, "Extra robots are free", 17)
put(s13, 262, "Once a crew clears the threshold, over-committing costs nothing. Only group SIZE matters — and a constant matrix gets size for free.", 14)
put(s13, 263, "Stated plainly", 17)
put(s13, 264, "CoalitionMix carries 1.89× QMIX's parameters. We did not size-match, so any architecture gain is confounded.", 14)
put(s13, 265, "Next: VMAS discovery", 17)
put(s13, 266, "Targets need k robots at once and vanish when taken. Our gate scores it 4.25× / 1.65× against our best task's 2.05× / 1.45×.", 14)
for sid in (262, 264, 266):
    sh = by_id(s13, sid); sh.height = Inches(1.4); sh.text_frame.word_wrap = True
tb = s13.shapes.add_textbox(Inches(0.67), Inches(5.45), Inches(12.0), Inches(0.5))
tb.text_frame.paragraphs[0].add_run().text = "Thank you  •  Questions?"
r = tb.text_frame.paragraphs[0].runs[0]; r.font.size = Pt(18); r.font.bold = True

# ---------- geometry repairs ----------
# s5: the original bottom line hangs off both edges (L -0.42, W 14.17)
_b = by_id(s5, 155); _b.left, _b.width = Inches(0.67), Inches(12.0)
for sid in (158, 161, 164, 167):          # widen the four column bodies
    sh = by_id(s5, sid); sh.width, sh.height = Inches(2.62), Inches(0.95)

# s10: the body text overflowed the bottom of the cards -- grow cards, trim text
for card, icon, head, body, ctop, ch in ((253, 256, 261, 262, 2.25, 2.55),
                                         (254, 257, 263, 264, 2.37, 2.43),
                                         (255, 258, 265, 266, 2.37, 2.43)):
    by_id(s13, card).top, by_id(s13, card).height = Inches(ctop), Inches(ch)
    by_id(s13, icon).top = Inches(ctop + 0.37)
    by_id(s13, head).top = Inches(ctop + 0.91)
    _b = by_id(s13, body)
    _b.top, _b.width, _b.height = Inches(ctop + 1.35), Inches(3.22), Inches(1.05)
    _b.text_frame.word_wrap = True

# every text box we touched should wrap
for sl in (s1, s2, s3, s4, s5, s6, s8, s10, s12, s13):
    for sh in sl.shapes:
        if sh.has_text_frame:
            sh.text_frame.word_wrap = True

drop_slides(prs, {1, 2, 3, 4, 5, 6, 8, 10, 12, 13})
prs.save(DST)
print("wrote", DST, "with", len(Presentation(DST).slides._sldIdLst), "slides")
