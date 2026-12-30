#!/usr/bin/env python3
"""Builds the ASEC 2026 proceedings paper for Engineering Proceedings (MDPI), 4 to 8 pages.

    python3 make_asec_proceedings.py            # docx + figures beside this script
    python3 make_asec_proceedings.py --pdf      # also a PDF through LibreOffice

Rules:
  * every number comes from ../results/numbers_asec.json (md5 checked below) and is never retyped; the abstract's
    numbers are asserted before anything is written;
  * the abstract is read from abstract.md (the submitted text), and the five copy-edits MDPI made when it was published
    (https://sciforum.net/paper/38861) are applied with checks, so the paper carries the published text;
  * same title, authors, order and CRediT roles as the submission; additions are allowed, changes are not;
  * no em dashes anywhere (checked on the finished document).
The document is built on the journal's own Word template, engproc-template.dot (beside this script, as downloaded
from the Engineering Proceedings instructions for authors): its styles, first page, headers, footers, line numbers
and closing note are kept, and its sample body is replaced. The academic editor and the publication dates are left
for MDPI to fill. Yellow highlights mark the statements the authors must complete or confirm before submission.
"""
import argparse
import copy
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import zipfile
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX  # noqa: E402
from docx.oxml import parse_xml  # noqa: E402
from docx.oxml.ns import nsdecls, qn  # noqa: E402
from docx.shared import Cm, Pt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NUMBERS_DEFAULT = HERE.parent / "results" / "numbers_asec.json"
NUMBERS_MD5 = "5ad001dc8e8756de0dcc029b37485d39"      # results/numbers_asec.json
OUT_NAME = "ASEC2026_Proceedings_Lawal_VS-HGNN"
FIGDIR_NAME = "proceedings_figures"

TITLE = ("VS-HGNN: Vulnerability-Specific Attention over Typed Contract Graphs for Leakage-Controlled "
         "Smart Contract Vulnerability Detection")
AUTHORS = ["Hamisu Lawal Ahmed", "Nurudeen Ibrahim Mahmud", "Muhammad Aliyu Suleiman", "Salisu Yusuf Ibrahim"]
AFFIL = "Department of Computer Science, Faculty of Computing, Nile University of Nigeria, Abuja 900221, Nigeria"
EMAIL = "243330011@nileuniversity.edu.ng"
PRESENTED = ("Presented at the 7th International Electronic Conference on Applied Sciences (ASEC 2026), "
             "14 to 16 December 2026; Available online: https://sciforum.net/paper/38861.")
# The copy-edits MDPI applied to the submitted abstract when it was published (checked against the Sciforum page).
PUBLISHED_EDITS = [
    ("reentrancy, access-control and other", "reentrancy, access control and other"),
    ("test split of 4,293 contracts VS-HGNN", "test split of 4,293 contracts, VS-HGNN"),
    ("vulnerability-specific attention by a single", "vulnerability-specific attention with a single"),
    ("of SmartBugs-Curated the model", "of SmartBugs-Curated, the model"),
    ("0.382 for Mythril, neither difference significant; four of six",
     "0.382 for Mythril; neither difference was significant; and four of six"),
]

V = ["reentrancy", "arithmetic", "unchecked_call", "timestamp", "access_control", "front_running",
     "denial_of_service"]
V8 = V + ["bad_randomness"]
L = {"reentrancy": "Reentrancy", "arithmetic": "Arithmetic", "unchecked_call": "Unchecked call",
     "timestamp": "Timestamp", "access_control": "Access control", "front_running": "Front running",
     "denial_of_service": "Denial of service", "bad_randomness": "Bad randomness"}
MINUS = "\u2212"

# ------------------------------------------------------------------ text column of the MDPI template
INDENT = 4.6                                     # cm; body text starts 2608 twips inside the left margin
COLW = 13.86                                     # cm; 7857 twips, the width of the template's tables

# ------------------------------------------------------------------ colours (Okabe-Ito, colour-blind safe)
BLUE, SKY, VERM, GREY, NAVY = "#0072B2", "#56B4E9", "#D55E00", "#8c8c8c", "#1f3a68"


# ================================================================== numbers
def f3(x):
    return f"{x:.3f}".replace("-", MINUS)


def f2(x):
    return f"{x:.2f}".replace("-", MINUS)


def sg(x, nd=3):
    s = f"{x:+.{nd}f}"
    return s.replace("-", MINUS) if s[0] == "-" else s


def ci(c, nd=3):
    return f"{c[0]:.{nd}f} to {c[1]:.{nd}f}".replace("-", MINUS)


def cib(c, nd=3):
    return f"[{c[0]:.{nd}f}, {c[1]:.{nd}f}]".replace("-", MINUS)


def p_half_up(p, nd=3):
    return str(Decimal(str(p)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def pfmt(p):
    return "p < 0.001" if p < 0.0005 else f"p = {p_half_up(p, 3 if p < 0.05 else 2)}"


def load(numbers_path):
    raw = Path(numbers_path).read_bytes()
    md5 = hashlib.md5(raw).hexdigest()
    if md5 != NUMBERS_MD5:
        sys.exit(f"numbers.json md5 {md5} is not the paper's evaluation file {NUMBERS_MD5}; refusing to build")
    return json.loads(raw)


def published_abstract(md_path):
    text = Path(md_path).read_text(encoding="utf-8")
    m = re.search(r"^Abstract \(\d+ words\): (.+)$", text, re.M)
    a = m.group(1).strip()
    for old, new in PUBLISHED_EDITS:
        assert a.count(old) == 1, f"abstract edit not found once: {old!r}"
        a = a.replace(old, new)
    kw = re.search(r"^Keywords: (.+)$", text, re.M).group(1).strip()
    return a, kw


def check_abstract_numbers(D, abstract):
    ID, AB, CU, S, SD = D["in_domain"], D["ablation"], D["curated"], D["splits"], D["seeds"]["summary"]
    want = {
        "47,398": None, f"{D['build']['records']:,}": "22,060", f"{S['test']['n']:,}": "4,293",
        f3(ID["macro_f1"]): "0.864", f"{ID['ci']['ci'][0]:.3f} to {ID['ci']['ci'][1]:.3f}": "0.849 to 0.877",
        f3(ID["baseline_ci"]["tfidf_logreg"]["macro_f1"]): "0.760", f"{SD['macro'][0]:.3f}": "0.858",
        f"standard deviation {SD['macro'][1]:.3f}": "standard deviation 0.006", f3(AB["paired"]["delta"]): "0.017",
        f"p = {p_half_up(AB['paired']['p'])}": "p = 0.007", f3(CU["macro_f1"]): "0.367",
        f3(CU["slither"]["macro_f1"]): "0.320", f3(CU["mythril"]["macro_f1"]): "0.382",
        f3(D["sep10_solidifi_to_curated"]["macro_f1"]): "0.237", f"{CU['n']} human-annotated": "142 human-annotated",
    }
    for got, exp in want.items():
        if exp is not None:
            assert got == exp, f"numbers.json gives {got}, the abstract says {exp}"
        assert got in abstract, f"{got!r} not in the abstract"


# ================================================================== figures
def _style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 7.5,
                         "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.dpi": 600})


def fig_pipeline(path):
    W, H = COLW / 2.54, 1.75
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#eef3f8", ec=NAVY, size=7, bold_first=True):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=0.7))
        lines = text.split("\n")
        if bold_first:
            ax.text(x + w / 2, y + h / 2 + (len(lines) - 1) * 1.9, lines[0], ha="center", va="center", size=size,
                    weight="bold", color="#1a1a1a")
            for i, ln in enumerate(lines[1:], 1):
                ax.text(x + w / 2, y + h / 2 + (len(lines) - 1) * 1.9 - i * 3.8, ln, ha="center", va="center",
                        size=size - 0.9, color="#333333")
        else:
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", size=size, color="#1a1a1a")

    def arrow(x0, x1, y0, y1=None):
        ax.annotate("", xy=(x1, y1 if y1 is not None else y0), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color=NAVY, mutation_scale=7, shrinkA=0, shrinkB=0))

    yc = 18
    box(0.3, 11.5, 11.4, 13, "Solidity\nsource code")
    arrow(11.9, 14.6, yc)
    box(14.8, 7, 23.6, 22, "Typed semantic graph\n6 node types\n13 edge relations\n114-dim node features", size=6.8)
    arrow(38.6, 41.2, yc)
    box(41.4, 7, 18.6, 22, "Shared encoder\nR-GCN, 3 layers\n128 dims, ReLU,\nlayer norm, dropout", size=6.8)
    # eight class-specific modules
    x0, w, h, gap = 64.5, 23.5, 3.25, 0.7
    top = 34.6
    ax.text(x0 + w / 2, top + 1.0, "Per class: attention (4 heads) + classifier", ha="center", va="bottom",
            size=6.2, color="#1a1a1a")
    for i, v in enumerate(V8):
        y = top - (i + 1) * h - i * gap
        ax.add_patch(FancyBboxPatch((x0, y), w, h, boxstyle="round,pad=0,rounding_size=0.8",
                                    fc="#fdf1e8" if v != "bad_randomness" else "#f2f2f2", ec=VERM if v != "bad_randomness" else GREY, lw=0.6))
        ax.text(x0 + w / 2, y + h / 2, L[v], ha="center", va="center", size=6.4, color="#1a1a1a")
        arrow(60.2, x0 - 0.2, yc, y + h / 2)
        arrow(x0 + w + 0.2, 91.3, y + h / 2, y + h / 2)
    ax.text(95.8, yc + 5.5, "p", ha="center", va="center", size=7.5, style="italic")
    ax.text(95.8, yc + 1.2, "per class,", ha="center", va="center", size=6.2)
    ax.text(95.8, yc - 2.4, "frozen", ha="center", va="center", size=6.2)
    ax.text(95.8, yc - 6.0, "thresholds", ha="center", va="center", size=6.2)
    fig.savefig(path, dpi=600)
    plt.close(fig)


def fig_ablation(path, D):
    A = D["ablation_splits"]
    seeds = [s["seed"] for s in A["splits"]]
    mp = {p["seed"]: p for p in A["meanpool"]["pairings"]}
    fig, ax = plt.subplots(figsize=(COLW / 2.54, 2.15))
    fig.subplots_adjust(left=0.135, right=0.99, top=0.84, bottom=0.13)
    xs = range(len(seeds))
    first = {"run1": True, "run2": True, "mp": True}
    for i, s in enumerate(A["splits"]):
        reps = s["replicates"]
        r1 = [r for r in reps if r["source"] in ("cpu", "mps")][0]
        r2 = [r for r in reps if r["source"] == "cuda"]
        for r, dx, col, mk, key, lab in [(r1, -0.18, BLUE, "o", "run1", "Shared attention, run 1"),
                                         (r2[0] if r2 else None, -0.06, SKY, "s", "run2", "Shared attention, run 2 (CUDA)")]:
            if r is None:
                continue
            ax.errorbar(i + dx, r["delta"], yerr=[[r["delta"] - r["ci"][0]], [r["ci"][1] - r["delta"]]], fmt=mk,
                        ms=4.2, color=col, mec="white", mew=0.5, elinewidth=0.9, capsize=0,
                        label=lab if first[key] else None)
            first[key] = False
        p = mp[s["seed"]]
        ax.errorbar(i + 0.14, p["delta"], yerr=[[p["delta"] - p["ci"][0]], [p["ci"][1] - p["delta"]]], fmt="^",
                    ms=4.6, color=VERM, mec="white", mew=0.5, elinewidth=0.9, capsize=0,
                    label="Mean pooling" if first["mp"] else None)
        first["mp"] = False
    ax.axhline(0, color="#555555", lw=0.6)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"Seed {s}" + (" (reference)" if s == 42 else "") for s in seeds])
    ax.set_xlim(-0.5, len(seeds) - 0.5)
    ax.set_ylabel("Macro-F1 difference\n(VS-HGNN minus variant)", labelpad=3)
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.5)
    ax.set_axisbelow(True)
    h, lab = ax.get_legend_handles_labels()
    order = [lab.index(x) for x in ("Shared attention, run 1", "Shared attention, run 2 (CUDA)", "Mean pooling")]
    ax.legend([h[i] for i in order], [lab[i] for i in order], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
              frameon=False, handletextpad=0.3, columnspacing=1.2)
    fig.savefig(path, dpi=600)
    plt.close(fig)


def fig_transfer(path, D):
    ID, CU = D["in_domain"]["per_class"], D["curated"]["per_class"]
    sin, sout = D["sep10_solidifi_in_domain"]["auroc"], D["sep10_solidifi_to_curated"]["auroc"]
    six = ["reentrancy", "arithmetic", "unchecked_call", "timestamp", "access_control", "denial_of_service"]
    sol = [("reentrancy", "reentrancy"), ("overflow", "arithmetic"), ("unchecked_call", "unchecked_call"),
           ("timestamp", "timestamp"), ("access_control", "access_control"), ("front_running", "front_running")]
    fig, axes = plt.subplots(1, 2, figsize=(COLW / 2.54, 2.05), sharex=True)
    fig.subplots_adjust(left=0.185, right=0.985, top=0.78, bottom=0.18, wspace=0.78)
    panels = [(axes[0], "(a) Trained on SmartBugs-Wild", [(L[c], ID[c]["AUROC"], CU[c]["AUROC"]) for c in six],
               "Own test split"),
              (axes[1], "(b) Trained on SolidiFI", [(L[c], sin[k], sout[k]) for k, c in sol], "Own test split")]
    for ax, title, rows, lab_in in panels:
        rows = rows[::-1]
        for j, (name, a_in, a_out) in enumerate(rows):
            ax.plot([a_out, a_in], [j, j], color="#c8c8c8", lw=1.2, zorder=1)
            ax.scatter(a_in, j, s=20, color=BLUE, edgecolor="white", lw=0.5, zorder=3,
                       label=lab_in if j == 0 else None)
            ax.scatter(a_out, j, s=22, marker="D", color=VERM, edgecolor="white", lw=0.5, zorder=3,
                       label="SmartBugs-Curated" if j == 0 else None)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[0] for r in rows])
        ax.axvline(0.5, color="#555555", lw=0.6, ls=(0, (3, 2)))
        ax.set_xlim(0.4, 1.03)
        ax.set_xlabel("AUROC")
        ax.set_title(title, loc="left", pad=4)
        ax.xaxis.grid(True, color="#e6e6e6", lw=0.5)
        ax.set_axisbelow(True)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, ["In distribution (own test split)", "SmartBugs-Curated (human labels)"], loc="upper center",
               bbox_to_anchor=(0.55, 1.0), ncol=2, frameon=False, handletextpad=0.2, columnspacing=1.5)
    fig.savefig(path, dpi=600)
    plt.close(fig)


# ================================================================== OMML (Word equations), after thesis_build/omml.py
NS = ('xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" '
      'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"')
MRPR = '<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr>'
CTRL = f"<m:ctrlPr>{MRPR}</m:ctrlPr>"


def mv(text):
    return f'<m:r>{MRPR}<m:t xml:space="preserve">{escape(text)}</m:t></m:r>'


def mt(text):
    return f'<m:r><m:rPr><m:sty m:val="p"/></m:rPr>{MRPR}<m:t xml:space="preserve">{escape(text)}</m:t></m:r>'


def msub(base, s):
    return f"<m:sSub><m:sSubPr>{CTRL}</m:sSubPr><m:e>{base}</m:e><m:sub>{s}</m:sub></m:sSub>"


def mfrac(num, den):
    return f"<m:f><m:fPr>{CTRL}</m:fPr><m:num>{num}</m:num><m:den>{den}</m:den></m:f>"


def msum(lower, body):
    pr = '<m:chr m:val="\u2211"/><m:limLoc m:val="undOvr"/><m:supHide m:val="1"/>' + CTRL
    return f"<m:nary><m:naryPr>{pr}</m:naryPr><m:sub>{lower}</m:sub><m:sup></m:sup><m:e>{body}</m:e></m:nary>"


def md(*parts, beg="(", end=")"):
    pr = (f'<m:begChr m:val="{escape(beg)}"/>' if beg != "(" else "") + (f'<m:endChr m:val="{escape(end)}"/>' if end != ")" else "")
    return f"<m:d><m:dPr>{pr}{CTRL}</m:dPr>" + "".join(f"<m:e>{p}</m:e>" for p in parts) + "</m:d>"


def mnor(text):
    return f'<m:r><m:rPr><m:nor/></m:rPr>{MRPR}<m:t xml:space="preserve">{escape(text)}</m:t></m:r>'


def mfunc(name, arg):
    fn = mnor(name) if name == "ReLU" else mt(name)
    return f"<m:func><m:funcPr>{CTRL}</m:funcPr><m:fName>{fn}</m:fName><m:e>{arg}</m:e></m:func>"


def omath(*parts):
    return parse_xml(f"<m:oMath {NS}>" + "".join(parts) + "</m:oMath>")


c_, v_, k_, i_ = mv("c"), mv("v"), mv("k"), mv("i")
h_v = msub(mv("h"), mv("v"))


def alpha(k):
    return msub(mv("α"), c_ + mt(",") + k) + md(v_)


def wsum(k):
    return msum(v_ + mt("∈") + mv("V"), alpha(k) + h_v)


EQ = {
    "attn": [alpha(k_), mt(" = "),
             mfrac(mfunc("exp", md(msub(mv("a"), c_ + mt(",") + k_) + md(v_))),
                   msum(mv("u") + mt("∈") + mv("V"), mfunc("exp", md(msub(mv("a"), c_ + mt(",") + k_) + md(mv("u")))))),
             mt(",   "), msub(mv("a"), c_) + md(v_), mt(" = "), msub(mv("U"), c_),
             mfunc("tanh", md(msub(mv("W"), c_) + h_v))],
    "pool": [msub(mv("g"), c_), mt(" = "),
             mfunc("ReLU", md(msub(mv("M"), c_) + md(wsum(mt("1")) + mt(" ‖ … ‖ ") + wsum(mt("4")), beg="[", end="]"))),
             mt(",   "), msub(mv("p"), c_), mt(" = "), mv("σ") + md(msub(mv("f"), c_) + md(msub(mv("g"), c_)))],
    "loss": [mv("ℒ"), mt(" = "), mt("−"),
             msum(i_, msum(c_, msub(mv("m"), i_ + c_) + md(
                 msub(mv("w"), c_) + msub(mv("y"), i_ + c_) + mfunc("log", msub(mv("p"), i_ + c_)) + mt(" + ")
                 + md(mt("1 − ") + msub(mv("y"), i_ + c_)) + mfunc("log", md(mt("1 − ") + msub(mv("p"), i_ + c_))),
                 beg="[", end="]")))],
}
INL = {
    "hv": h_v, "c": c_, "V": mv("V"), "Wc": msub(mv("W"), c_), "Uc": msub(mv("U"), c_), "Mc": msub(mv("M"), c_),
    "k": k_ + mt(" = 1, …, 4"), "fc": msub(mv("f"), c_), "sigma": mv("σ"), "mic": msub(mv("m"), i_ + c_),
    "wc": msub(mv("w"), c_), "i": i_, "gc": msub(mv("g"), c_),
}


# ================================================================== document writer
TOKEN = re.compile(r"(⟪[^⟫]+⟫|\[\[[cfte]:[^\]]+\]\]|==[^=]+==|\*\*[^*]+\*\*|\*[^*\s][^*]*\*)")


def _pstyle(el):
    ps = el.find(qn("w:pPr") + "/" + qn("w:pStyle"))
    return ps.get(qn("w:val")) if ps is not None else None


def open_template(path):
    """The MDPI file is a Word template (.dot name, OOXML content); python-docx opens it once the main part is
    declared a document instead of a template."""
    zin = zipfile.ZipFile(io.BytesIO(Path(path).read_bytes()))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "[Content_Types].xml":
                data = data.replace(b"wordprocessingml.template.main+xml", b"wordprocessingml.document.main+xml")
            zout.writestr(item, data)
    buf.seek(0)
    return Document(buf)


class Paper:
    def __init__(self, refs, template):
        self.refs = refs                     # key -> reference text (ACS style, as MDPI asks)
        self.cite_no, self.fig_no, self.tab_no, self.eq_no = {}, {}, {}, {}
        self.doc = open_template(template)
        self._strip_template()

    def _strip_template(self):
        """Keep the template's first page (front matter, the floating box with editor, dates and licence, the rule
        under the keywords), its styles, headers, footers, line numbering and the closing publisher's note; drop
        the sample body, its sample pictures and the template's key-map customisations."""
        body = self.doc.element.body
        kids = list(body)
        line = next(i for i, el in enumerate(kids) if el.tag == qn("w:p") and _pstyle(el) == "MDPI19line")
        self.notes = next(copy.deepcopy(el) for el in kids if el.tag == qn("w:p") and _pstyle(el) == "MDPI63notes")
        for el in kids[line + 1:]:
            if el.tag != qn("w:sectPr"):
                body.remove(el)
        part = self.doc.part
        for rid, rel in list(part.rels.items()):
            implicit_ok = rel.reltype.endswith("/image") or rel.reltype.endswith("/hyperlink")
            if (implicit_ok and part._rel_ref_count(rid) == 0) or "keyMapCustomizations" in rel.reltype:
                part.rels.pop(rid)

    def finish(self):
        body = self.doc.element.body
        sect = body.find(qn("w:sectPr"))
        sect.addprevious(self.notes)
        # the template's section carries a right-to-left layout flag; Word ignores it for English text, but
        # LibreOffice mirrors every table and equation row by it, so it is removed
        bidi = sect.find(qn("w:bidi"))
        if bidi is not None:
            sect.remove(bidi)

    # -------------------------------------------------------------- numbering in order of appearance
    def number(self, blocks):
        for b in blocks:
            texts = [x for x in b[1:] if isinstance(x, str)]
            if b[0] == "fig":
                self.fig_no.setdefault(b[1], len(self.fig_no) + 1)
            if b[0] == "tab":
                self.tab_no.setdefault(b[1], len(self.tab_no) + 1)
            if b[0] == "eq":
                self.eq_no.setdefault(b[1], len(self.eq_no) + 1)
            for t in texts:
                for keys in re.findall(r"\[\[c:([^\]]+)\]\]", t):
                    for k in keys.split(","):
                        assert k in self.refs, f"unknown reference {k}"
                        self.cite_no.setdefault(k, len(self.cite_no) + 1)
            if b[0] == "tab":
                for row in b[3]:
                    for cell in row:
                        for keys in re.findall(r"\[\[c:([^\]]+)\]\]", str(cell)):
                            for k in keys.split(","):
                                self.cite_no.setdefault(k, len(self.cite_no) + 1)
        unused = set(self.refs) - set(self.cite_no)
        assert not unused, f"references never cited: {sorted(unused)}"

    def _cites(self, keys):
        nums = sorted(self.cite_no[k] for k in keys.split(","))
        out, i = [], 0
        while i < len(nums):
            j = i
            while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
                j += 1
            out.append(f"{nums[i]}–{nums[j]}" if j - i >= 2 else ",".join(str(n) for n in nums[i:j + 1]))
            i = j + 1
        return "[" + ",".join(out) + "]"

    # -------------------------------------------------------------- inline text
    def runs(self, par, text, size=None):
        for part in TOKEN.split(text):
            if not part:
                continue
            if part.startswith("⟪"):
                par._p.append(omath(INL[part[1:-1]]))
                continue
            if part.startswith("[["):
                kind, key = part[2], part[4:-2]
                txt = {"c": lambda: self._cites(key), "f": lambda: f"Figure {self.fig_no[key]}",
                       "t": lambda: f"Table {self.tab_no[key]}", "e": lambda: f"({self.eq_no[key]})"}[kind]()
                r = par.add_run(txt)
            elif part.startswith("=="):
                r = par.add_run(part[2:-2])
                r.font.highlight_color = WD_COLOR_INDEX.YELLOW
            elif part.startswith("**"):
                r = par.add_run(part[2:-2])
                r.bold = True
            elif part.startswith("*"):
                r = par.add_run(part[1:-1])
                r.italic = True
            else:
                r = par.add_run(part)
            if size:
                r.font.size = Pt(size)

    def para(self, text, style="MDPI_3.1_text", size=None):
        p = self.doc.add_paragraph(style=style)
        self.runs(p, text, size)
        return p

    # -------------------------------------------------------------- blocks
    def render(self, blocks, figdir):
        for b in blocks:
            kind = b[0]
            if kind in ("h1", "h2"):     # the template's heading styles do not keep with the next paragraph
                h = self.para(b[1], "MDPI_2.1_heading1" if kind == "h1" else "MDPI_2.2_heading2")
                h.paragraph_format.keep_with_next = True
            elif kind == "p":
                self.para(b[1], "MDPI_3.1_text")
            elif kind == "pc":
                self.para(b[1], "MDPI_3.2_text_no_indent")
            elif kind == "eq":
                self.equation(b[1])
            elif kind == "fig":
                _, key, fname, caption = b
                p = self.doc.add_paragraph(style="MDPI_5.2_figure")
                p.paragraph_format.left_indent = Cm(INDENT)
                p.paragraph_format.keep_with_next = True
                p.add_run().add_picture(str(figdir / fname), width=Cm(COLW))
                c = self.doc.add_paragraph(style="MDPI_5.1_figure_caption")
                r = c.add_run(f"Figure {self.fig_no[key]}. ")
                r.bold = True
                self.runs(c, caption)
            elif kind == "tab":
                self.table(*b[1:])
            elif kind == "refs":
                for k in sorted(self.cite_no, key=self.cite_no.get):
                    p = self.doc.add_paragraph(style="MDPI_8.1_references")
                    ppr = p._p.get_or_add_pPr()
                    ppr.append(parse_xml(f'<w:numPr {nsdecls("w")}><w:ilvl w:val="0"/><w:numId w:val="4"/></w:numPr>'))
                    ppr.append(parse_xml(f'<w:ind {nsdecls("w")} w:left="425" w:hanging="425"/>'))
                    self.runs(p, self.refs[k])
            elif kind == "back":
                p = self.doc.add_paragraph(style="MDPI_6.2_back_matter")
                r = p.add_run(b[1] + " ")
                r.bold = True
                self.runs(p, b[2])

    def equation(self, key):
        """As in the template: a borderless two-cell table in the text column, the equation centred in the first
        cell (MDPI_3.9_equation) and its number in the second (MDPI_3.a_equation_number)."""
        eq_id, no_id = self.doc.styles["MDPI_3.9_equation"].style_id, self.doc.styles["MDPI_3.a_equation_number"].style_id
        tbl = parse_xml(
            f'<w:tbl {nsdecls("w")}><w:tblPr><w:tblW w:w="7859" w:type="dxa"/><w:tblInd w:w="2608" w:type="dxa"/>'
            '<w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="0" w:type="dxa"/><w:right w:w="0" w:type="dxa"/>'
            '</w:tblCellMar><w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" w:firstColumn="1" w:lastColumn="0" '
            'w:noHBand="0" w:noVBand="1"/></w:tblPr><w:tblGrid><w:gridCol w:w="7428"/><w:gridCol w:w="431"/></w:tblGrid>'
            '<w:tr><w:trPr><w:cantSplit/></w:trPr><w:tc><w:tcPr><w:tcW w:w="7428" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
            f'<w:p><w:pPr><w:pStyle w:val="{eq_id}"/></w:pPr></w:p></w:tc>'
            '<w:tc><w:tcPr><w:tcW w:w="431" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
            f'<w:p><w:pPr><w:pStyle w:val="{no_id}"/></w:pPr><w:r><w:t>({self.eq_no[key]})</w:t></w:r></w:p></w:tc></w:tr></w:tbl>')
        tbl.find(".//" + qn("w:p")).append(omath(*EQ[key]))
        self.doc.element.body.find(qn("w:sectPr")).addprevious(tbl)

    def table(self, key, title, rows, widths, note, summary_rows=0, size=9):
        """Template table: a rule above and below (1 pt), a thin rule under the header, no cell padding."""
        cap = self.doc.add_paragraph(style="MDPI_4.1_table_caption")
        cap.paragraph_format.keep_with_next = True
        r = cap.add_run(f"Table {self.tab_no[key]}. ")
        r.bold = True
        self.runs(cap, title)
        t = self.doc.add_table(rows=len(rows), cols=len(rows[0]))
        tblPr = t._tbl.tblPr
        el = tblPr.find(qn("w:tblStyle"))
        if el is not None:
            tblPr.remove(el)
        tw = tblPr.find(qn("w:tblW"))
        tw.set(qn("w:w"), str(round(sum(widths) / 2.54 * 1440)))
        tw.set(qn("w:type"), "dxa")
        look = tblPr.find(qn("w:tblLook"))
        look.addprevious(parse_xml(f'<w:tblInd {nsdecls("w")} w:w="2608" w:type="dxa"/>'))
        look.addprevious(parse_xml(
            f'<w:tblBorders {nsdecls("w")}><w:top w:val="single" w:sz="8" w:space="0" w:color="auto"/>'
            '<w:left w:val="nil"/><w:bottom w:val="single" w:sz="8" w:space="0" w:color="auto"/>'
            '<w:right w:val="nil"/><w:insideH w:val="nil"/><w:insideV w:val="nil"/></w:tblBorders>'))
        look.addprevious(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
        look.addprevious(parse_xml(f'<w:tblCellMar {nsdecls("w")}><w:left w:w="0" w:type="dxa"/>'
                                   '<w:right w:w="0" w:type="dxa"/></w:tblCellMar>'))
        grid = t._tbl.tblGrid
        for gc, w in zip(grid.findall(qn("w:gridCol")), widths):
            gc.set(qn("w:w"), str(round(w / 2.54 * 1440)))
        for i, row in enumerate(rows):
            tr = t.rows[i]._tr
            if i == 0:
                tr.get_or_add_trPr().append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
            tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
            for j, val in enumerate(row):
                cell = t.cell(i, j)
                cell.width = Cm(widths[j])
                tcPr = cell._tc.get_or_add_tcPr()
                if i == 0:
                    tcPr.append(parse_xml(f'<w:tcBorders {nsdecls("w")}><w:bottom w:val="single" w:sz="4" '
                                          'w:space="0" w:color="auto"/></w:tcBorders>'))
                if summary_rows and i == len(rows) - int(summary_rows):
                    tcPr.append(parse_xml(f'<w:tcBorders {nsdecls("w")}><w:top w:val="single" w:sz="4" '
                                          'w:space="0" w:color="auto"/></w:tcBorders>'))
                tcPr.append(parse_xml(f'<w:vAlign {nsdecls("w")} w:val="center"/>'))
                p = cell.paragraphs[0]
                p.style = self.doc.styles["MDPI_4.2_table_body"]
                if j == 0:
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                self.runs(p, str(val), size)
                p.paragraph_format.keep_with_next = bool(note) or i < len(rows) - 1
                if i == 0:
                    for rr in p.runs:
                        rr.bold = True
        if note:
            n = self.doc.add_paragraph(style="MDPI_4.3_table_footer")
            self.runs(n, note)


# ================================================================== references (ACS style; each checked against the publisher, dblp or arXiv)
REFS = {
    "feist": "Feist, J.; Grieco, G.; Groce, A. Slither: A Static Analysis Framework for Smart Contracts. In Proceedings "
             "of the 2019 IEEE/ACM 2nd International Workshop on Emerging Trends in Software Engineering for "
             "Blockchain (WETSEB), Montreal, QC, Canada, 27 May 2019; pp. 8–15.",
    "mythril": "ConsenSys. Mythril: Security Analysis Tool for EVM Bytecode. Available online: "
               "https://github.com/ConsenSys/mythril (accessed on 29 December 2026).",
    "durieux": "Durieux, T.; Ferreira, J.F.; Abreu, R.; Cruz, P. Empirical Review of Automated Analysis Tools on "
               "47,587 Ethereum Smart Contracts. In Proceedings of the IEEE/ACM 42nd International Conference on "
               "Software Engineering (ICSE), Seoul, Republic of Korea, 2020; pp. 530–541.",
    "tann": "Tann, W.J.-W.; Han, X.J.; Gupta, S.S.; Ong, Y.-S. Towards Safer Smart Contracts: A Sequence Learning "
            "Approach to Detecting Security Threats. *arXiv* **2018**, arXiv:1811.06632.",
    "contractward": "Wang, W.; Song, J.; Xu, G.; Li, Y.; Wang, H.; Su, C. ContractWard: Automated Vulnerability "
                    "Detection Models for Ethereum Smart Contracts. *IEEE Trans. Netw. Sci. Eng.* **2021**, *8*, "
                    "1133–1144.",
    "zhuang": "Zhuang, Y.; Liu, Z.; Qian, P.; Liu, Q.; Wang, X.; He, Q. Smart Contract Vulnerability Detection Using "
              "Graph Neural Networks. In Proceedings of the Twenty-Ninth International Joint Conference on "
              "Artificial Intelligence (IJCAI), Yokohama, Japan, 2020; pp. 3283–3290.",
    "liu": "Liu, Z.; Qian, P.; Wang, X.; Zhuang, Y.; Qiu, L.; Wang, X. Combining Graph Neural Networks with Expert "
           "Knowledge for Smart Contract Vulnerability Detection. *IEEE Trans. Knowl. Data Eng.* **2023**, *35*, "
           "1296–1310.",
    "dagnn": "Zhen, Z.; Zhao, X.; Zhang, J.; Wang, Y.; Chen, H. DA-GNN: A Smart Contract Vulnerability Detection "
             "Method Based on Dual Attention Graph Neural Network. *Comput. Netw.* **2024**, *242*, 110238.",
    "ghaleb": "Ghaleb, A.; Pattabiraman, K. How Effective Are Smart Contract Analysis Tools? Evaluating Smart Contract "
              "Static Analysis Tools Using Bug Injection. In Proceedings of the 29th ACM SIGSOFT International "
              "Symposium on Software Testing and Analysis (ISSTA), Virtual Event, USA, 2020; pp. 415–427.",
    "disl": "Morello, G.; Eshghie, M.; Bobadilla, S.; Monperrus, M. DISL: Fueling Research with a Large Dataset of "
            "Solidity Smart Contracts. *arXiv* **2024**, arXiv:2403.16861.",
    "iuliano": "Iuliano, G.; Di Nucci, D. Smart Contract Vulnerabilities, Tools, and Benchmarks: An Updated "
               "Systematic Literature Review. *J. Syst. Softw.* **2026**, *236*, 112788.",
    "allamanis": "Allamanis, M. The Adverse Effects of Code Duplication in Machine Learning Models of Code. In "
                 "Proceedings of the 2019 ACM SIGPLAN International Symposium on New Ideas, New Paradigms, and "
                 "Reflections on Programming and Software (Onward!), Athens, Greece, 2019; pp. 143–153.",
    "smartbugs": "Ferreira, J.F.; Cruz, P.; Durieux, T.; Abreu, R. SmartBugs: A Framework to Analyze Solidity Smart "
                 "Contracts. In Proceedings of the 35th IEEE/ACM International Conference on Automated Software "
                 "Engineering (ASE), Melbourne, Australia, 2020; pp. 1349–1352.",
    "dasp": "NCC Group. Decentralized Application Security Project (DASP) Top 10. 2018. Available online: "
            "https://dasp.co (accessed on 29 December 2026).",
    "rgcn": "Schlichtkrull, M.; Kipf, T.N.; Bloem, P.; van den Berg, R.; Titov, I.; Welling, M. Modeling Relational "
            "Data with Graph Convolutional Networks. In *The Semantic Web, ESWC 2018*; Lecture Notes in Computer "
            "Science; Springer: Cham, Switzerland, 2018; Volume 10843, pp. 593–607.",
    "efron": "Efron, B.; Tibshirani, R.J. *An Introduction to the Bootstrap*; Chapman & Hall: New York, NY, USA, 1993.",
}


# ================================================================== content
def content(D):
    ID, AB, CU, S, B, G = D["in_domain"], D["ablation"], D["curated"], D["splits"], D["build"], D["graphs"]
    SD, A, TR = D["seeds"], D["ablation_splits"], D["train"]
    PC, TF = ID["per_class"], ID["baseline_ci"]["tfidf_logreg"]
    PT = ID["paired"]["tfidf_logreg"]
    F = B["filters"]
    sin, sout = D["sep10_solidifi_in_domain"], D["sep10_solidifi_to_curated"]
    MP = A["meanpool"]
    RG = A["vsgnn_replicates"]["summary"]
    split_by_seed = {s["seed"]: s for s in A["splits"]}
    other = [split_by_seed[k] for k in (1, 2, 3)]
    other_deltas = [r["delta"] for s in other for r in s["replicates"]]
    shared_gap = A["summary"]["max_replicate_gap"]
    min_auroc = min(PC[v]["AUROC"] for v in V)
    n_compiled = S["val"]["n"] + S["test"]["n"] + 12912          # the frozen manifest's training count (21,516)
    edge_flow = G["edge_type_share"]["DFG_def_use"] + G["edge_type_share"]["DFG_state_read"] + G["edge_type_share"]["DFG_state_update"]
    tr = CU["transfer"]["timestamp"]
    lr = CU["label_rule"]
    six = ["reentrancy", "unchecked_call", "timestamp", "denial_of_service"]
    pos_ab = sum(1 for v in V if AB["paired"]["per_class"][v]["delta"] > 0)
    thr = TR["thresholds"]
    assert n_compiled == 21516
    sl_ver = CU["slither_run"]["version"]
    my_ver = re.search(r"v?(\d+\.\d+\.\d+)", CU["mythril_run"]["version"]).group(1)
    assert (sl_ver, my_ver) == ("0.11.6", "0.24.8")
    assert [thr[v] for v in ("reentrancy", "arithmetic", "unchecked_call")] == [0.7, 0.6, 0.9]
    assert all(thr[v] == 0.95 for v in ("timestamp", "access_control", "front_running", "denial_of_service"))
    best3 = sorted(V, key=lambda v: -PT["per_class"][v]["delta"])[:3]
    assert best3 == ["access_control", "unchecked_call", "timestamp"], best3
    assert all(PT["per_class"][v]["delta"] > 0 for v in V)
    # the comparison of strengths on Curated, checked rather than asserted in prose only
    f1 = {"VS-HGNN": {v: CU["per_class"][v]["f1"] for v in V8}, "Slither": CU["slither_run"]["per_class_f1"],
          "Mythril": CU["mythril_run"]["per_class_f1"]}
    best = {v: max(f1, key=lambda m: f1[m][v]) for v in ("timestamp", "denial_of_service", "reentrancy",
                                                        "unchecked_call", "arithmetic", "access_control")}
    assert best == {"timestamp": "VS-HGNN", "denial_of_service": "VS-HGNN", "reentrancy": "Slither",
                    "unchecked_call": "Slither", "arithmetic": "Mythril", "access_control": "Mythril"}, best
    assert all(SD["summary"][k][0] - SD["summary"][k][1] <= SD["runs"]["42"][k] <= SD["summary"][k][0] + SD["summary"][k][1]
               for k in ("macro", "tfidf", "delta_tfidf", "curated"))
    assert MP["summary"]["intervals_excluding_zero_for_vsgnn"] == 4

    blocks = []
    add = blocks.append
    # ---------------------------------------------------------------- 1
    add(("h1", "1. Introduction"))
    add(("p", "Smart contracts are programs whose code and state are stored on a public blockchain. Once deployed "
         "they cannot be patched, so a defect such as reentrancy, an unchecked low-level call or missing access "
         "control remains exploitable for the lifetime of the contract. Static and symbolic analysers such as "
         "Slither [[c:feist]] and Mythril [[c:mythril]] detect many of these defects with hand-written rules, but "
         "they disagree with one another, and together they detect only 42% of the vulnerabilities of an annotated "
         "benchmark [[c:durieux]]. Learning-based detectors have been proposed to close this gap, from sequence "
         "models over tokens or opcodes [[c:tann,contractward]] to graph neural networks (GNNs) over contract "
         "graphs [[c:zhuang,liu,dagnn]]."))
    add(("p", "The published results of learned detectors are difficult to compare, for three recurring reasons. "
         "First, many studies evaluate on a few hundred contracts, often with bugs injected by a generator such as "
         "SolidiFI [[c:ghaleb]]. Second, larger corpora are usually labelled by the same analysis tools that the "
         "detector is meant to improve upon, so a high score may only show that the detector imitates a tool. "
         "Third, deployed contracts are very often copies of other contracts [[c:disl]], duplicate checking has "
         "rarely been part of smart-contract benchmarks [[c:iuliano]], and code duplication is known to inflate the "
         "measured performance of machine-learning models of code [[c:allamanis]]."))
    add(("p", "This paper presents VS-HGNN, which compiles each Solidity contract to a typed semantic graph, "
         "encodes it with a relational graph convolutional network and pools it through one attention module per "
         "vulnerability class, and evaluates it under a protocol that addresses these problems: masked "
         "tool-consensus labels, duplicate removal before splitting, paired bootstrap comparisons, a comparison with "
         "the static analysers on human labels only, and an injected-bug benchmark used only as a leakage case study."))
    # ---------------------------------------------------------------- 2
    add(("h1", "2. Materials and Methods"))
    add(("h2", "2.1. Data and Labels"))
    add(("p", "The training corpus is drawn from the 47,398 Solidity contracts of SmartBugs-Wild and from "
         "SmartBugs-Results, the findings of nine analysis tools on these contracts [[c:durieux,smartbugs]]. "
         "Findings are mapped to the DASP-10 categories [[c:dasp]] with the mapping of the SmartBugs framework, "
         "and eight categories are used: reentrancy, arithmetic, unchecked low-level calls, time manipulation "
         "(timestamp), access control, front running, denial of service and bad randomness. For each contract and "
         f"class, a label is positive when at least {B['min_votes']['reentrancy']} distinct tools report the class "
         f"({B['min_votes']['arithmetic']} for arithmetic, because several tools report integer issues in most "
         "contracts written before Solidity 0.8), negative when no tool reports it, and masked when it is reported "
         "by at least one tool but fewer than the threshold. Masked entries are excluded from the loss and from every "
         "metric. The mapped findings on the wild contracts do not cover bad randomness, so this class is masked "
         f"for every wild contract. The corpus consists of all {B['positives_any']:,} contracts with at least one "
         f"positive label and a random sample, with a fixed seed, of {B['negatives_all_clean']:,} contracts with "
         f"none: {B['records']:,} contracts in all ([[t:test]] gives the positives per class)."))
    add(("p", "Two benchmarks are used only for testing. SmartBugs-Curated contains 143 contracts annotated by hand "
         f"with their vulnerable lines and category [[c:smartbugs]]; the {CU['n']} that compile form the "
         f"human-labelled test set. SolidiFI provides 350 files ({D['solidifi']['n']} unique) with injected bugs [[c:ghaleb]] and is "
         "used only in the case study of Section 3.4."))
    add(("h2", "2.2. Duplicates and Splits"))
    add(("p", "While the corpus is built, a contract is skipped when its source is byte-identical to one already kept (same SHA-256 hash), or when it becomes "
         "identical to one already kept once comments, pragma and import lines, letter case and white space are "
         "removed; the second rule is the near-duplicate filter. A wild contract that is identical in this "
         "normalised form to a SmartBugs-Curated contract is removed as well, so that the training data contain no "
         "copy of a human-labelled test contract in this form. The filters removed "
         f"{F['skipped_exact_duplicate']} exact duplicate, {F['skipped_template_duplicate']} near-duplicates and "
         f"{F['skipped_matches_gold_set']} copies of Curated contracts, and {F['missing_source']} contracts without "
         "a source file were skipped. Contracts that differ in identifiers, literals or statements are kept as "
         f"separate contracts. Of the {B['records']:,} contracts, {n_compiled:,} compiled into graphs. They were "
         "split at random, stratified on the presence of any positive label, into about 60% training, 20% "
         f"validation ({S['val']['n']:,} contracts) and 20% test ({S['test']['n']:,} contracts), with seed 42 for "
         "the reference split and seeds 1 to 3 for three repeated splits."))
    add(("h2", "2.3. Contract Graphs"))
    add(("p", "Each contract is compiled with the solc version selected from its pragma, and its abstract syntax "
         "tree is converted to a graph with six node types (contract, function, modifier, statement, expression "
         "and variable) and thirteen edge relations: syntactic parent; control-flow successor, branch and loop-back; "
         "internal, external, delegate and static calls; definition-use, state-read and state-update data flow; "
         "modifier application; and inheritance. The 114-dimensional "
         "node features combine a one-hot node type, hashed bags of the node's tokens and structural attributes, "
         "and twelve numeric attributes such as fan-out and flags for external calls and state writes. In a sample of "
         f"{G['sample']:,} wild contracts the median graph has {int(G['nodes_median'])} nodes and "
         f"{G['edges_median']} edges, {edge_flow:.0f}% of them data-flow edges."))
    add(("fig", "pipeline", "fig1_pipeline.png",
         "Overview of VS-HGNN: a typed semantic graph, a relational encoder shared by all classes, and one "
         "attention module with its own classifier per class. Bad randomness (grey) has no wild training labels."))
    add(("h2", "2.4. Model and Training"))
    add(("p", "A linear layer maps the node features to 128 dimensions, and three relational graph convolution "
         "(R-GCN) layers [[c:rgcn]], each with one weight matrix per relation, ReLU, layer normalisation and "
         "dropout of 0.2, produce node embeddings ⟪hv⟫ ([[f:pipeline]]). The encoder is shared by all classes. For "
         "each class ⟪c⟫, an attention module scores every node with a two-layer network into four heads and "
         "normalises the scores over the nodes ⟪V⟫ of the graph:"))
    add(("eq", "attn"))
    add(("pc", "where ⟪Wc⟫ and ⟪Uc⟫ are the weights of the module (biases omitted) and ⟪k⟫. The four "
         "attention-weighted sums are concatenated and merged into a class-specific graph representation ⟪gc⟫, and "
         "a two-layer classifier ⟪fc⟫ (128, 64 and 1 units) gives the probability of class ⟪c⟫:"))
    add(("eq", "pool"))
    add(("pc", "All eight modules read the same node embeddings, but each module and its classifier are trained "
         "only by the loss term of their own class, so that each can attend to the nodes that characterise its "
         "class, for example external calls followed by state writes for reentrancy. The loss is a masked, "
         "weighted binary cross-entropy summed over contracts ⟪i⟫ and classes ⟪c⟫:"))
    add(("eq", "loss"))
    add(("pc", "where ⟪mic⟫ is 0 for a masked label and 1 otherwise, and ⟪wc⟫ is the ratio of negatives to "
         "positives of class ⟪c⟫ in the training split, capped at 20. Training uses Adam (learning rate 0.001, "
         "weight decay 0.0001), batch size 8, light graph augmentation (node and edge dropout, feature noise) and at "
         "most 40 epochs with early stopping on the validation macro-F1. Per-class decision thresholds are chosen on the validation split by a grid search for F1 "
         f"and then frozen ({thr['reentrancy']} for reentrancy, {thr['arithmetic']} for arithmetic, "
         f"{thr['unchecked_call']} for unchecked call and {thr['timestamp']} for the other classes). The reference "
         f"model selected epoch {TR['best_epoch']}, with a validation macro-F1 of {f3(TR['val_macro_f1_tuned'])}."))
    add(("h2", "2.5. Evaluation Protocol"))
    add(("p", "Per-class precision, recall and F1 are computed at the frozen thresholds, together with the area "
         "under the ROC curve (AUROC). Macro-F1 is the mean per-class F1 over the classes with at least one "
         "positive in the evaluated set (seven on the wild splits, where bad randomness is masked, and eight on "
         "SmartBugs-Curated), and every baseline is averaged over the same classes. Every macro-F1 carries a 95% "
         "percentile bootstrap interval (CI) from 2,000 resamples of contracts [[c:efron]]. Comparisons are "
         "paired: both methods are scored on the same resample, and the interval of the difference and a "
         "one-sided p-value (the share of resamples in which the difference is zero or less) are reported."))
    add(("p", "Four baselines are trained and scored on the same splits: the text classifier (TF-IDF features "
         "with logistic regression) over Solidity token n-grams; a logistic regression over 30 counted graph "
         "statistics; a "
         "rule-based keyword scan; and a random predictor that follows the class prevalence. Two pooling "
         "ablations use the same encoder and training configuration: a shared-attention variant, in which one "
         "attention module serves all classes and each class has a single linear output layer, and a mean-pooling "
         "variant with the two-layer classifiers of VS-HGNN. Both were trained on all four splits. To measure the "
         "variation between runs, the shared variant and VS-HGNN were trained a second time on seeds 1 to 3 on a "
         f"different hardware backend (an NVIDIA GPU with CUDA instead of an Apple-silicon GPU). Slither {sl_ver} and "
         f"Mythril {my_ver} (120 s per contract) are run on SmartBugs-Curated, and their findings are mapped to the eight classes with the SmartBugs "
         "mapping; a contract on which a tool fails counts as negative for every class. The tools are not "
         "compared with the model on the wild splits, because their findings are part of the labels there."))
    # ---------------------------------------------------------------- 3
    add(("h1", "3. Results"))
    add(("h2", "3.1. Held-Out Test Split"))
    add(("p", f"[[t:test]] gives the per-class results on the {S['test']['n']:,} test contracts of the reference "
         f"split. VS-HGNN reaches a macro-F1 of {f3(ID['macro_f1'])} (95% CI {ci(ID['ci']['ci'])}), with an AUROC "
         f"of at least {f3(min_auroc)} for every class. The text classifier is the strongest baseline at "
         f"{f3(TF['macro_f1'])} ({ci(TF['ci'])}); the graph-statistics regression reaches "
         f"{f3(ID['baseline_ci']['graph_summary_logreg']['macro_f1'])}, the keyword scan "
         f"{f3(ID['baseline_ci']['heuristic']['macro_f1'])} and the random predictor "
         f"{f3(ID['baseline_ci']['stable_random']['macro_f1'])}. The paired gain over the text classifier is "
         f"{sg(PT['delta'])} ({ci(PT['ci'])}, {pfmt(PT['p'])}). It is positive for every class and largest for "
         f"access control, unchecked call and timestamp ({sg(PT['per_class']['access_control']['delta'])}, "
         f"{sg(PT['per_class']['unchecked_call']['delta'])} and {sg(PT['per_class']['timestamp']['delta'])}), "
         "three of the four rarest classes in the test split."))
    rows = [["Class", "Positives (corpus)", "Positives (test)", "Precision", "Recall", "F1", "AUROC", "Text classifier F1"]]
    for v in V:
        rows.append([L[v], f"{B['per_class'][v]['positive']:,}", f"{PC[v]['positive_support']:,}", f3(PC[v]["precision"]),
                     f3(PC[v]["recall"]), f3(PC[v]["f1"]), f3(PC[v]["AUROC"]), f3(ID["baseline_per_class_f1"]["tfidf_logreg"][v])])
    rows.append(["Macro-F1", "", "", "", "", f3(ID["macro_f1"]), "", f3(TF["macro_f1"])])
    add(("tab", "test", f"Per-class results of VS-HGNN on the {S['test']['n']:,} test contracts of the reference "
         "split, with the F1 of the text classifier.", rows, [2.45, 1.6, 1.45, 1.55, 1.45, 1.3, 1.45, 2.6],
         "Thresholds tuned on the validation split and frozen. Bad randomness (masked on all wild contracts) is "
         "not shown.", True))
    add(("h2", "3.2. Repeated Splits and Pooling Ablations"))
    add(("p", f"[[t:splits]] repeats the evaluation on three further random splits. VS-HGNN reaches a mean "
         f"macro-F1 of {SD['summary']['macro'][0]:.3f} (SD {SD['summary']['macro'][1]:.3f}), the text classifier "
         f"{SD['summary']['tfidf'][0]:.3f} ({SD['summary']['tfidf'][1]:.3f}), and the paired margin between them is "
         f"{sg(SD['summary']['delta_tfidf'][0])} ({SD['summary']['delta_tfidf'][1]:.3f}). The reference split lies "
         "within one standard deviation of the mean on each of these quantities and on the Curated score."))
    rows = [["Split", "Test n", "VS-HGNN", "Text classifier", "Margin", "Shared, run 1", "Shared, run 2",
             "Mean pooling", "Curated"]]
    mp = {p["seed"]: p for p in MP["pairings"]}
    for k in (42, 1, 2, 3):
        r = SD["runs"][str(k)]
        s = split_by_seed[k]
        r1 = [x for x in s["replicates"] if x["source"] in ("cpu", "mps")][0]
        r2 = [x for x in s["replicates"] if x["source"] == "cuda"]
        assert abs(s["vsgnn_f1"] - round(r["macro"], 3)) < 1e-9 and s["n"] == r["n"]
        rows.append([f"Seed {k}" + (" (ref.)" if k == 42 else ""), f"{r['n']:,}", f3(r["macro"]), f3(r["tfidf"]),
                     sg(r["delta_tfidf"]), f3(r1["shared_f1"]), f3(r2[0]["shared_f1"]) if r2 else "",
                     f3(mp[k]["meanpool_f1"]), f3(r["curated"])])
    sm = SD["summary"]
    rows.append(["Mean", "", f"{sm['macro'][0]:.3f}", f"{sm['tfidf'][0]:.3f}", sg(sm["delta_tfidf"][0]), "", "",
                 f"{MP['summary']['mean_meanpool_f1']:.3f}", f"{sm['curated'][0]:.3f}"])
    rows.append(["SD", "", f"{sm['macro'][1]:.3f}", f"{sm['tfidf'][1]:.3f}", f"{sm['delta_tfidf'][1]:.3f}", "", "",
                 f"{MP['summary']['sd_meanpool_f1']:.3f}", f"{sm['curated'][1]:.3f}"])
    add(("tab", "splits", "Test macro-F1 on the reference split (seed 42) and three repeated splits.", rows,
         [2.05, 1.15, 1.45, 1.6, 1.45, 1.45, 1.45, 1.6, 1.6],
         "Margin: VS-HGNN minus the text classifier. Shared, run 1: CPU (seed 42) or Apple-silicon GPU; run 2: "
         "NVIDIA GPU. Curated: VS-HGNN on SmartBugs-Curated.", 2))
    r42 = split_by_seed[42]["replicates"][0]
    # which of the seven shared-attention pairings have an interval excluding zero, and in whose favour
    pair_all = [(s["seed"], r) for s in A["splits"] for r in s["replicates"]]
    for_vs = [(k, r) for k, r in pair_all if r["ci"][0] > 0]
    for_sh = [(k, r) for k, r in pair_all if r["ci"][1] < 0]
    assert len(pair_all) == A["summary"]["n_pairings"] == 7
    assert (len(for_vs), len(for_sh)) == (A["summary"]["intervals_excluding_zero_for_vsgnn"],
                                          A["summary"]["intervals_excluding_zero_for_shared"]) == (1, 1)
    assert for_vs[0][0] == 42 and for_sh[0][0] == 1 and for_sh[0][1]["source"] == "mps"
    add(("p", "Replacing the vulnerability-specific attention with a single shared module lowered macro-F1 on the "
         f"reference split by {f3(AB['paired']['delta'])} ({ci(AB['paired']['ci'])}, "
         f"p = {p_half_up(AB['paired']['p'])}). The gain was positive for {['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven'][pos_ab]} "
         f"of the seven classes and largest for access control ({sg(AB['paired']['per_class']['access_control']['delta'])}). "
         "On the three further splits, however, the difference depended on the run ([[t:splits]]; Figure S1 in "
         "the Supplementary Materials): it ranged "
         f"from {sg(min(other_deltas))} to {sg(max(other_deltas))}, and per split, averaged over the two runs of "
         f"the shared variant, it was {', '.join(sg(s['delta_vs_mean']) if s['delta_vs_mean'] else '0.000' for s in other[:-1])} "
         f"and {sg(other[-1]['delta_vs_mean'])}, for a mean of {sg(A['summary']['mean_delta_by_split'])} over the "
         f"four splits; of the {len(pair_all)} paired intervals, one excluded zero in favour of VS-HGNN (the "
         f"reference split) and one in favour of the shared variant (seed {for_sh[0][0]}, run 1). Retraining an identical configuration on the second backend changed the macro-F1 by up to "
         f"{f3(RG['max_gap'])} for VS-HGNN and up to {f3(shared_gap)} for the shared variant, so the gain on the "
         "reference split is of the same size as the variation between runs. Mean pooling, by contrast, was below "
         f"VS-HGNN on every split, by {f3(MP['summary']['min_delta'])} to {f3(MP['summary']['max_delta'])} (mean "
         f"{f3(MP['summary']['mean_delta'])}), with every interval excluding zero; it lost most on unchecked call "
         f"({f3(MP['per_class']['unchecked_call']['mean'])} on average)."))
    assert r42["delta"] == AB["paired"]["delta"]
    add(("h2", "3.3. Human-Labelled Contracts and the Static Analysers"))
    add(("p", f"[[t:curated]] compares VS-HGNN with Slither and Mythril on the {CU['n']} contracts of "
         "SmartBugs-Curated, scored with the thresholds frozen on the wild validation split. VS-HGNN reaches "
         f"{f3(CU['macro_f1'])} ({ci(CU['ci']['ci'])}), Slither {f3(CU['slither']['macro_f1'])} "
         f"({ci(CU['slither']['ci'])}) and Mythril {f3(CU['mythril']['macro_f1'])} ({ci(CU['mythril']['ci'])}). "
         f"The paired differences are {sg(CU['paired']['slither']['delta'])} ({ci(CU['paired']['slither']['ci'])}, "
         f"{pfmt(CU['paired']['slither']['p'])}) against Slither and {sg(CU['paired']['mythril']['delta'])} "
         f"({ci(CU['paired']['mythril']['ci'])}, {pfmt(CU['paired']['mythril']['p'])}) against Mythril; neither is "
         f"significant on {CU['n']} contracts. The three methods have complementary strengths: VS-HGNN has the "
         "highest F1 for timestamp and denial of service, Slither for reentrancy and unchecked call, and Mythril "
         "for arithmetic and access control."))
    rows = [["Class", "Positives", "VS-HGNN F1", "VS-HGNN AUROC", "Slither F1", "Mythril F1"]]
    for v in V8:
        rows.append([L[v], CU["per_class"][v]["positive_support"], f3(CU["per_class"][v]["f1"]),
                     f3(CU["per_class"][v]["AUROC"]), f3(CU["slither_run"]["per_class_f1"][v]),
                     f3(CU["mythril_run"]["per_class_f1"][v])])
    rows.append(["Macro-F1", "", f3(CU["macro_f1"]), "", f3(CU["slither"]["macro_f1"]), f3(CU["mythril"]["macro_f1"])])
    rows.append(["95% CI", "", cib(CU["ci"]["ci"]), "", cib(CU["slither"]["ci"]), cib(CU["mythril"]["ci"])])
    add(("tab", "curated", f"VS-HGNN, Slither and Mythril on SmartBugs-Curated ({CU['n']} contracts, human labels).",
         rows, [3.0, 1.55, 2.5, 2.05, 2.35, 2.35],
         "Macro-F1 over the eight classes. Bad randomness has no wild training labels, so VS-HGNN scores it at the "
         f"default threshold of {thr['bad_randomness']}.", 2))
    add(("p", f"Ranking transfers better than the operating point ([[f:transfer]]a). Of the six classes that have "
         "training labels and at least five positives in Curated, four are ranked well on the human labels: "
         f"reentrancy, unchecked call, timestamp and denial of service, with AUROC "
         f"{', '.join(f2(CU['per_class'][v]['AUROC']) for v in six[:-1])} and {f2(CU['per_class'][six[-1]]['AUROC'])}. "
         f"Arithmetic ({f2(CU['per_class']['arithmetic']['AUROC'])}) and access control "
         f"({f2(CU['per_class']['access_control']['AUROC'])}) do not transfer. Even where ranking transfers, the "
         f"frozen threshold does not: for timestamp the threshold of {tr['thr']} gives an F1 of {f3(tr['f1_used'])}, "
         f"whereas {f3(tr['best_f1'])} is reached at {tr['best_thr']:.2f}. "
         "For arithmetic, the label rule sets the ceiling: on the Curated contracts with tool results, the "
         f"consensus rule flags {lr['arithmetic']['rule_pos']} where the annotators flag "
         f"{lr['arithmetic']['human_pos']} (agreement {lr['arithmetic']['accuracy'] * 100:.0f}%, against "
         f"{lr['reentrancy']['accuracy'] * 100:.0f}% for reentrancy), because the tools report unchecked integer "
         "arithmetic in pre-0.8 code whereas the annotators label an exploitable overflow. "
         f"Access control is rare in training ({B['per_class']['access_control']['positive']} positives, "
         f"{B['per_class']['access_control']['positive'] / B['records'] * 100:.1f}% of the corpus), heterogeneous "
         "and has the lowest in-distribution "
         f"AUROC ({f3(PC['access_control']['AUROC'])})."))
    add(("h2", "3.4. What an Injected-Bug Benchmark Rewards"))
    so_hi = [k for k, a in sout["auroc"].items() if a > 0.9]
    assert sorted(so_hi) == ["overflow", "timestamp"] and all(a == 1.0 for a in sin["auroc"].values())
    add(("p", f"The same architecture trained on SolidiFI alone reaches a macro-F1 of {f3(sin['macro_f1'])} on its "
         f"own test split ({sin['n']} contracts), with an AUROC of 1.00 for every class, and {f3(sout['macro_f1'])} "
         "on SmartBugs-Curated ([[f:transfer]]b); only arithmetic and timestamp keep an AUROC above 0.9 there. "
         "The injected snippets carry recognisable identifiers, such as bug_re_ent, that recur across the splits, "
         "so the model can learn the generator rather than the vulnerability. Scores on injected-bug benchmarks are "
         "therefore not comparable with scores on deployed contracts."))
    add(("fig", "transfer", "fig2_auroc_transfer.png",
         "Per-class AUROC in distribution and on the human-labelled contracts of SmartBugs-Curated: (a) VS-HGNN "
         "trained on SmartBugs-Wild, for the six classes with training labels and at least five Curated positives; "
         "(b) the same architecture trained on SolidiFI (its overflow class shown as arithmetic). Dashed line: chance."))
    # ---------------------------------------------------------------- 4
    add(("h1", "4. Discussion"))
    add(("p", "Three conclusions follow. First, typed graph structure adds value over token statistics, "
         "consistently over four splits. Second, attention pooling matters, but the evidence for making it "
         "class-specific is weak: mean pooling is worse on every split, whereas the gain of eight class-specific "
         "modules over one shared module is of the size of the variation between runs, and the shared variant also "
         "had single-layer class outputs. Third, in-distribution scores on tool-labelled data are an upper bound: on "
         "human labels the model is as good as, not better than, the analysers whose findings labelled its training "
         "data, with a ceiling set by the label rule (arithmetic) and by class rarity (access control)."))
    add(("p", "The study has limits. Consensus labels are still tool labels; the masks and the human-labelled test "
         "set reduce, but do not remove, this circularity, and the comparison with Slither and Mythril is fair "
         f"only on the human labels. SmartBugs-Curated has {CU['n']} contracts, as few as four positives for some "
         "classes and one category per contract, so its intervals are wide. The duplicate filter compares "
         "normalised source text (Section 2.2). SmartBugs-Wild consists mostly of contracts written for Solidity "
         "0.4 [[c:iuliano]], and transfer to newer compiler versions is not tested here."))
    # ---------------------------------------------------------------- 5
    add(("h1", "5. Conclusions"))
    add(("p", f"On {S['test']['n']:,} held-out deployed contracts VS-HGNN reaches a macro-F1 of "
         f"{f3(ID['macro_f1'])}, {f3(PT['delta'])} above the text classifier, with similar results over four "
         "random splits; attention pooling is consistently better than mean pooling, while the advantage of "
         "class-specific over shared attention is small. On human-labelled contracts the model performs on a par "
         "with Slither and Mythril, and a model trained on injected bugs shows how far benchmark scores can be from "
         "performance on real contracts. Detection results should therefore be reported together with duplicate "
         "control, paired intervals and a cross-source evaluation on human labels."))
    # ---------------------------------------------------------------- back matter
    add(("back", "Supplementary Materials:", "The following supporting information can be downloaded at: "
         "https://www.mdpi.com/article/doi/s1, Figure S1: Paired difference in test macro-F1 between VS-HGNN and "
         "each pooling variant on the four splits (positive: VS-HGNN better), with 95% bootstrap intervals; the "
         "shared-attention variant was trained once on the reference split and twice, on two hardware backends, on "
         "seeds 1 to 3."))
    add(("back", "Author Contributions:", "Conceptualization, H.L.A.; methodology, H.L.A. and N.I.M.; validation, "
         "M.A.S.; formal analysis, H.L.A.; data curation, H.L.A.; writing (original draft preparation), H.L.A.; "
         "writing (review and editing), N.I.M. and M.A.S.; supervision, N.I.M., M.A.S. and S.Y.I. All authors have "
         "read and agreed to the published version of the manuscript."))
    add(("back", "Funding:", "This research received no external funding."))
    add(("back", "Institutional Review Board Statement:", "Not applicable."))
    add(("back", "Informed Consent Statement:", "Not applicable."))
    add(("back", "Data Availability Statement:", "SmartBugs-Wild, SmartBugs-Results, SmartBugs-Curated and "
         "SolidiFI are publicly available [[c:durieux,smartbugs,ghaleb]]. The code, configuration files and stored "
         "evaluation outputs behind every number in this paper are available at ==[repository URL and DOI, to be "
         "added before submission]==."))
    add(("back", "Acknowledgments:", "==During the preparation of this manuscript, the authors used Claude "
         "(Anthropic) to help draft and edit the text and to write the scripts that generate the tables and "
         "figures from the stored evaluation outputs. The authors have reviewed and edited the output and take "
         "full responsibility for the content of this publication. [Authors to confirm this statement.]=="))
    add(("back", "Conflicts of Interest:", "The authors declare no conflicts of interest."))
    add(("h1", "References"))
    add(("refs",))
    return blocks


# ================================================================== front matter and build
def _clear(p):
    for r in list(p._p):
        if r.tag in (qn("w:r"), qn("w:hyperlink")):
            p._p.remove(r)


def front(paper, abstract, keywords):
    """Fill the template's own first-page paragraphs; the editor, dates and licence box is left for MDPI."""
    d = paper.doc
    by = {}
    for p in d.paragraphs:
        by.setdefault(p.style.name, []).append(p)
    art = by["MDPI_1.1_article_type"][0]
    _clear(art)
    art.add_run("Proceeding Paper")
    title = by["MDPI_1.2_title"][0]
    _clear(title)
    title.add_run(TITLE + " ")
    title.add_run("†").font.superscript = True
    au = by["MDPI_1.3_authornames"][0]
    _clear(au)
    for i, a in enumerate(AUTHORS):
        au.add_run(a + (" *" if i == 0 else ""))
        if i < len(AUTHORS) - 2:
            au.add_run(", ")
        elif i == len(AUTHORS) - 2:
            au.add_run(" and ")
    aff = by["MDPI_1.6_affiliation"]
    assert len(aff) == 4, len(aff)
    _clear(aff[0])
    aff[0].add_run("\t" + AFFIL)
    aff[1]._p.getparent().remove(aff[1]._p)
    _clear(aff[2])
    aff[2].add_run("*").bold = True
    aff[2].add_run(f"\tCorrespondence: {EMAIL}")
    _clear(aff[3])
    aff[3].add_run("†").font.superscript = True
    aff[3].add_run("\t" + PRESENTED)
    ab = by["MDPI_1.7_abstract"]
    assert [p.text for p in ab][0] == "Abstract", [p.text for p in ab]
    _clear(ab[1])
    ab[1].add_run(abstract)
    kw = by["MDPI_1.8_keywords"][0]
    _clear(kw)
    kw.add_run("Keywords: ").bold = True
    kw.add_run(keywords)


def libreoffice_preview(docx_path, out_path):
    """LibreOffice cannot place the template's floating first-page box (editor, dates, licence) and pushes the
    front matter over three pages; for the PDF preview only, the box becomes a frame at the same place on the page
    (same width, distance and anchor), which LibreOffice lays out as Word does. The .docx keeps MDPI's box."""
    from docx import Document as _D
    doc = _D(docx_path)
    body = doc.element.body
    for tbl in body.findall(qn("w:tbl")):
        tp = tbl.find(qn("w:tblPr") + "/" + qn("w:tblpPr"))
        if tp is None:
            continue
        w = tbl.find(qn("w:tblPr") + "/" + qn("w:tblW")).get(qn("w:w"))
        fp = (f'<w:framePr {nsdecls("w")} w:w="{w}" w:hSpace="{tp.get(qn("w:rightFromText"))}" w:wrap="around" '
              f'w:vAnchor="{tp.get(qn("w:vertAnchor"))}" w:hAnchor="{tp.get(qn("w:horzAnchor"))}" w:y="{tp.get(qn("w:tblpY"))}"/>')
        for par in tbl.iter(qn("w:p")):
            ppr = par.find(qn("w:pPr"))
            ppr.find(qn("w:pStyle")).addnext(parse_xml(fp))
            tbl.addprevious(par)
        body.remove(tbl)
    doc.save(out_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--numbers", default=str(NUMBERS_DEFAULT))
    ap.add_argument("--abstract", default=str(HERE / "abstract.md"))
    ap.add_argument("--template", default=str(HERE / "engproc-template.dot"))
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--pdf", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    figdir = out / FIGDIR_NAME
    figdir.mkdir(parents=True, exist_ok=True)

    D = load(a.numbers)
    abstract, keywords = published_abstract(a.abstract)
    check_abstract_numbers(D, abstract)
    _style()
    fig_pipeline(figdir / "fig1_pipeline.png")
    fig_ablation(figdir / "figS1_ablation_splits.png", D)       # Supplementary Materials, Figure S1
    fig_transfer(figdir / "fig2_auroc_transfer.png", D)

    if not Path(a.template).is_file():
        sys.exit(f"MDPI template not found: {a.template} (download engproc-template.dot from the journal's instructions)")
    paper = Paper(REFS, a.template)
    blocks = content(D)
    paper.number(blocks)
    front(paper, abstract, keywords)
    paper.render(blocks, figdir)
    paper.finish()
    cp = paper.doc.core_properties
    cp.title, cp.author, cp.last_modified_by = TITLE, AUTHORS[0], AUTHORS[0]
    cp.subject, cp.keywords, cp.comments = "ASEC 2026 proceeding paper, Engineering Proceedings", keywords, ""
    docx_path = out / f"{OUT_NAME}.docx"
    paper.doc.save(docx_path)

    # ---- checks on the finished document
    from docx import Document as _D
    doc = _D(docx_path)
    body = "\n".join(p.text for p in doc.paragraphs)
    cells = "\n".join(c.text for t in doc.tables for row in t.rows for c in row.cells)
    assert "\u2014" not in body + cells + TITLE, "em dash in the document"
    assert abstract in body, "abstract not carried verbatim"
    words = len(re.findall(r"\S+", abstract))
    n_main = sum(len(re.findall(r"\S+", b[1])) for b in blocks if b[0] in ("p", "pc"))
    print(f"wrote {docx_path}  (abstract {words} words, body text {n_main} words, "
          f"{len(paper.cite_no)} references, {len(paper.fig_no)} figures, {len(paper.tab_no)} tables)")
    if a.pdf:
        soffice = shutil.which("soffice") or shutil.which("libreoffice") or "/Applications/LibreOffice.app/Contents/MacOS/soffice"
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            prev = Path(tmp) / f"{OUT_NAME}.docx"
            libreoffice_preview(docx_path, prev)
            subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", tmp, str(prev)],
                           check=True, capture_output=True)
            pdf = out / f"{OUT_NAME}.pdf"
            shutil.copyfile(Path(tmp) / f"{OUT_NAME}.pdf", pdf)
        info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout if shutil.which("pdfinfo") else ""
        pages = re.search(r"Pages:\s+(\d+)", info)
        print(f"wrote {pdf}" + (f"  ({pages.group(1)} pages; Engineering Proceedings allows 4 to 8)" if pages else ""))


if __name__ == "__main__":
    main()
