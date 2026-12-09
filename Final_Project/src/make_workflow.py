"""Draw the one-slide project workflow (figures/workflow.svg; PNG rendered with headless Chrome)."""
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "figures"
cols = [
    ("Data", ["Watkins Sound Database", "Hugging Face (BEANS)", "31 Species · 1,695 Clips"]),
    ("Data Audit", ["Exploratory Analysis", "Quality Check", "Leakage Detection"]),
    ("Preprocessing", ["Original Clips", "Fixed-Length Windows", "Band Matching"]),
    ("Feature Extraction", ["MFCC", "AST Embedding", "CLAP Embedding"]),
    ("Classification", ["Linear Probe", "CLAP Zero-Shot", "AST Fine-Tuning*"]),   # * = planned
    ("Evaluation", ["Official Split", "Tape-Grouped CV", "Shortcut Diagnostics"]),
]
W, H = 1600, 566
cw, gap, x0 = 220, 44, 30
NAVY, PANEL, SUBS, TXT, ACC = "#1d3f63", "#f2f6f9", "#9fb6cc", "#1b2733", "#c26a12"
o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="Arial, Helvetica, sans-serif">',
     '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#1d3f63"/></marker></defs>',
     f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
     f'<text x="{W/2}" y="52" text-anchor="middle" font-size="32" font-weight="700" fill="{TXT}">Shortcut-Aware Marine-Mammal Sound Classification</text>']
top, hh, sh, sg = 92, 64, 54, 16
ptop, pbot = top - 10, top + hh + 20 + 3 * sh + 2 * sg + 16
for i, (head, subs) in enumerate(cols):
    x = x0 + i * (cw + gap)
    o.append(f'<rect x="{x-8}" y="{ptop}" width="{cw+16}" height="{pbot-ptop}" rx="12" fill="{PANEL}"/>')
    o.append(f'<rect x="{x}" y="{top}" width="{cw}" height="{hh}" rx="8" fill="{NAVY}"/>')
    o.append(f'<text x="{x+cw/2}" y="{top+hh/2+8}" text-anchor="middle" font-size="22" font-weight="700" fill="#ffffff">{head}</text>')
    for j, s in enumerate(subs):
        y = top + hh + 20 + j * (sh + sg)
        dash = ' stroke-dasharray="7 5"' if s.endswith("*") else ""
        o.append(f'<rect x="{x+4}" y="{y}" width="{cw-8}" height="{sh}" rx="7" fill="#ffffff" stroke="{SUBS}" stroke-width="1.6"{dash}/>')
        o.append(f'<text x="{x+cw/2}" y="{y+sh/2+6}" text-anchor="middle" font-size="17" fill="{TXT}">{s.rstrip("*")}</text>')
    if i < len(cols) - 1:
        o.append(f'<line x1="{x+cw+3}" y1="{top+hh/2}" x2="{x+cw+gap-4}" y2="{top+hh/2}" stroke="{NAVY}" stroke-width="3" marker-end="url(#a)"/>')
    o.append(f'<line x1="{x+cw/2}" y1="{pbot}" x2="{x+cw/2}" y2="{pbot+26}" stroke="{SUBS}" stroke-width="2"/>')
o.append(f'<line x1="{x0+cw/2}" y1="{pbot+26}" x2="{x0+5*(cw+gap)+cw/2}" y2="{pbot+26}" stroke="{SUBS}" stroke-width="2"/>')
o.append(f'<line x1="{W/2}" y1="{pbot+26}" x2="{W/2}" y2="{pbot+56}" stroke="{NAVY}" stroke-width="3" marker-end="url(#a)"/>')
by = pbot + 60
o.append(f'<rect x="{x0+120}" y="{by}" width="{W-2*x0-240}" height="62" rx="10" fill="#ffffff" stroke="{ACC}" stroke-width="2.5"/>')
o.append(f'<text x="{W/2}" y="{by+39}" text-anchor="middle" font-size="22" font-weight="700" fill="{TXT}">Leakage-Free Benchmark  ·  Reproducible Code  ·  Report &amp; Demo</text>')
o.append(f'<rect x="{W-262}" y="{H-30}" width="34" height="18" rx="4" fill="#fff" stroke="{SUBS}" stroke-width="1.6" stroke-dasharray="7 5"/>'
         f'<text x="{W-220}" y="{H-16}" font-size="15" fill="#4f6476">Planned (final project)</text>')
o.append("</svg>")
(OUT / "workflow.svg").write_text("\n".join(o))
print(OUT / "workflow.svg")
