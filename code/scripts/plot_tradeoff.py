"""Accuracy vs traffic-per-client plot: B0 (server) point and G3 at g=1,2,5,10.

Reads results/m4/runs/*.json (CUB-200, beta=0.05, fanout 2, gbg 1). No plotting
dependencies: writes a plain SVG. Usage: python code/scripts/plot_tradeoff.py
"""
import glob
import json
import os
import statistics as st

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
RUNS = os.path.join(ROOT, "results", "m4", "runs")
OUT = os.path.join(ROOT, "results", "plots", "accuracy_vs_traffic.svg")


def load(pattern):
    """Return (last[], avg[], MB/client[]) over the seeds matching pattern."""
    last, avg, mb = [], [], []
    for p in sorted(glob.glob(os.path.join(RUNS, pattern))):
        d = json.load(open(p))
        last.append(d["system"]["last"]["mean"])  # mean over the 10 clients
        avg.append(d["system"]["avg"]["mean"])
        t = d["trace"][-1]  # B0 splits up/down; gossip counts sends only (down = 0)
        mb.append((t["bytes_up"] + t["bytes_down"]) / d["run"]["num_clients"] / 1e6)
    return last, avg, mb


def ms(x):
    return st.mean(x), (st.stdev(x) if len(x) > 1 else 0.0)


G = "G3_cub200_beta0.05_T10_K10_ad8_complete_fanout2_gsteps%d_gbg1_eps0.001%s_fc_seed*.json"
points = {  # label -> glob; g=2 seeds 1,7 carry the cms50 tag, seed 42 does not
    1: G % (1, ""),
    2: G % (2, "*"),
    5: G % (5, ""),
    10: G % (10, ""),
}
b0 = load("B0_cub200_beta0.05_T10_K10_ad8_fc_seed*.json")
g3 = {g: load(p) for g, p in points.items()}
nseed = {g: len(v[0]) for g, v in g3.items()}
assert nseed == {1: 1, 2: 3, 5: 3, 10: 1}, nseed  # glob sanity check

W, H, PW, PH = 900, 440, 360, 300
panels = [("Last accuracy (%)", 0, 66, 80), ("Avg accuracy (%)", 1, 66, 88)]
XMIN, XMAX = 150, 540
C_G3, C_B0, C_TX = "#2a6fdb", "#d6541e", "#222"
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="sans-serif" font-size="12">',
       f'<rect width="{W}" height="{H}" fill="white"/>',
       f'<text x="{W/2}" y="24" text-anchor="middle" font-size="15" font-weight="bold" fill="{C_TX}">'
       'Accuracy vs communication, CUB-200 (beta=0.05, fanout 2)</text>']

for pi, (title, idx, ymin, ymax) in enumerate(panels):
    ox, oy = 70 + pi * 430, 60

    def X(v):
        return ox + (v - XMIN) / (XMAX - XMIN) * PW

    def Y(v):
        return oy + PH - (v - ymin) / (ymax - ymin) * PH

    svg.append(f'<text x="{ox + PW/2}" y="{oy-12}" text-anchor="middle" font-weight="bold" fill="{C_TX}">{title}</text>')
    svg.append(f'<rect x="{ox}" y="{oy}" width="{PW}" height="{PH}" fill="none" stroke="#999"/>')
    for t in range(ymin, ymax + 1, 2 if ymax - ymin <= 14 else 4):
        svg.append(f'<line x1="{ox}" x2="{ox+PW}" y1="{Y(t)}" y2="{Y(t)}" stroke="#eee"/>'
                   f'<text x="{ox-6}" y="{Y(t)+4}" text-anchor="end" fill="{C_TX}">{t}</text>')
    for t in range(150, 551, 100):
        svg.append(f'<text x="{X(t)}" y="{oy+PH+16}" text-anchor="middle" fill="{C_TX}">{t}</text>')
    svg.append(f'<text x="{ox+PW/2}" y="{oy+PH+34}" text-anchor="middle" fill="{C_TX}">traffic per client (MB, whole run)</text>')

    pts = [(ms(g3[g][2])[0], *ms(g3[g][idx]), g) for g in sorted(g3)]
    svg.append('<polyline fill="none" stroke="%s" stroke-width="2" points="%s"/>'
               % (C_G3, " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y, _, _ in pts)))
    for x, y, s, g in pts:
        if s:
            svg.append(f'<line x1="{X(x)}" x2="{X(x)}" y1="{Y(y-s)}" y2="{Y(y+s)}" stroke="{C_G3}" stroke-width="2"/>')
        svg.append(f'<circle cx="{X(x)}" cy="{Y(y)}" r="5" fill="{C_G3}"/>')
        lx, ly_, anchor = (X(x) + 8, Y(y) + 16, "start") if g != 10 else (X(x) + 4, Y(y) - 12, "end")
        svg.append(f'<text x="{lx}" y="{ly_}" text-anchor="{anchor}" fill="{C_G3}">g={g}{"" if nseed[g] > 1 else " (1 seed)"}  {y:.1f}</text>')
    bx, (by, bs) = ms(b0[2])[0], ms(b0[idx])
    svg.append(f'<line x1="{X(bx)}" x2="{X(bx)}" y1="{Y(by-bs)}" y2="{Y(by+bs)}" stroke="{C_B0}" stroke-width="2"/>')
    svg.append(f'<rect x="{X(bx)-5}" y="{Y(by)-5}" width="10" height="10" fill="{C_B0}"/>')
    svg.append(f'<text x="{X(bx)-8}" y="{Y(by)-12}" text-anchor="end" fill="{C_B0}">B0 server {by:.1f}</text>')

ly = H - 22
svg.append(f'<circle cx="70" cy="{ly}" r="5" fill="{C_G3}"/><text x="82" y="{ly+4}" fill="{C_TX}">G3 gossip, no server (error bars: std over seeds; g=2, g=5, B0 are 3 seeds)</text>')
svg.append(f'<rect x="545" y="{ly-5}" width="10" height="10" fill="{C_B0}"/><text x="561" y="{ly+4}" fill="{C_TX}">B0 centralized MultiFCL (3 seeds)</text>')
svg.append("</svg>")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w").write("\n".join(svg))
print("wrote", os.path.normpath(OUT))
for g in sorted(g3):
    print(f"g={g}: last {ms(g3[g][0])[0]:.2f} avg {ms(g3[g][1])[0]:.2f} MB {ms(g3[g][2])[0]:.0f} seeds {nseed[g]}")
print(f"B0: last {ms(b0[0])[0]:.2f} avg {ms(b0[1])[0]:.2f} MB {ms(b0[2])[0]:.0f} seeds {len(b0[0])}")
