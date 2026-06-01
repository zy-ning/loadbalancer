"""Minimal dependency-free SVG line/scatter plotting (no matplotlib).

LinePlot().add(xs, ys, color, label).save(path) -> writes an .svg.
Supports multiple series (line + markers), axes with ticks, grid, legend.
"""
import numpy as np

_PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]


def _nice_ticks(lo, hi, n=5):
    if hi <= lo:
        hi = lo + 1.0
    step = (hi - lo) / n
    return [lo + i * step for i in range(n + 1)]


def _fmt(v):
    a = abs(v)
    if a == 0:
        return "0"
    if a < 0.01 or a >= 1000:
        return f"{v:.1e}"
    if a < 1:
        return f"{v:.3f}"
    if a < 10:
        return f"{v:.2f}"
    return f"{v:.1f}"


class LinePlot:
    def __init__(self, width=560, height=400, xlabel="", ylabel="", title=""):
        self.W, self.H = width, height
        self.xlabel, self.ylabel, self.title = xlabel, ylabel, title
        self.series = []

    def add(self, xs, ys, label=None, color=None, marker=True, dash=False):
        color = color or _PALETTE[len(self.series) % len(_PALETTE)]
        self.series.append((np.asarray(xs, float), np.asarray(ys, float),
                            label, color, marker, dash))
        return self

    def save(self, path):
        ml, mr, mt, mb = 70, 130, 40, 55     # margins (mr wide for legend)
        x0, x1 = ml, self.W - mr
        y0, y1 = self.H - mb, mt
        allx = np.concatenate([s[0] for s in self.series])
        ally = np.concatenate([s[1] for s in self.series])
        xlo, xhi = float(allx.min()), float(allx.max())
        ylo, yhi = float(ally.min()), float(ally.max())
        if xhi == xlo:
            xhi += 1
        if yhi == ylo:
            yhi += 1
        xpad = 0.04 * (xhi - xlo)
        ypad = 0.06 * (yhi - ylo)
        xlo -= xpad; xhi += xpad; ylo -= ypad; yhi += ypad

        def px(x): return x0 + (x - xlo) / (xhi - xlo) * (x1 - x0)
        def py(y): return y0 + (y - ylo) / (yhi - ylo) * (y1 - y0)

        e = ['<?xml version="1.0" encoding="UTF-8"?>']
        e.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.W}" '
                 f'height="{self.H}" font-family="sans-serif" font-size="12">')
        e.append(f'<rect width="{self.W}" height="{self.H}" fill="white"/>')
        if self.title:
            e.append(f'<text x="{self.W/2}" y="22" text-anchor="middle" '
                     f'font-size="15" font-weight="bold">{self.title}</text>')
        # grid + ticks
        for xt in _nice_ticks(xlo + xpad, xhi - xpad):
            X = px(xt)
            e.append(f'<line x1="{X:.1f}" y1="{y0}" x2="{X:.1f}" y2="{y1}" '
                     f'stroke="#eee"/>')
            e.append(f'<text x="{X:.1f}" y="{y0+16}" text-anchor="middle" '
                     f'fill="#444">{_fmt(xt)}</text>')
        for yt in _nice_ticks(ylo + ypad, yhi - ypad):
            Y = py(yt)
            e.append(f'<line x1="{x0}" y1="{Y:.1f}" x2="{x1}" y2="{Y:.1f}" '
                     f'stroke="#eee"/>')
            e.append(f'<text x="{x0-8}" y="{Y+4:.1f}" text-anchor="end" '
                     f'fill="#444">{_fmt(yt)}</text>')
        # axes
        e.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" stroke="#333"/>')
        e.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="#333"/>')
        e.append(f'<text x="{(x0+x1)/2}" y="{self.H-12}" text-anchor="middle">'
                 f'{self.xlabel}</text>')
        e.append(f'<text x="18" y="{(y0+y1)/2}" text-anchor="middle" '
                 f'transform="rotate(-90 18 {(y0+y1)/2})">{self.ylabel}</text>')
        # series
        for xs, ys, label, color, marker, dash in self.series:
            o = np.argsort(xs)
            pts = " ".join(f"{px(xs[i]):.1f},{py(ys[i]):.1f}" for i in o)
            da = ' stroke-dasharray="5,4"' if dash else ""
            e.append(f'<polyline points="{pts}" fill="none" stroke="{color}" '
                     f'stroke-width="2"{da}/>')
            if marker:
                for i in o:
                    e.append(f'<circle cx="{px(xs[i]):.1f}" cy="{py(ys[i]):.1f}" '
                             f'r="3" fill="{color}"/>')
        # legend
        ly = mt + 6
        for xs, ys, label, color, marker, dash in self.series:
            if not label:
                continue
            e.append(f'<line x1="{x1+12}" y1="{ly}" x2="{x1+30}" y2="{ly}" '
                     f'stroke="{color}" stroke-width="2"/>')
            e.append(f'<circle cx="{x1+21}" cy="{ly}" r="3" fill="{color}"/>')
            e.append(f'<text x="{x1+34}" y="{ly+4}" fill="#222">{label}</text>')
            ly += 18
        e.append('</svg>')
        with open(path, "w") as f:
            f.write("\n".join(e))
        return path


class BarPlot:
    """Grouped bar chart (categories x groups)."""
    def __init__(self, width=620, height=400, ylabel="", title=""):
        self.W, self.H, self.ylabel, self.title = width, height, ylabel, title
        self.cats = []
        self.groups = []   # (label, values[per cat], color)

    def set_categories(self, cats):
        self.cats = cats
        return self

    def add_group(self, label, values, color=None):
        color = color or _PALETTE[len(self.groups) % len(_PALETTE)]
        self.groups.append((label, list(values), color))
        return self

    def save(self, path):
        ml, mr, mt, mb = 60, 130, 40, 70
        x0, x1, y0, y1 = ml, self.W - mr, self.H - mb, mt
        ymax = max(max(v for v in g[1]) for g in self.groups) * 1.1
        def py(y): return y0 + (y - 0) / (ymax - 0) * (y1 - y0)
        nC, nG = len(self.cats), len(self.groups)
        cw = (x1 - x0) / nC
        bw = cw * 0.8 / nG
        e = ['<?xml version="1.0" encoding="UTF-8"?>',
             f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.W}" '
             f'height="{self.H}" font-family="sans-serif" font-size="12">',
             f'<rect width="{self.W}" height="{self.H}" fill="white"/>']
        if self.title:
            e.append(f'<text x="{self.W/2}" y="22" text-anchor="middle" '
                     f'font-size="15" font-weight="bold">{self.title}</text>')
        for yt in _nice_ticks(0, ymax):
            Y = py(yt)
            e.append(f'<line x1="{x0}" y1="{Y:.1f}" x2="{x1}" y2="{Y:.1f}" stroke="#eee"/>')
            e.append(f'<text x="{x0-8}" y="{Y+4:.1f}" text-anchor="end" fill="#444">{_fmt(yt)}</text>')
        e.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y0}" stroke="#333"/>')
        e.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="#333"/>')
        e.append(f'<text x="18" y="{(y0+y1)/2}" text-anchor="middle" '
                 f'transform="rotate(-90 18 {(y0+y1)/2})">{self.ylabel}</text>')
        for ci, cat in enumerate(self.cats):
            cx = x0 + ci * cw
            for gi, (label, vals, color) in enumerate(self.groups):
                bx = cx + cw * 0.1 + gi * bw
                by = py(vals[ci])
                e.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw*0.9:.1f}" '
                         f'height="{y0-by:.1f}" fill="{color}"/>')
            e.append(f'<text x="{cx+cw/2:.1f}" y="{y0+16}" text-anchor="middle" '
                     f'fill="#444" font-size="11">{cat}</text>')
        ly = mt + 6
        for label, vals, color in self.groups:
            e.append(f'<rect x="{x1+12}" y="{ly-9}" width="14" height="12" fill="{color}"/>')
            e.append(f'<text x="{x1+30}" y="{ly+2}" fill="#222">{label}</text>')
            ly += 18
        e.append('</svg>')
        with open(path, "w") as f:
            f.write("\n".join(e))
        return path
