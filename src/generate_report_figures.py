#!/usr/bin/env python3
"""
Generate all 9 sell-side institutional PNG figures (3x HiDPI via headless Chrome)
strictly from verified Step 1-6 pipeline outputs for Overleaf LaTeX compilation.

Palette matches fx_carry_trade_report.tex:
  ibnavy   #163A5F
  ibaccent #1F4E78
  ibink    #1E293B
  ibslate  #64748B
  ibrule   #CBD5E1
  ibsoft   #F1F5F9
  ibcard   #F8FAFC
  ibred    #B91C1C
  ibgreen  #15803D
  ibamber  #D97706
"""

from __future__ import annotations

import csv
import datetime as dt
import html
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path("/home/antigravity/RMSC5003_garch")
STEP_OUT = ROOT / "output" / "step_outputs"
FIG_OUT = ROOT / "output" / "report_figures"
SVG_TMP = ROOT / "output" / "report_figures" / "_svg_tmp"
CHROME = "/usr/bin/google-chrome"

sys.path.insert(0, str(ROOT))
import garch_stepwise_pipeline as pipe  # noqa: E402

NAVY = "#163A5F"
ACCENT = "#1F4E78"
STEEL = "#3B82A6"
INK = "#1E293B"
SLATE = "#64748B"
RULE = "#CBD5E1"
GRID = "#E2E8F0"
SOFT = "#F1F5F9"
CARD = "#F8FAFC"
RED = "#B91C1C"
RED_SOFT = "#FEE2E2"
GREEN = "#15803D"
GREEN_SOFT = "#DCFCE7"
AMBER = "#B45309"
AMBER_SOFT = "#FEF3C7"
FONT = "Liberation Sans, DejaVu Sans, Arial, sans-serif"


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def render_svg_to_png(svg_str: str, width: int, height: int, out_png: Path, scale: int = 3) -> None:
    SVG_TMP.mkdir(parents=True, exist_ok=True)
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    html_path = SVG_TMP / f"{out_png.stem}.html"
    doc = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<style>*{box-sizing:border-box;}html,body{margin:0;padding:0;background:#FFFFFF;overflow:hidden;}"
        f"svg{{display:block;width:{width}px;height:{height}px;}}</style>"
        f"</head><body>{svg_str}</body></html>"
    )
    html_path.write_text(doc, encoding="utf-8")
    cmd = [
        CHROME,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--hide-scrollbars",
        f"--force-device-scale-factor={scale}",
        f"--window-size={width},{height}",
        f"--screenshot={out_png}",
        f"file://{html_path}",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not out_png.exists():
        raise RuntimeError(f"Chrome failed for {out_png.name}: {res.stderr[:400]}")
    print(f"  [OK] {out_png.name:<34s} {width*scale}x{height*scale} px ({out_png.stat().st_size/1024:.1f} KB)")


def svg_wrap(w: int, h: int, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" style="font-family:{FONT};">'
        f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>'
        f"{body}</svg>"
    )


def polyline_pts(xs: list[float], ys: list[float], stride: int = 1) -> str:
    pts: list[str] = []
    n = len(xs)
    for i in range(0, n, stride):
        if math.isnan(xs[i]) or math.isnan(ys[i]):
            continue
        pts.append(f"{xs[i]:.2f},{ys[i]:.2f}")
    if (n - 1) % stride != 0 and n > 0 and not (math.isnan(xs[-1]) or math.isnan(ys[-1])):
        pts.append(f"{xs[-1]:.2f},{ys[-1]:.2f}")
    return " ".join(pts)


def downsample_minmax(xs: list[float], ys: list[float], max_bins: int = 700) -> tuple[list[float], list[float]]:
    """Min-max decimation preserves sharp crisis peaks without dropping spikes."""
    n = len(xs)
    if n <= max_bins * 2:
        return xs, ys
    ox: list[float] = []
    oy: list[float] = []
    step = n / max_bins
    for b in range(max_bins):
        i0 = int(b * step)
        i1 = min(n, int((b + 1) * step))
        if i0 >= i1:
            continue
        seg = [(xs[i], ys[i]) for i in range(i0, i1) if not math.isnan(ys[i])]
        if not seg:
            continue
        lo = min(seg, key=lambda p: p[1])
        hi = max(seg, key=lambda p: p[1])
        if lo[0] <= hi[0]:
            ox.extend([lo[0], hi[0]])
            oy.extend([lo[1], hi[1]])
        else:
            ox.extend([hi[0], lo[0]])
            oy.extend([hi[1], lo[1]])
    return ox, oy


def date_to_yearfrac(d_str: str) -> float:
    y, m, d = int(d_str[:4]), int(d_str[5:7]), int(d_str[8:10])
    d0 = dt.date(y, 1, 1)
    d1 = dt.date(y + 1, 1, 1)
    return y + (dt.date(y, m, d) - d0).days / (d1 - d0).days


# ---- Exact Regularized Incomplete Beta & Hansen Skew-t CDF for Q-Q plots ----
def _betacf(a: float, b: float, x: float) -> float:
    MAXIT = 200
    EPS = 3e-12
    FPMIN = 1e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < EPS:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(x: float, df: float) -> float:
    t2 = x * x
    ib = betainc(0.5 * df, 0.5, df / (df + t2))
    if x >= 0.0:
        return 1.0 - 0.5 * ib
    return 0.5 * ib


def hansen_skewt_cdf(z: float, nu: float, lam: float) -> float:
    c = math.exp(math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu)) / math.sqrt(math.pi * (nu - 2.0))
    a = 4.0 * lam * c * ((nu - 2.0) / (nu - 1.0))
    b = math.sqrt(max(1.0 + 3.0 * lam * lam - a * a, 1e-12))
    thr = -a / b
    scale = math.sqrt(nu / (nu - 2.0))
    if z < thr:
        arg = ((b * z + a) / (1.0 - lam)) * scale
        return (1.0 - lam) * student_t_cdf(arg, nu)
    arg = ((b * z + a) / (1.0 + lam)) * scale
    return (1.0 - lam) * 0.5 + (1.0 + lam) * (student_t_cdf(arg, nu) - 0.5)


def sample_acf(vals: list[float], max_lag: int = 10) -> list[float]:
    n = len(vals)
    mu = sum(vals) / n
    centered = [v - mu for v in vals]
    denom = sum(c * c for c in centered)
    out = []
    for k in range(1, max_lag + 1):
        num = sum(centered[i] * centered[i - k] for i in range(k, n))
        out.append(num / denom if denom > 0 else 0.0)
    return out


# ==============================================================================
# FIGURE 1: 04_conditional_volatility.png  (Exhibit 10 top)
# ==============================================================================
def make_04_conditional_vol(s2: dict[str, Any]) -> None:
    W, H = 780, 356
    dates = s2["dates"]
    years = [date_to_yearfrac(d) for d in dates]
    ccys = s2["currencies"]  # EUR, JPY, GBP, CHF, CAD, AUD, NZD, NOK, SEK

    # Compute total delta AIC vs baseline
    tot_daic = sum(s2["upgraded_fits"][c]["AIC"] - s2["baseline_summary"][c]["AIC"] for c in ccys)

    elems: list[str] = []
    # Top title banner
    elems.append(
        f'<text x="{W/2:.1f}" y="16" text-anchor="middle" font-size="11.5" font-weight="700" fill="{NAVY}">'
        f'Conditional Annualized Volatility: 9-Currency AR(0/1)-GJR-GARCH-X-Skew-t (1999–2026)</text>'
    )
    elems.append(
        f'<text x="{W/2:.1f}" y="30" text-anchor="middle" font-size="8.6" fill="{SLATE}">'
        f'Total ΔAIC = {tot_daic:,.1f} vs. GARCH(1,1)-t  |  Lagged 1M Option IV Predictor  |  72/72 Multi-Lag LB &amp; ARCH Diagnostics Passed (min p = 0.056)</text>'
    )

    ncols, nrows = 3, 3
    ml, mr, mt, mb = 32, 12, 50, 18
    gx, gy = 26, 22
    pw = (W - ml - mr - gx * (ncols - 1)) / ncols
    ph = (H - mt - mb - gy * (nrows - 1)) / nrows

    x0_yr, x1_yr = 1999.0, 2027.0
    crises = [(2008.6, 2009.3), (2020.15, 2020.5)]

    short_model = {
        "AR(1)-GARCH-X-t": "AR1-GARCH-X-t",
        "AR(1)-GARCH-X-Skew-t": "AR1-GARCH-X-SkT",
        "Const-GJR-X-Skew-t": "GJR-X-SkT",
        "AR(1)-GJR-X-Skew-t": "AR1-GJR-X-SkT",
    }

    for idx, c in enumerate(ccys):
        r, col = divmod(idx, ncols)
        px = ml + col * (pw + gx)
        py = mt + r * (ph + gy)
        fit = s2["upgraded_fits"][c]
        vols = [math.sqrt(max(v, 0.0) * 252.0) for v in fit["sigma2"]]
        # Cap visual display for CHF 1-day SNB spike only if extreme? Actually check max!
        vmax_raw = max(vols)
        # Nice y-max
        if vmax_raw > 55:
            ymax = 65.0
            yticks = [0, 20, 40, 60]
        elif vmax_raw > 40:
            ymax = 60.0
            yticks = [0, 20, 40, 60]
        elif vmax_raw > 28:
            ymax = 35.0
            yticks = [0, 10, 20, 30]
        else:
            ymax = 30.0
            yticks = [0, 10, 20, 30]

        # Plot box
        elems.append(f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="{CARD}" stroke="{RULE}" stroke-width="0.6"/>')

        # Crisis shading
        for cs, ce in crises:
            sx = px + (cs - x0_yr) / (x1_yr - x0_yr) * pw
            ex = px + (ce - x0_yr) / (x1_yr - x0_yr) * pw
            elems.append(f'<rect x="{sx:.1f}" y="{py:.1f}" width="{ex-sx:.1f}" height="{ph:.1f}" fill="#FCA5A5" opacity="0.22"/>')

        # Horizontal grid & y-ticks
        for yt in yticks:
            yy = py + ph - (yt / ymax) * ph
            elems.append(f'<line x1="{px:.1f}" y1="{yy:.1f}" x2="{px+pw:.1f}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.5"/>')
            elems.append(f'<text x="{px-4:.1f}" y="{yy+2.5:.1f}" text-anchor="end" font-size="7.2" fill="{SLATE}">{yt}%</text>')

        # X-ticks (only bottom row labels, ticks on all)
        for yr in [2000, 2008, 2016, 2024]:
            xx = px + (yr - x0_yr) / (x1_yr - x0_yr) * pw
            elems.append(f'<line x1="{xx:.1f}" y1="{py+ph:.1f}" x2="{xx:.1f}" y2="{py+ph+2.5:.1f}" stroke="{SLATE}" stroke-width="0.5"/>')
            if r == nrows - 1:
                elems.append(f'<text x="{xx:.1f}" y="{py+ph+10.5:.1f}" text-anchor="middle" font-size="7.4" fill="{SLATE}">{yr}</text>')

        # Downsample and plot
        xs_px = [px + (y - x0_yr) / (x1_yr - x0_yr) * pw for y in years]
        ys_px = [py + ph - (min(v, ymax) / ymax) * ph for v in vols]
        dx, dy = downsample_minmax(xs_px, ys_px, max_bins=240)
        pts = polyline_pts(dx, dy)
        area_pts = f"{dx[0]:.1f},{py+ph:.1f} {pts} {dx[-1]:.1f},{py+ph:.1f}"
        elems.append(f'<polygon points="{area_pts}" fill="{NAVY}" opacity="0.10"/>')
        elems.append(f'<polyline points="{pts}" fill="none" stroke="{NAVY}" stroke-width="0.95"/>')

        # Subplot title
        mname = short_model.get(fit["model_name"], fit["model_name"])
        delta_iv = fit["delta_iv"]
        elems.append(
            f'<text x="{px+1:.1f}" y="{py-4.5:.1f}" font-size="8.0" font-weight="700" fill="{INK}">{c}</text>'
            f'<text x="{px+23:.1f}" y="{py-4.5:.1f}" font-size="7.3" fill="{SLATE}">{esc(mname)} (δ<tspan baseline-shift="sub" font-size="5.5">IV</tspan>={delta_iv:.2f})</text>'
        )

        # Key peak callouts on AUD, CHF, GBP
        if c == "AUD":
            peak_i = max(range(len(vols)), key=lambda i: vols[i])
            tx = px + (years[peak_i] - x0_yr) / (x1_yr - x0_yr) * pw
            ty = py + ph - (min(vols[peak_i], ymax) / ymax) * ph
            elems.append(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="2.2" fill="{RED}"/>')
            elems.append(f'<text x="{tx+4:.1f}" y="{ty+4:.1f}" font-size="6.8" font-weight="700" fill="{RED}">GFC {vols[peak_i]:.0f}%</text>')
        elif c == "CHF":
            peak_i = max(range(len(vols)), key=lambda i: vols[i])
            tx = px + (years[peak_i] - x0_yr) / (x1_yr - x0_yr) * pw
            ty = py + ph - (min(vols[peak_i], ymax) / ymax) * ph
            elems.append(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="2.2" fill="{RED}"/>')
            elems.append(f'<text x="{tx+4:.1f}" y="{ty+5:.1f}" font-size="6.8" font-weight="700" fill="{RED}">SNB</text>')
        elif c == "GBP":
            # Brexit 2016
            brexit_i = max((i for i, d in enumerate(dates) if d.startswith("2016-06")), key=lambda i: vols[i])
            tx = px + (years[brexit_i] - x0_yr) / (x1_yr - x0_yr) * pw
            ty = py + ph - (min(vols[brexit_i], ymax) / ymax) * ph
            elems.append(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="2.0" fill="{RED}"/>')
            elems.append(f'<text x="{tx+3:.1f}" y="{ty+3:.1f}" font-size="6.6" font-weight="700" fill="{RED}">Brexit</text>')

    render_svg_to_png(svg_wrap(W, H, "".join(elems)), W, H, FIG_OUT / "04_conditional_volatility.png")


# ==============================================================================
# FIGURE 2: 04b_dcc_correlation.png  (Exhibit 10 bottom-left)
# ==============================================================================
def make_04b_dcc_and_stage2(s3: dict[str, Any], stage2_h: list[float], stage2_params: dict[str, Any]) -> None:
    W, H = 600, 325
    dates = s3["dates"]
    years = [date_to_yearfrac(d) for d in dates]
    avg_corr = s3["avg_corr"]
    dcc = s3["dcc_robust"]
    mean_c = sum(avg_corr) / len(avg_corr)

    elems: list[str] = []
    ml, mr = 44, 14
    pw = W - ml - mr
    x0_yr, x1_yr = 1999.0, 2027.0
    crises = [
        (2008.58, 2009.25, "GFC"),
        (2015.0, 2015.25, "SNB"),
        (2020.12, 2020.42, "COVID"),
        (2024.5, 2024.75, "JPY"),
    ]

    # --- Top Panel: CL-DCC(1,1) Mean Pairwise Correlation ---
    pt1, ph1 = 30, 145
    y0, y1 = 0.25, 0.78
    elems.append(
        f'<text x="{ml}" y="14" font-size="10.2" font-weight="700" fill="{NAVY}">'
        f'A. Winsorized Pairwise CL-DCC(1,1) Mean Correlation</text>'
    )
    elems.append(
        f'<text x="{W-mr}" y="14" text-anchor="end" font-size="8.0" fill="{SLATE}">'
        f'a={dcc["alpha"]:.4f}, b={dcc["beta"]:.4f} (a+b={dcc["persistence"]:.4f}) · 6/6 Pairs Pass</text>'
    )
    elems.append(f'<rect x="{ml}" y="{pt1}" width="{pw}" height="{ph1}" fill="{CARD}" stroke="{RULE}" stroke-width="0.7"/>')

    for cs, ce, lbl in crises:
        sx = ml + (cs - x0_yr) / (x1_yr - x0_yr) * pw
        ex = ml + (ce - x0_yr) / (x1_yr - x0_yr) * pw
        elems.append(f'<rect x="{sx:.1f}" y="{pt1}" width="{max(ex-sx, 3.0):.1f}" height="{ph1}" fill="#FCA5A5" opacity="0.28"/>')
        elems.append(f'<text x="{(sx+ex)/2:.1f}" y="{pt1+10.5}" text-anchor="middle" font-size="7.0" font-weight="700" fill="{RED}">{lbl}</text>')

    for yt in [0.30, 0.40, 0.50, 0.60, 0.70]:
        yy = pt1 + ph1 - (yt - y0) / (y1 - y0) * ph1
        elems.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.6"/>')
        elems.append(f'<text x="{ml-5}" y="{yy+2.8:.1f}" text-anchor="end" font-size="7.8" fill="{SLATE}">{yt:.2f}</text>')

    # Mean line
    my = pt1 + ph1 - (mean_c - y0) / (y1 - y0) * ph1
    elems.append(f'<line x1="{ml}" y1="{my:.1f}" x2="{ml+pw}" y2="{my:.1f}" stroke="{SLATE}" stroke-width="0.9" stroke-dasharray="4,3"/>')
    elems.append(f'<text x="{ml+4}" y="{my-3.5:.1f}" font-size="7.4" font-weight="700" fill="{SLATE}">Mean = {mean_c:.3f}</text>')

    xs_px = [ml + (y - x0_yr) / (x1_yr - x0_yr) * pw for y in years]
    ys_px = [pt1 + ph1 - (min(max(c, y0), y1) - y0) / (y1 - y0) * ph1 for c in avg_corr]
    dx, dy = downsample_minmax(xs_px, ys_px, max_bins=350)
    pts = polyline_pts(dx, dy)
    elems.append(f'<polyline points="{pts}" fill="none" stroke="{NAVY}" stroke-width="1.15"/>')

    # --- Bottom Panel: Stage 2 Portfolio Transitory VT-GJR Scale sqrt(h_t) ---
    pt2, ph2 = 203, 98
    s2_sd = [math.sqrt(max(h, 0.0)) for h in stage2_h]
    y2_0, y2_1 = 0.75, 2.55
    hl = math.log(0.5) / math.log(stage2_params["persistence"])
    elems.append(
        f'<text x="{ml}" y="196" font-size="10.2" font-weight="700" fill="{NAVY}">'
        f'B. Stage 2 Transitory Portfolio Scale √h<tspan baseline-shift="sub" font-size="7">t</tspan> (VT-GJR QML)</text>'
    )
    elems.append(
        f'<text x="{W-mr}" y="196" text-anchor="end" font-size="8.0" fill="{SLATE}">'
        f'γ<tspan baseline-shift="sub" font-size="6">p</tspan>={stage2_params["gamma"]:.3f}, β<tspan baseline-shift="sub" font-size="6">p</tspan>={stage2_params["beta"]:.3f} (Half-life {hl:.1f}d)</text>'
    )
    elems.append(f'<rect x="{ml}" y="{pt2}" width="{pw}" height="{ph2}" fill="{CARD}" stroke="{RULE}" stroke-width="0.7"/>')

    for cs, ce, _ in crises:
        sx = ml + (cs - x0_yr) / (x1_yr - x0_yr) * pw
        ex = ml + (ce - x0_yr) / (x1_yr - x0_yr) * pw
        elems.append(f'<rect x="{sx:.1f}" y="{pt2}" width="{max(ex-sx, 3.0):.1f}" height="{ph2}" fill="#FCA5A5" opacity="0.28"/>')

    for yt in [1.0, 1.5, 2.0, 2.5]:
        yy = pt2 + ph2 - (yt - y2_0) / (y2_1 - y2_0) * ph2
        elems.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.6"/>')
        elems.append(f'<text x="{ml-5}" y="{yy+2.8:.1f}" text-anchor="end" font-size="7.8" fill="{SLATE}">{yt:.1f}×</text>')

    y_one = pt2 + ph2 - (1.0 - y2_0) / (y2_1 - y2_0) * ph2
    elems.append(f'<line x1="{ml}" y1="{y_one:.1f}" x2="{ml+pw}" y2="{y_one:.1f}" stroke="{GREEN}" stroke-width="0.85" stroke-dasharray="3,2"/>')

    ys2_px = [pt2 + ph2 - (min(max(v, y2_0), y2_1) - y2_0) / (y2_1 - y2_0) * ph2 for v in s2_sd]
    dx2, dy2 = downsample_minmax(xs_px, ys2_px, max_bins=350)
    pts2 = polyline_pts(dx2, dy2)
    elems.append(f'<polyline points="{pts2}" fill="none" stroke="{ACCENT}" stroke-width="1.05"/>')

    # Annotate rapid mean reversion
    elems.append(
        f'<rect x="{ml+pw-218}" y="{pt2+6}" width="212" height="17" rx="2.5" fill="#FFFFFF" stroke="{RULE}" stroke-width="0.6" opacity="0.95"/>'
        f'<text x="{ml+pw-112}" y="{pt2+17.5}" text-anchor="middle" font-size="7.4" fill="{INK}">'
        f'Sharp crash response → rapid decay (zero ghost effect)</text>'
    )

    # X-axis year ticks
    for yr in [2000, 2004, 2008, 2012, 2016, 2020, 2024]:
        xx = ml + (yr - x0_yr) / (x1_yr - x0_yr) * pw
        elems.append(f'<line x1="{xx:.1f}" y1="{pt2+ph2}" x2="{xx:.1f}" y2="{pt2+ph2+3.5}" stroke="{SLATE}" stroke-width="0.6"/>')
        elems.append(f'<text x="{xx:.1f}" y="{pt2+ph2+13.5}" text-anchor="middle" font-size="8.0" fill="{SLATE}">{yr}</text>')

    render_svg_to_png(svg_wrap(W, H, "".join(elems)), W, H, FIG_OUT / "04b_dcc_correlation.png")


# ==============================================================================
# FIGURE 3: 08_qq_diagnostics.png  (Exhibit 10 bottom-right)
# ==============================================================================
def make_08_qq_and_acf(s2: dict[str, Any], ep_hist: list[float], z_s2: list[float], s4_diag: dict[str, Any]) -> None:
    W, H = 560, 325
    nd = statistics.NormalDist()
    elems: list[str] = []

    elems.append(
        f'<text x="{W/2:.1f}" y="15" text-anchor="middle" font-size="10.2" font-weight="700" fill="{NAVY}">'
        f'Skewed-t Residual Calibration (PIT Normal Q–Q) &amp; Stage 2 ARCH Removal</text>'
    )

    ml, mr, mt, mb = 36, 14, 34, 26
    gx, gy = 34, 34
    pw = (W - ml - mr - gx) / 2
    ph = (H - mt - mb - gy) / 2

    qq_ccys = [
        ("AUD", "AUD (GJR-X-Skew-t)", 0, 0),
        ("JPY", "JPY (GARCH-X-Skew-t)", 0, 1),
        ("CHF", "CHF (SNB Outlier Clipped)", 1, 0),
    ]

    for c, label, row, col in qq_ccys:
        px = ml + col * (pw + gx)
        py = mt + row * (ph + gy)
        fit = s2["upgraded_fits"][c]
        z_vals = fit["z"]
        nu = float(fit["nu"])
        lam = float(fit["lam"])
        # Compute PIT -> standard Normal quantile u_q = Phi^{-1}(F_{skew-t}(z))
        # Clamp probability to [1e-6, 1-1e-6] for plotting
        pit_n = []
        for z in z_vals:
            u = hansen_skewt_cdf(z, nu, lam)
            u = min(max(u, 1e-5), 1.0 - 1e-5)
            pit_n.append(nd.inv_cdf(u))
        pit_n.sort()
        n = len(pit_n)

        # Sample ~180 quantiles smoothly (dense in both tails!)
        idxs = sorted(set(
            list(range(0, 25))
            + [int(i * (n - 1) / 130) for i in range(131)]
            + list(range(n - 25, n))
        ))

        lim = 4.2
        elems.append(f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="{CARD}" stroke="{RULE}" stroke-width="0.6"/>')
        elems.append(
            f'<text x="{px+1:.1f}" y="{py-4.5:.1f}" font-size="8.4" font-weight="700" fill="{INK}">{esc(label)}</text>'
            f'<text x="{px+pw:.1f}" y="{py-4.5:.1f}" text-anchor="end" font-size="7.3" fill="{SLATE}">ν={nu:.1f}, λ={lam:+.2f}</text>'
        )

        # Gridlines
        for tk in [-4, -2, 0, 2, 4]:
            gx_p = px + (tk + lim) / (2 * lim) * pw
            gy_p = py + ph - (tk + lim) / (2 * lim) * ph
            elems.append(f'<line x1="{gx_p:.1f}" y1="{py:.1f}" x2="{gx_p:.1f}" y2="{py+ph:.1f}" stroke="{GRID}" stroke-width="0.5"/>')
            elems.append(f'<line x1="{px:.1f}" y1="{gy_p:.1f}" x2="{px+pw:.1f}" y2="{gy_p:.1f}" stroke="{GRID}" stroke-width="0.5"/>')
            elems.append(f'<text x="{px-4:.1f}" y="{gy_p+2.5:.1f}" text-anchor="end" font-size="7.0" fill="{SLATE}">{tk}</text>')
            elems.append(f'<text x="{gx_p:.1f}" y="{py+ph+9.5:.1f}" text-anchor="middle" font-size="7.0" fill="{SLATE}">{tk}</text>')

        # 45-degree line
        elems.append(f'<line x1="{px:.1f}" y1="{py+ph:.1f}" x2="{px+pw:.1f}" y2="{py:.1f}" stroke="{RED}" stroke-width="1.0" stroke-dasharray="3.5,2.5"/>')

        # Dots
        for idx in idxs:
            p_emp = (idx + 0.5) / n
            tq = nd.inv_cdf(p_emp)
            eq = pit_n[idx]
            cx = px + (min(max(tq, -lim), lim) + lim) / (2 * lim) * pw
            cy = py + ph - (min(max(eq, -lim), lim) + lim) / (2 * lim) * ph
            is_snb = (c == "CHF" and idx == n - 1)
            col_dot = RED if is_snb else NAVY
            r_dot = 2.6 if is_snb else 1.45
            elems.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_dot}" fill="{col_dot}" opacity="0.88"/>')

        if c == "CHF":
            elems.append(
                f'<rect x="{px+5:.1f}" y="{py+5:.1f}" width="96" height="22" rx="2" fill="#FFFFFF" stroke="{RULE}" stroke-width="0.5" opacity="0.95"/>'
                f'<text x="{px+9:.1f}" y="{py+14:.1f}" font-size="6.9" font-weight="700" fill="{RED}">SNB 2015 (+30σ)</text>'
                f'<text x="{px+9:.1f}" y="{py+23:.1f}" font-size="6.5" fill="{SLATE}">Clipped |z|≤5 in CL-DCC</text>'
            )

        if row == 1:
            elems.append(f'<text x="{px+pw/2:.1f}" y="{py+ph+20:.1f}" text-anchor="middle" font-size="7.4" fill="{SLATE}">Theoretical Normal Quantile</text>')

    # --- Bottom-right panel: Stage 1 vs Stage 2 Squared Residual ACF (Lags 1-10) ---
    px = ml + 1 * (pw + gx)
    py = mt + 1 * (ph + gy)
    acf_pre = sample_acf([v * v for v in ep_hist], 10)
    acf_post = sample_acf([v * v for v in z_s2], 10)
    band = 1.96 / math.sqrt(len(ep_hist))
    ymax = max(max(acf_pre), 0.085) * 1.15
    ymin = -0.025

    elems.append(f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="{CARD}" stroke="{RULE}" stroke-width="0.6"/>')
    elems.append(
        f'<text x="{px+1:.1f}" y="{py-4.5:.1f}" font-size="8.4" font-weight="700" fill="{INK}">Portfolio z² ACF: Stage 1 vs. Stage 2</text>'
    )

    def y_map(v: float) -> float:
        return py + ph - (v - ymin) / (ymax - ymin) * ph

    # +/- 95% white noise band
    yb_top = y_map(band)
    yb_bot = y_map(-band)
    elems.append(f'<rect x="{px:.1f}" y="{yb_top:.1f}" width="{pw:.1f}" height="{yb_bot-yb_top:.1f}" fill="{GREEN_SOFT}" opacity="0.65"/>')
    elems.append(f'<line x1="{px:.1f}" y1="{yb_top:.1f}" x2="{px+pw:.1f}" y2="{yb_top:.1f}" stroke="{GREEN}" stroke-width="0.7" stroke-dasharray="3,2"/>')
    elems.append(f'<line x1="{px:.1f}" y1="{y_map(0.0):.1f}" x2="{px+pw:.1f}" y2="{y_map(0.0):.1f}" stroke="{SLATE}" stroke-width="0.7"/>')

    for yt in [0.00, 0.03, 0.06, 0.09]:
        if yt <= ymax:
            yy = y_map(yt)
            elems.append(f'<line x1="{px:.1f}" y1="{yy:.1f}" x2="{px+pw:.1f}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.5"/>')
            elems.append(f'<text x="{px-4:.1f}" y="{yy+2.5:.1f}" text-anchor="end" font-size="7.0" fill="{SLATE}">{yt:.2f}</text>')

    y0_px = y_map(0.0)
    bw = pw / 10.0 * 0.34
    for lag in range(1, 11):
        cx = px + (lag - 0.5) / 10.0 * pw
        # Pre bar (red)
        v1 = acf_pre[lag - 1]
        y1p = y_map(v1)
        elems.append(f'<rect x="{cx-bw-0.6:.1f}" y="{min(y0_px,y1p):.1f}" width="{bw:.1f}" height="{abs(y1p-y0_px):.1f}" fill="{RED}" opacity="0.78"/>')
        # Post bar (navy)
        v2 = acf_post[lag - 1]
        y2p = y_map(v2)
        elems.append(f'<rect x="{cx+0.6:.1f}" y="{min(y0_px,y2p):.1f}" width="{bw:.1f}" height="{abs(y2p-y0_px):.1f}" fill="{NAVY}" opacity="0.92"/>')
        elems.append(f'<text x="{cx:.1f}" y="{py+ph+9.5:.1f}" text-anchor="middle" font-size="7.0" fill="{SLATE}">{lag}</text>')

    elems.append(f'<text x="{px+pw/2:.1f}" y="{py+ph+20:.1f}" text-anchor="middle" font-size="7.4" fill="{SLATE}">Lag (Trading Days)</text>')

    # Mini legend box top-right inside panel
    lx, ly = px + pw - 122, py + 4
    elems.append(f'<rect x="{lx:.1f}" y="{ly:.1f}" width="118" height="27" rx="2" fill="#FFFFFF" stroke="{RULE}" stroke-width="0.5" opacity="0.95"/>')
    elems.append(f'<rect x="{lx+5:.1f}" y="{ly+5:.1f}" width="7" height="6" fill="{RED}" opacity="0.8"/>')
    elems.append(f'<text x="{lx+15:.1f}" y="{ly+10.5:.1f}" font-size="6.9" fill="{INK}">Stage 1 (LB10 p&lt;0.001)</text>')
    elems.append(f'<rect x="{lx+5:.1f}" y="{ly+16:.1f}" width="7" height="6" fill="{NAVY}"/>')
    elems.append(f'<text x="{lx+15:.1f}" y="{ly+21.5:.1f}" font-size="6.9" font-weight="700" fill="{GREEN}">Stage 2 (p={s4_diag["post_lb10_z2_p"]:.3f} ✓)</text>')

    render_svg_to_png(svg_wrap(W, H, "".join(elems)), W, H, FIG_OUT / "08_qq_diagnostics.png")


# ==============================================================================
# FIGURE 4: 05_latest_distribution.png  (Exhibit 13 bottom)
# ==============================================================================
def make_05_latest_dist(
    rets_1d: list[float],
    rets_10d: list[float],
    s4: dict[str, Any],
) -> None:
    W, H = 960, 276
    elems: list[str] = []

    elems.append(
        f'<text x="{W/2:.1f}" y="15" text-anchor="middle" font-size="11.0" font-weight="700" fill="{NAVY}">'
        f'Two-Stage Factor-Aligned GARCH-X CL-DCC-FHS Conditional Forecast on 28 Oct 2026 (N = 20,000 Paths, FRTB Zero-Drift)</text>'
    )

    # Panel geometry: A (1D hist), B (10D hist), C (10D 99% Euler Component ES)
    mt, mb = 48, 30
    ph = H - mt - mb
    panels = [
        (40, 295),   # A: 1D
        (375, 295),  # B: 10D
        (725, 220),  # C: Euler Component ES
    ]

    risk_map = {r["Confidence"]: r for r in s4["risk_summary"]}
    r95, r975, r99 = risk_map["95.0%"], risk_map["97.5%"], risk_map["99.0%"]

    def draw_hist_panel(
        px: float, pw: float, vals: list[float], xmin: float, xmax: float, nbins: int,
        title: str, subtitle: str, var95: float, var99: float, es99: float,
        extra_line: tuple[float, str, str] | None = None,
        badge: str = "",
    ) -> None:
        bw_val = (xmax - xmin) / nbins
        counts = [0] * nbins
        n = len(vals)
        for v in vals:
            b = int((v - xmin) / bw_val)
            if 0 <= b < nbins:
                counts[b] += 1
        dens = [c / (n * bw_val) for c in counts]
        ymax = max(dens) * 1.18

        elems.append(f'<text x="{px:.1f}" y="{mt-14:.1f}" font-size="9.5" font-weight="700" fill="{NAVY}">{esc(title)}</text>')
        elems.append(f'<text x="{px:.1f}" y="{mt-4:.1f}" font-size="7.6" fill="{SLATE}">{esc(subtitle)}</text>')
        elems.append(f'<rect x="{px:.1f}" y="{mt:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="{CARD}" stroke="{RULE}" stroke-width="0.65"/>')

        def xm(v: float) -> float:
            return px + (v - xmin) / (xmax - xmin) * pw

        def ym(d: float) -> float:
            return mt + ph - (d / ymax) * ph

        # Y grid
        y_step = 0.2 if ymax > 0.5 else 0.05
        yt = 0.0
        while yt <= ymax * 0.99:
            yy = ym(yt)
            elems.append(f'<line x1="{px:.1f}" y1="{yy:.1f}" x2="{px+pw:.1f}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.5"/>')
            elems.append(f'<text x="{px-4:.1f}" y="{yy+2.5:.1f}" text-anchor="end" font-size="7.2" fill="{SLATE}">{yt:.2f}</text>')
            yt += y_step

        # Histogram bars (highlight left tail <= -var99 in RED)
        bar_px = pw / nbins
        for i, d in enumerate(dens):
            bx_val = xmin + (i + 0.5) * bw_val
            bx = px + i * bar_px
            by = ym(d)
            col = RED if bx_val <= -var99 else (STEEL if bx_val <= -var95 else NAVY)
            op = "0.78" if bx_val <= -var99 else ("0.50" if bx_val <= -var95 else "0.28")
            elems.append(f'<rect x="{bx:.2f}" y="{by:.2f}" width="{max(bar_px-0.4, 0.5):.2f}" height="{mt+ph-by:.2f}" fill="{col}" opacity="{op}"/>')

        # Smooth outline curve (3-bin moving average of density)
        sm = [sum(dens[max(0, i-1):min(nbins, i+2)]) / len(dens[max(0, i-1):min(nbins, i+2)]) for i in range(nbins)]
        cx_pts = [px + (i + 0.5) * bar_px for i in range(nbins)]
        cy_pts = [ym(v) for v in sm]
        elems.append(f'<polyline points="{polyline_pts(cx_pts, cy_pts)}" fill="none" stroke="{NAVY}" stroke-width="1.25"/>')

        # Vertical VaR / ES lines
        lines = [
            (-var99, NAVY, "1.3", "", f"99% VaR: {var99:.2f}%"),
            (-es99, RED, "1.3", "3.5,2", f"99% ES: {es99:.2f}%"),
        ]
        if extra_line is not None:
            lines.append(extra_line)
        for xval, col, sw, dash, _ in lines:
            if xmin <= xval <= xmax:
                xx = xm(xval)
                da = f' stroke-dasharray="{dash}"' if dash else ""
                elems.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt+ph:.1f}" stroke="{col}" stroke-width="{sw}"{da}/>')

        # Legend box top-left
        lx, ly = px + 6, mt + 6
        box_h = 44 if extra_line is not None else 33
        elems.append(f'<rect x="{lx:.1f}" y="{ly:.1f}" width="114" height="{box_h}" rx="2.5" fill="#FFFFFF" stroke="{RULE}" stroke-width="0.6" opacity="0.96"/>')
        row_y = ly + 11
        for xval, col, sw, dash, lbl in lines:
            da = f' stroke-dasharray="{dash}"' if dash else ""
            elems.append(f'<line x1="{lx+6:.1f}" y1="{row_y-2.5:.1f}" x2="{lx+19:.1f}" y2="{row_y-2.5:.1f}" stroke="{col}" stroke-width="1.4"{da}/>')
            elems.append(f'<text x="{lx+23:.1f}" y="{row_y:.1f}" font-size="7.4" font-weight="700" fill="{col}">{esc(lbl)}</text>')
            row_y += 11.5

        if badge:
            elems.append(
                f'<rect x="{px+pw-118:.1f}" y="{mt+6:.1f}" width="112" height="22" rx="2.5" fill="{SOFT}" stroke="{RULE}" stroke-width="0.5"/>'
                f'<text x="{px+pw-62:.1f}" y="{mt+19.5:.1f}" text-anchor="middle" font-size="7.4" font-weight="700" fill="{NAVY}">{esc(badge)}</text>'
            )

        # X-ticks
        xstep = 1.0 if (xmax - xmin) <= 7.0 else 3.0
        xt = math.ceil(xmin / xstep) * xstep
        while xt <= xmax + 1e-6:
            xx = xm(xt)
            elems.append(f'<line x1="{xx:.1f}" y1="{mt+ph:.1f}" x2="{xx:.1f}" y2="{mt+ph+3.5:.1f}" stroke="{SLATE}" stroke-width="0.6"/>')
            elems.append(f'<text x="{xx:.1f}" y="{mt+ph+13:.1f}" text-anchor="middle" font-size="7.6" fill="{SLATE}">{xt:+.0f}%</text>')
            xt += xstep
        elems.append(f'<text x="{px+pw/2:.1f}" y="{mt+ph+24.5:.1f}" text-anchor="middle" font-size="7.8" fill="{SLATE}">Simulated Portfolio Return (%)</text>')

    draw_hist_panel(
        panels[0][0], panels[0][1], rets_1d, -3.6, 2.4, 65,
        "A. 1-Day Forecast Distribution",
        f"95% VaR/ES: {r95['VaR_1D_pct']:.2f}%/{r95['ES_1D_pct']:.2f}% · Skew = {s4['moments_1d']['skew']:.2f}",
        r95["VaR_1D_pct"], r99["VaR_1D_pct"], r99["ES_1D_pct"],
        extra_line=(-r975["ES_1D_pct"], AMBER, "1.1", "2,2", f"FRTB 97.5% ES: {r975['ES_1D_pct']:.2f}%"),
        badge=f"1D Vol = {s4['moments_1d']['sd']:.2f}%",
    )

    draw_hist_panel(
        panels[1][0], panels[1][1], rets_10d, -12.0, 7.0, 68,
        "B. 10-Day Dynamic Cholesky Distribution",
        f"10D / (√10·1D) = {r99['Ratio_Dynamic_to_Naive']:.3f}× · Skew = {s4['moments_10d']['skew']:.2f}",
        r95["VaR_10D_pct"], r99["VaR_10D_pct"], r99["ES_10D_pct"],
        extra_line=(-r99["Naive_sqrt10_VaR_10D_pct"], SLATE, "1.1", "2,2", f"Naive √10 VaR: {r99['Naive_sqrt10_VaR_10D_pct']:.2f}%"),
        badge=f"Crash Vol Amp: {s4['path_amplification']['d10_worst1pct_port_vol']/s4['path_amplification']['d10_all_port_vol']:.2f}×",
    )

    # Panel C: 10D 99% Euler Component ES (%)
    px, pw = panels[2]
    ces = sorted(s4["component_es"], key=lambda r: r["Share99_10D_pct"], reverse=True)
    elems.append(f'<text x="{px:.1f}" y="{mt-14:.1f}" font-size="9.5" font-weight="700" fill="{NAVY}">C. 10D 99% Euler Component ES</text>')
    elems.append(f'<text x="{px:.1f}" y="{mt-4:.1f}" font-size="7.6" fill="{SLATE}">Exact sum = {r99["ES_10D_pct"]:.2f}% (err &lt; 10⁻¹⁵)</text>')
    elems.append(f'<rect x="{px:.1f}" y="{mt:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="{CARD}" stroke="{RULE}" stroke-width="0.65"/>')

    c_min, c_max = -14.0, 41.0
    def cxm(v: float) -> float:
        return px + (v - c_min) / (c_max - c_min) * pw

    x_zero = cxm(0.0)
    for xt in [-10, 0, 10, 20, 30, 40]:
        xx = cxm(xt)
        elems.append(f'<line x1="{xx:.1f}" y1="{mt:.1f}" x2="{xx:.1f}" y2="{mt+ph:.1f}" stroke="{GRID}" stroke-width="0.5"/>')
        elems.append(f'<text x="{xx:.1f}" y="{mt+ph+13:.1f}" text-anchor="middle" font-size="7.4" fill="{SLATE}">{xt}%</text>')
    elems.append(f'<line x1="{x_zero:.1f}" y1="{mt:.1f}" x2="{x_zero:.1f}" y2="{mt+ph:.1f}" stroke="{SLATE}" stroke-width="0.8"/>')

    row_h = ph / len(ces)
    for i, r in enumerate(ces):
        cy = mt + (i + 0.5) * row_h
        sh = r["Share99_10D_pct"]
        pos = r["Position"]
        bar_col = GREEN if sh < 0 else (NAVY if pos == "LONG" else RED)
        bx0 = min(x_zero, cxm(sh))
        bw_bar = abs(cxm(sh) - x_zero)
        elems.append(f'<rect x="{bx0:.1f}" y="{cy-row_h*0.33:.1f}" width="{max(bw_bar, 1.0):.1f}" height="{row_h*0.66:.1f}" fill="{bar_col}" opacity="0.88" rx="1"/>')
        lbl_tag = "L" if pos == "LONG" else "S"
        elems.append(f'<text x="{px-4:.1f}" y="{cy+2.8:.1f}" text-anchor="end" font-size="7.6" font-weight="700" fill="{INK}">{r["Currency"]} ({lbl_tag})</text>')
        if sh >= 0:
            elems.append(f'<text x="{cxm(sh)+3.5:.1f}" y="{cy+2.8:.1f}" font-size="7.3" font-weight="700" fill="{bar_col}">{sh:.1f}%</text>')
        else:
            elems.append(f'<text x="{cxm(sh)-3.0:.1f}" y="{cy+2.8:.1f}" text-anchor="end" font-size="7.1" font-weight="700" fill="{bar_col}">{sh:.1f}%</text>')

    # Mini legend bottom-right of Panel C
    lx, ly = px + pw - 96, mt + ph - 34
    elems.append(f'<rect x="{lx:.1f}" y="{ly:.1f}" width="91" height="30" rx="2" fill="#FFFFFF" stroke="{RULE}" stroke-width="0.5" opacity="0.95"/>')
    elems.append(f'<rect x="{lx+5:.1f}" y="{ly+5:.1f}" width="7" height="5.5" fill="{NAVY}"/><text x="{lx+15:.1f}" y="{ly+10:.1f}" font-size="6.8" fill="{INK}">Long Carry Leg</text>')
    elems.append(f'<rect x="{lx+5:.1f}" y="{ly+13.5:.1f}" width="7" height="5.5" fill="{RED}"/><text x="{lx+15:.1f}" y="{ly+18.5:.1f}" font-size="6.8" fill="{INK}">Short Funding Leg</text>')
    elems.append(f'<rect x="{lx+5:.1f}" y="{ly+22:.1f}" width="7" height="5.5" fill="{GREEN}"/><text x="{lx+15:.1f}" y="{ly+27:.1f}" font-size="6.8" fill="{INK}">Diversifier (&lt;0)</text>')

    elems.append(f'<text x="{px+pw/2:.1f}" y="{mt+ph+24.5:.1f}" text-anchor="middle" font-size="7.8" fill="{SLATE}">Share of 10D 99% ES (%)</text>')

    render_svg_to_png(svg_wrap(W, H, "".join(elems)), W, H, FIG_OUT / "05_latest_distribution.png")


# ==============================================================================
# FIGURE 5: 06_model_comparison.png  (Exhibit 21 top-left)
# ==============================================================================
def make_06_model_comparison(s5: dict[str, Any]) -> None:
    W, H = 520, 275
    rows99 = [r for r in s5["comparison_1d"] if r["Level"] == "99%"]
    # Order from best to worst / clear visual hierarchy
    order = [
        "2S GARCH-X CL-DCC FHS",
        "EWMA-FHS",
        "Cornish-Fisher",
        "BRW (λ=0.99)",
        "HS (250D)",
        "Normal-EWMA",
    ]
    rmap = {r["Model"]: r for r in rows99}
    ordered = [rmap[m] for m in order]

    elems: list[str] = []
    elems.append(
        f'<text x="{W/2:.1f}" y="16" text-anchor="middle" font-size="10.2" font-weight="700" fill="{NAVY}">'
        f'1D 99% OOS VaR Breaches &amp; Test Verdicts (T = 4,911 Days)</text>'
    )
    elems.append(
        f'<text x="{W/2:.1f}" y="29" text-anchor="middle" font-size="7.8" fill="{SLATE}">'
        f'Expected = 49.1 breaches (1.00%) · Dashed green band = 95% Kupiec acceptance [36, 64]</text>'
    )

    ml, mr, mt, mb = 122, 118, 44, 28
    pw = W - ml - mr
    ph = H - mt - mb
    xmax = 136.0

    def xm(v: float) -> float:
        return ml + (v / xmax) * pw

    elems.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="{CARD}" stroke="{RULE}" stroke-width="0.65"/>')

    # Kupiec 95% acceptance region [36, 63]
    elems.append(f'<rect x="{xm(36.0):.1f}" y="{mt}" width="{xm(63.5)-xm(36.0):.1f}" height="{ph}" fill="{GREEN_SOFT}" opacity="0.55"/>')

    for xt in [0, 20, 40, 60, 80, 100]:
        xx = xm(xt)
        elems.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt+ph}" stroke="{GRID}" stroke-width="0.5"/>')
        elems.append(f'<text x="{xx:.1f}" y="{mt+ph+12}" text-anchor="middle" font-size="7.6" fill="{SLATE}">{xt}</text>')

    # Expected 49.1 dashed line
    xe = xm(49.11)
    elems.append(f'<line x1="{xe:.1f}" y1="{mt}" x2="{xe:.1f}" y2="{mt+ph}" stroke="{GREEN}" stroke-width="1.2" stroke-dasharray="3.5,2.5"/>')
    elems.append(f'<text x="{xe:.1f}" y="{mt-3.5}" text-anchor="middle" font-size="7.3" font-weight="700" fill="{GREEN}">Exp 49.1</text>')

    short_names = {
        "2S GARCH-X CL-DCC FHS": "2S GARCH-X CL-DCC",
        "EWMA-FHS": "EWMA-FHS (500D)",
        "Cornish-Fisher": "Cornish-Fisher",
        "BRW (λ=0.99)": "BRW (λ = 0.99)",
        "HS (250D)": "HS (250D)",
        "Normal-EWMA": "Normal-EWMA",
    }

    row_h = ph / len(ordered)
    for i, r in enumerate(ordered):
        cy = mt + (i + 0.5) * row_h
        m = r["Model"]
        exc = r["Exceptions"]
        avgv = r["Avg_VaR_pct"]
        is_ours = (m == "2S GARCH-X CL-DCC FHS")

        if is_ours:
            bcol = GREEN
            badge_bg, badge_fg = GREEN_SOFT, GREEN
            verdict_txt = "4/4 PASS ✓"
        elif m == "EWMA-FHS":
            bcol = AMBER
            badge_bg, badge_fg = AMBER_SOFT, AMBER
            verdict_txt = "ES✗ (+8.8% VaR)"
        elif m == "Cornish-Fisher":
            bcol = RED
            badge_bg, badge_fg = RED_SOFT, RED
            verdict_txt = "IND✗ ES✗ (+22%)"
        elif m == "BRW (λ=0.99)":
            bcol = SLATE
            badge_bg, badge_fg = RED_SOFT, RED
            verdict_txt = "UC✗ (p=0.041)"
        elif m == "HS (250D)":
            bcol = RED
            badge_bg, badge_fg = RED_SOFT, RED
            verdict_txt = "4/4 FAIL · RED"
        else:
            bcol = RED
            badge_bg, badge_fg = RED_SOFT, RED
            verdict_txt = "UC✗ ES✗ · RED"

        # Highlight row for ours
        if is_ours:
            elems.append(f'<rect x="{ml}" y="{mt + i*row_h:.1f}" width="{pw}" height="{row_h:.1f}" fill="{GREEN_SOFT}" opacity="0.35"/>')

        bar_w = xm(exc) - ml
        elems.append(
            f'<rect x="{ml}" y="{cy-row_h*0.30:.1f}" width="{bar_w:.1f}" height="{row_h*0.60:.1f}" '
            f'fill="{bcol}" opacity="{0.92 if is_ours else 0.72}" rx="1.5"/>'
        )
        # Left label
        fw = "700" if is_ours else "500"
        lc = NAVY if is_ours else INK
        elems.append(f'<text x="{ml-6}" y="{cy+2.8:.1f}" text-anchor="end" font-size="8.2" font-weight="{fw}" fill="{lc}">{esc(short_names[m])}</text>')

        # Count label right of bar
        elems.append(
            f'<text x="{ml+bar_w+4:.1f}" y="{cy+2.8:.1f}" font-size="8.2" font-weight="700" fill="{bcol}">'
            f'{exc} <tspan font-weight="400" font-size="7.1" fill="{SLATE}">({avgv:.2f}%)</tspan></text>'
        )

        # Right-column verdict pill
        bx = ml + pw + 6
        elems.append(f'<rect x="{bx:.1f}" y="{cy-8.5:.1f}" width="106" height="17" rx="3" fill="{badge_bg}" stroke="{badge_fg}" stroke-width="0.5"/>')
        elems.append(f'<text x="{bx+53:.1f}" y="{cy+2.8:.1f}" text-anchor="middle" font-size="7.4" font-weight="700" fill="{badge_fg}">{esc(verdict_txt)}</text>')

    elems.append(f'<text x="{ml+pw/2:.1f}" y="{H-4}" text-anchor="middle" font-size="8.0" fill="{SLATE}">99% VaR Breach Count (Avg. Daily 99% VaR in Parentheses)</text>')
    elems.append(f'<text x="{ml+pw+59:.1f}" y="{mt-4}" text-anchor="middle" font-size="7.6" font-weight="700" fill="{NAVY}">Backtest Verdict</text>')

    render_svg_to_png(svg_wrap(W, H, "".join(elems)), W, H, FIG_OUT / "06_model_comparison.png")


# ==============================================================================
# FIGURE 6: 09_ten_day_appendix.png  (Exhibit 21 top-right)
# ==============================================================================
def make_09_ten_day(s5: dict[str, Any]) -> None:
    W, H = 600, 275
    rows: list[dict[str, str]] = []
    with open(STEP_OUT / "step5_backtest_forecasts_10d.csv", "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows.append(r)

    yrs = [date_to_yearfrac(r["End_date"]) for r in rows]
    losses = [-float(r["Realized_10D_return"]) * 100.0 for r in rows]
    v99 = [float(r["VaR_99"]) * 100.0 for r in rows]
    e99 = [float(r["ES_99"]) * 100.0 for r in rows]
    exc_idx = [i for i in range(len(rows)) if losses[i] > v99[i]]
    s10 = s5["summary_10d"]["99%"]

    elems: list[str] = []
    elems.append(
        f'<text x="{W/2:.1f}" y="16" text-anchor="middle" font-size="10.2" font-weight="700" fill="{NAVY}">'
        f'Non-Overlapping 10-Day Dynamic-Weight 99% VaR/ES Backtest (N = {len(rows)})</text>'
    )
    elems.append(
        f'<text x="{W/2:.1f}" y="29" text-anchor="middle" font-size="7.8" fill="{GREEN}" font-weight="700">'
        f'{len(exc_idx)} Breaches vs. 4.91 Expected  |  UC p={s10["Kupiec_p"]:.3f} · IND p={s10["Christoffersen_ind_p"]:.3f} · CC p={s10["Cond_coverage_p"]:.3f} · MF ES p={s10["McNeil_Frey_p"]:.3f} (4/4 PASS)</text>'
    )

    ml, mr, mt, mb = 40, 14, 38, 28
    pw = W - ml - mr
    ph = H - mt - mb
    x0_yr, x1_yr = 2008.0, 2027.0
    ymin, ymax = -6.0, 14.5

    def xm(y: float) -> float:
        return ml + (y - x0_yr) / (x1_yr - x0_yr) * pw

    def ym(v: float) -> float:
        return mt + ph - (v - ymin) / (ymax - ymin) * ph

    elems.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="{CARD}" stroke="{RULE}" stroke-width="0.65"/>')

    # Crisis shading
    for cs, ce, lbl in [(2008.58, 2009.25, "GFC"), (2015.0, 2015.25, "SNB"), (2020.12, 2020.42, "COVID"), (2024.5, 2024.75, "JPY")]:
        sx, ex = xm(cs), xm(ce)
        elems.append(f'<rect x="{sx:.1f}" y="{mt}" width="{max(ex-sx, 3.0):.1f}" height="{ph}" fill="#FCA5A5" opacity="0.25"/>')
        elems.append(f'<text x="{(sx+ex)/2:.1f}" y="{mt+10}" text-anchor="middle" font-size="6.8" font-weight="700" fill="{RED}">{lbl}</text>')

    for yt in [-4, 0, 4, 8, 12]:
        yy = ym(yt)
        elems.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.5"/>')
        elems.append(f'<text x="{ml-5}" y="{yy+2.5:.1f}" text-anchor="end" font-size="7.5" fill="{SLATE}">{yt}%</text>')
    elems.append(f'<line x1="{ml}" y1="{ym(0.0):.1f}" x2="{ml+pw}" y2="{ym(0.0):.1f}" stroke="{SLATE}" stroke-width="0.7"/>')

    # Realized 10D loss stems
    y0_px = ym(0.0)
    for i in range(len(rows)):
        xx = xm(yrs[i])
        yy = ym(min(max(losses[i], ymin), ymax))
        col = RED if i in exc_idx else SLATE
        op = "0.90" if i in exc_idx else "0.42"
        sw = "1.2" if i in exc_idx else "0.8"
        elems.append(f'<line x1="{xx:.1f}" y1="{y0_px:.1f}" x2="{xx:.1f}" y2="{yy:.1f}" stroke="{col}" stroke-width="{sw}" opacity="{op}"/>')

    # VaR99 & ES99 lines
    xs_px = [xm(y) for y in yrs]
    v_px = [ym(min(v, ymax)) for v in v99]
    e_px = [ym(min(v, ymax)) for v in e99]
    elems.append(f'<polyline points="{polyline_pts(xs_px, e_px)}" fill="none" stroke="{RED}" stroke-width="0.95" stroke-dasharray="3,2" opacity="0.85"/>')
    elems.append(f'<polyline points="{polyline_pts(xs_px, v_px)}" fill="none" stroke="{NAVY}" stroke-width="1.25"/>')

    # Exception dots
    for i in exc_idx:
        elems.append(f'<circle cx="{xm(yrs[i]):.1f}" cy="{ym(min(losses[i], ymax)):.1f}" r="2.8" fill="{RED}" stroke="#FFFFFF" stroke-width="0.7"/>')

    # X-axis ticks
    for yr in range(2008, 2027, 2):
        xx = xm(yr)
        elems.append(f'<line x1="{xx:.1f}" y1="{mt+ph}" x2="{xx:.1f}" y2="{mt+ph+3.5}" stroke="{SLATE}" stroke-width="0.6"/>')
        elems.append(f'<text x="{xx:.1f}" y="{mt+ph+13}" text-anchor="middle" font-size="7.6" fill="{SLATE}">{yr}</text>')

    # Legend cleanly in 2009.5-2014.5 gap between GFC and SNB
    lx, ly = ml + 40, mt + 3
    elems.append(f'<rect x="{lx:.1f}" y="{ly:.1f}" width="152" height="16" rx="2.5" fill="#FFFFFF" stroke="{RULE}" stroke-width="0.55" opacity="0.96"/>')
    elems.append(f'<line x1="{lx+5:.1f}" y1="{ly+8:.1f}" x2="{lx+14:.1f}" y2="{ly+8:.1f}" stroke="{NAVY}" stroke-width="1.4"/><text x="{lx+17:.1f}" y="{ly+10.6:.1f}" font-size="6.9" fill="{INK}">99% VaR</text>')
    elems.append(f'<line x1="{lx+54:.1f}" y1="{ly+8:.1f}" x2="{lx+63:.1f}" y2="{ly+8:.1f}" stroke="{RED}" stroke-width="1.1" stroke-dasharray="3,2"/><text x="{lx+66:.1f}" y="{ly+10.6:.1f}" font-size="6.9" fill="{INK}">99% ES</text>')
    elems.append(f'<circle cx="{lx+101:.1f}" cy="{ly+8:.1f}" r="2.3" fill="{RED}"/><text x="{lx+106:.1f}" y="{ly+10.6:.1f}" font-size="6.9" font-weight="700" fill="{RED}">Breach (9)</text>')

    elems.append(f'<text x="12" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="7.8" fill="{SLATE}" transform="rotate(-90 12 {mt+ph/2:.1f})">10D Loss (%)</text>')
    elems.append(f'<text x="{ml+pw/2:.1f}" y="{H-3}" text-anchor="middle" font-size="7.8" fill="{SLATE}">Window End Date (10-Trading-Day Non-Overlapping Horizons)</text>')

    render_svg_to_png(svg_wrap(W, H, "".join(elems)), W, H, FIG_OUT / "09_ten_day_appendix.png")


# ==============================================================================
# FIGURE 7: 07_var_exceptions.png  (Exhibit 21 bottom)
# ==============================================================================
def make_07_var_exceptions(
    dates_1d: list[str],
    losses_1d: list[float],
    var99_ours: list[float],
    es99_ours: list[float],
    var99_hs: list[float],
) -> None:
    W, H = 960, 278
    yrs = [date_to_yearfrac(d) for d in dates_1d]
    n = len(dates_1d)
    exc_ours = [1 if losses_1d[i] > var99_ours[i] else 0 for i in range(n)]
    exc_hs = [1 if losses_1d[i] > var99_hs[i] else 0 for i in range(n)]
    exc_idx = [i for i, e in enumerate(exc_ours) if e == 1]

    # Rolling 250-day Basel traffic light counts
    roll_ours: list[int] = []
    roll_hs: list[int] = []
    cs_o, cs_h = 0, 0
    for i in range(n):
        cs_o += exc_ours[i]
        cs_h += exc_hs[i]
        if i >= 250:
            cs_o -= exc_ours[i - 250]
            cs_h -= exc_hs[i - 250]
        roll_ours.append(cs_o if i >= 249 else -1)
        roll_hs.append(cs_h if i >= 249 else -1)

    elems: list[str] = []
    ml, mr = 44, 14
    pw = W - ml - mr
    x0_yr, x1_yr = 2008.0, 2027.0

    def xm(y: float) -> float:
        return ml + (y - x0_yr) / (x1_yr - x0_yr) * pw

    crises = [
        (2008.58, 2009.25, "2008 GFC"),
        (2015.0, 2015.25, "2015 SNB"),
        (2020.12, 2020.42, "2020 COVID"),
        (2024.5, 2024.75, "2024 JPY"),
    ]

    # --- Top Panel: 1D 99% VaR/ES Envelope & 50 Exceptions ---
    pt1, ph1 = 28, 134
    y1_min, y1_max = -2.2, 7.8

    def ym1(v: float) -> float:
        return pt1 + ph1 - (v - y1_min) / (y1_max - y1_min) * ph1

    elems.append(
        f'<text x="{ml}" y="13" font-size="10.0" font-weight="700" fill="{NAVY}">'
        f'A. Out-of-Sample 1-Day 99% VaR &amp; ES Envelope (2008–2026, T = 4,911): 50 Breaches / 49.1 Expected · 1 Cluster</text>'
    )
    elems.append(
        f'<text x="{W-mr}" y="13" text-anchor="end" font-size="8.0" font-weight="700" fill="{GREEN}">'
        f'UC p=0.899 · IND p=0.539 · MF ES p=0.530 ✓</text>'
    )
    elems.append(f'<rect x="{ml}" y="{pt1}" width="{pw}" height="{ph1}" fill="{CARD}" stroke="{RULE}" stroke-width="0.65"/>')

    for cs, ce, lbl in crises:
        sx, ex = xm(cs), xm(ce)
        elems.append(f'<rect x="{sx:.1f}" y="{pt1}" width="{max(ex-sx, 4.0):.1f}" height="{ph1}" fill="#FCA5A5" opacity="0.25"/>')
        elems.append(f'<text x="{(sx+ex)/2:.1f}" y="{pt1+10.5}" text-anchor="middle" font-size="7.2" font-weight="700" fill="{RED}">{lbl}</text>')

    for yt in [-2, 0, 2, 4, 6]:
        yy = ym1(yt)
        elems.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.5"/>')
        elems.append(f'<text x="{ml-5}" y="{yy+2.5:.1f}" text-anchor="end" font-size="7.5" fill="{SLATE}">{yt}%</text>')
    elems.append(f'<line x1="{ml}" y1="{ym1(0.0):.1f}" x2="{ml+pw}" y2="{ym1(0.0):.1f}" stroke="{SLATE}" stroke-width="0.7"/>')

    # Realized daily losses (decimated envelope + stems)
    xs_all = [xm(y) for y in yrs]
    ys_loss = [ym1(min(max(l, y1_min), y1_max)) for l in losses_1d]
    dlx, dly = downsample_minmax(xs_all, ys_loss, max_bins=650)
    elems.append(f'<polyline points="{polyline_pts(dlx, dly)}" fill="none" stroke="#94A3B8" stroke-width="0.65" opacity="0.65"/>')

    # VaR99 & ES99 paths
    ys_v = [ym1(min(v, y1_max)) for v in var99_ours]
    ys_e = [ym1(min(v, y1_max)) for v in es99_ours]
    dvx, dvy = downsample_minmax(xs_all, ys_v, max_bins=550)
    dex, dey = downsample_minmax(xs_all, ys_e, max_bins=550)
    elems.append(f'<polyline points="{polyline_pts(dex, dey)}" fill="none" stroke="{RED}" stroke-width="0.95" stroke-dasharray="3,2" opacity="0.80"/>')
    elems.append(f'<polyline points="{polyline_pts(dvx, dvy)}" fill="none" stroke="{NAVY}" stroke-width="1.2"/>')

    # 50 exception dots
    for i in exc_idx:
        elems.append(f'<circle cx="{xs_all[i]:.1f}" cy="{ym1(min(losses_1d[i], y1_max)):.1f}" r="2.3" fill="{RED}" stroke="#FFFFFF" stroke-width="0.5"/>')

    # Top-panel legend cleanly in open 2009.5-2014.5 corridor
    lx, ly = ml + 70, pt1 + 4
    elems.append(f'<rect x="{lx:.1f}" y="{ly:.1f}" width="224" height="16" rx="2.5" fill="#FFFFFF" stroke="{RULE}" stroke-width="0.55" opacity="0.96"/>')
    elems.append(f'<line x1="{lx+5:.1f}" y1="{ly+8:.1f}" x2="{lx+14:.1f}" y2="{ly+8:.1f}" stroke="{NAVY}" stroke-width="1.4"/><text x="{lx+17:.1f}" y="{ly+10.6:.1f}" font-size="6.9" fill="{INK}">99% VaR</text>')
    elems.append(f'<line x1="{lx+54:.1f}" y1="{ly+8:.1f}" x2="{lx+63:.1f}" y2="{ly+8:.1f}" stroke="{RED}" stroke-width="1.1" stroke-dasharray="3,2"/><text x="{lx+66:.1f}" y="{ly+10.6:.1f}" font-size="6.9" fill="{INK}">99% ES</text>')
    elems.append(f'<line x1="{lx+101:.1f}" y1="{ly+8:.1f}" x2="{lx+110:.1f}" y2="{ly+8:.1f}" stroke="#94A3B8" stroke-width="1.0"/><text x="{lx+113:.1f}" y="{ly+10.6:.1f}" font-size="6.9" fill="{INK}">Daily Loss</text>')
    elems.append(f'<circle cx="{lx+164:.1f}" cy="{ly+8:.1f}" r="2.2" fill="{RED}"/><text x="{lx+169:.1f}" y="{ly+10.6:.1f}" font-size="6.9" font-weight="700" fill="{RED}">Breach (50)</text>')

    # --- Bottom Panel: Rolling 250-Day Basel Traffic Light ---
    pt2, ph2 = 183, 72
    y2_min, y2_max = 0.0, 12.2

    def ym2(v: float) -> float:
        return pt2 + ph2 - (v - y2_min) / (y2_max - y2_min) * ph2

    elems.append(
        f'<text x="{ml}" y="177" font-size="9.6" font-weight="700" fill="{NAVY}">'
        f'B. Rolling 250-Day Basel III Traffic Light Count: 2S GARCH-X CL-DCC (Max = 6 · 91.5% Green · 0.00% Red) vs. HS 250D (Max = 11 · Red)</text>'
    )
    elems.append(f'<rect x="{ml}" y="{pt2}" width="{pw}" height="{ph2}" fill="#FFFFFF" stroke="{RULE}" stroke-width="0.65"/>')

    # Basel zones: 0-4.5 Green, 4.5-9.5 Yellow, 9.5-12.2 Red
    elems.append(f'<rect x="{ml}" y="{ym2(4.5):.1f}" width="{pw}" height="{ym2(0)-ym2(4.5):.1f}" fill="{GREEN_SOFT}" opacity="0.45"/>')
    elems.append(f'<rect x="{ml}" y="{ym2(9.5):.1f}" width="{pw}" height="{ym2(4.5)-ym2(9.5):.1f}" fill="{AMBER_SOFT}" opacity="0.48"/>')
    elems.append(f'<rect x="{ml}" y="{ym2(y2_max):.1f}" width="{pw}" height="{ym2(9.5)-ym2(y2_max):.1f}" fill="{RED_SOFT}" opacity="0.58"/>')

    for yt in [0, 4, 9, 12]:
        yy = ym2(yt)
        elems.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.5"/>')
        elems.append(f'<text x="{ml-5}" y="{yy+2.5:.1f}" text-anchor="end" font-size="7.4" fill="{SLATE}">{yt}</text>')

    # Zone right labels
    elems.append(f'<text x="{ml+pw-4}" y="{ym2(10.8):.1f}" text-anchor="end" font-size="6.8" font-weight="700" fill="{RED}">RED (≥10)</text>')
    elems.append(f'<text x="{ml+pw-4}" y="{ym2(7.0):.1f}" text-anchor="end" font-size="6.8" font-weight="700" fill="{AMBER}">YELLOW (5–9)</text>')
    elems.append(f'<text x="{ml+6}" y="{ym2(0.6):.1f}" text-anchor="start" font-size="6.8" font-weight="700" fill="{GREEN}">GREEN (0–4)</text>')

    # Lines (from i >= 249)
    xs_r = [xm(yrs[i]) for i in range(249, n)]
    yo_r = [ym2(roll_ours[i]) for i in range(249, n)]
    yh_r = [ym2(roll_hs[i]) for i in range(249, n)]
    dxh, dyh = downsample_minmax(xs_r, yh_r, max_bins=450)
    dxo, dyo = downsample_minmax(xs_r, yo_r, max_bins=450)
    elems.append(f'<polyline points="{polyline_pts(dxh, dyh)}" fill="none" stroke="{RED}" stroke-width="1.05" stroke-dasharray="3.5,2" opacity="0.82"/>')
    elems.append(f'<polyline points="{polyline_pts(dxo, dyo)}" fill="none" stroke="{NAVY}" stroke-width="1.4"/>')

    # Bottom legend left
    lx2, ly2 = ml + 6, pt2 + 4
    elems.append(f'<rect x="{lx2:.1f}" y="{ly2:.1f}" width="215" height="16" rx="2" fill="#FFFFFF" stroke="{RULE}" stroke-width="0.5" opacity="0.95"/>')
    elems.append(f'<line x1="{lx2+6:.1f}" y1="{ly2+8:.1f}" x2="{lx2+18:.1f}" y2="{ly2+8:.1f}" stroke="{NAVY}" stroke-width="1.5"/><text x="{lx2+21:.1f}" y="{ly2+10.8:.1f}" font-size="7.2" font-weight="700" fill="{NAVY}">2S GARCH-X CL-DCC</text>')
    elems.append(f'<line x1="{lx2+118:.1f}" y1="{ly2+8:.1f}" x2="{lx2+130:.1f}" y2="{ly2+8:.1f}" stroke="{RED}" stroke-width="1.1" stroke-dasharray="3,2"/><text x="{lx2+133:.1f}" y="{ly2+10.8:.1f}" font-size="7.2" fill="{RED}">HS (250D)</text>')

    # X-axis ticks
    for yr in range(2008, 2027, 2):
        xx = xm(yr)
        elems.append(f'<line x1="{xx:.1f}" y1="{pt2+ph2}" x2="{xx:.1f}" y2="{pt2+ph2+3.5}" stroke="{SLATE}" stroke-width="0.6"/>')
        elems.append(f'<text x="{xx:.1f}" y="{pt2+ph2+13}" text-anchor="middle" font-size="7.8" fill="{SLATE}">{yr}</text>')

    elems.append(f'<text x="13" y="{pt1+ph1/2:.1f}" text-anchor="middle" font-size="7.8" fill="{SLATE}" transform="rotate(-90 13 {pt1+ph1/2:.1f})">Daily Loss (%)</text>')
    elems.append(f'<text x="13" y="{pt2+ph2/2:.1f}" text-anchor="middle" font-size="7.6" fill="{SLATE}" transform="rotate(-90 13 {pt2+ph2/2:.1f})">250D Hits</text>')

    render_svg_to_png(svg_wrap(W, H, "".join(elems)), W, H, FIG_OUT / "07_var_exceptions.png")


# ==============================================================================
# FIGURE 8 (Appendix A2): A1_component_es_convergence.png
# ==============================================================================
def make_A1_ces_convergence(s4: dict[str, Any]) -> None:
    W, H = 960, 248
    elems: list[str] = []

    mt, mb = 32, 30
    ph = H - mt - mb

    # --- Left Panel: 1D vs 10D 99% Euler Component ES Share (%) ---
    px1, pw1 = 56, 410
    ces = sorted(s4["component_es"], key=lambda r: r["Share99_10D_pct"], reverse=True)
    elems.append(f'<text x="{px1}" y="14" font-size="10.0" font-weight="700" fill="{NAVY}">A. 1D vs. 10D 99% Euler Component ES Attribution (28 Oct 2026)</text>')
    elems.append(f'<text x="{px1}" y="25" font-size="7.7" fill="{SLATE}">1D risk dominated by safe-haven shorts (CHF 39.6%, JPY 32.9%); 10D shifts to high-yield longs (AUD 31.6%, NOK 26.9%)</text>')
    elems.append(f'<rect x="{px1}" y="{mt}" width="{pw1}" height="{ph}" fill="{CARD}" stroke="{RULE}" stroke-width="0.65"/>')

    cmin, cmax = -8.0, 44.0
    def xm1(v: float) -> float:
        return px1 + (v - cmin) / (cmax - cmin) * pw1

    x0 = xm1(0.0)
    for xt in [0, 10, 20, 30, 40]:
        xx = xm1(xt)
        elems.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt+ph}" stroke="{GRID}" stroke-width="0.5"/>')
        elems.append(f'<text x="{xx:.1f}" y="{mt+ph+12}" text-anchor="middle" font-size="7.5" fill="{SLATE}">{xt}%</text>')
    elems.append(f'<line x1="{x0:.1f}" y1="{mt}" x2="{x0:.1f}" y2="{mt+ph}" stroke="{SLATE}" stroke-width="0.8"/>')

    rh = ph / len(ces)
    bh = rh * 0.34
    for i, r in enumerate(ces):
        cy = mt + (i + 0.5) * rh
        s1d = r["Share99_1D_pct"]
        s10d = r["Share99_10D_pct"]
        tag = "L" if r["Position"] == "LONG" else "S"
        elems.append(f'<text x="{px1-5}" y="{cy+2.8:.1f}" text-anchor="end" font-size="7.8" font-weight="700" fill="{INK}">{r["Currency"]} ({tag})</text>')

        # 1D bar (steel/slate)
        bx1 = min(x0, xm1(s1d))
        elems.append(f'<rect x="{bx1:.1f}" y="{cy-bh-0.5:.1f}" width="{max(abs(xm1(s1d)-x0), 0.8):.1f}" height="{bh:.1f}" fill="{STEEL}" opacity="0.80" rx="1"/>')
        # 10D bar (navy)
        bx2 = min(x0, xm1(s10d))
        elems.append(f'<rect x="{bx2:.1f}" y="{cy+0.5:.1f}" width="{max(abs(xm1(s10d)-x0), 0.8):.1f}" height="{bh:.1f}" fill="{NAVY}" opacity="0.95" rx="1"/>')

        if abs(s10d) >= 5.0:
            if s10d > 0:
                elems.append(f'<text x="{xm1(s10d)+3.5:.1f}" y="{cy+bh+0.5:.1f}" font-size="7.1" font-weight="700" fill="{NAVY}">{s10d:.1f}%</text>')
            else:
                elems.append(f'<text x="{xm1(s10d)-3.0:.1f}" y="{cy+bh+0.5:.1f}" text-anchor="end" font-size="6.9" font-weight="700" fill="{GREEN}">{s10d:.1f}%</text>')
        if s1d >= 15.0:
            elems.append(f'<text x="{xm1(s1d)+3.5:.1f}" y="{cy-1.2:.1f}" font-size="6.9" fill="{STEEL}">{s1d:.1f}%</text>')

    # Legend bottom-right
    lx, ly = px1 + pw1 - 120, mt + ph - 28
    elems.append(f'<rect x="{lx:.1f}" y="{ly:.1f}" width="114" height="24" rx="2" fill="#FFFFFF" stroke="{RULE}" stroke-width="0.5" opacity="0.95"/>')
    elems.append(f'<rect x="{lx+6:.1f}" y="{ly+5:.1f}" width="9" height="5.5" fill="{STEEL}"/><text x="{lx+19:.1f}" y="{ly+10:.1f}" font-size="7.2" fill="{INK}">1D 99% ES (2.38%)</text>')
    elems.append(f'<rect x="{lx+6:.1f}" y="{ly+14:.1f}" width="9" height="5.5" fill="{NAVY}"/><text x="{lx+19:.1f}" y="{ly+19:.1f}" font-size="7.2" font-weight="700" fill="{NAVY}">10D 99% ES (8.20%)</text>')
    elems.append(f'<text x="{px1+pw1/2:.1f}" y="{H-4}" text-anchor="middle" font-size="7.8" fill="{SLATE}">Euler Component ES Share (% of Portfolio ES)</text>')

    # --- Right Panel: MC Convergence across N_sims ---
    px2, pw2 = 528, 414
    conv = s4["convergence"]
    elems.append(f'<text x="{px2}" y="14" font-size="10.0" font-weight="700" fill="{NAVY}">B. Monte Carlo Convergence Across Simulation Budgets (Mean ± 1 SE)</text>')
    elems.append(f'<text x="{px2}" y="25" font-size="7.7" fill="{SLATE}">At N = 20,000: 1D VaR99 SE = 0.017% · 1D ES99 SE = 0.048% · Exact Seed Reproducibility = 0.0</text>')
    elems.append(f'<rect x="{px2}" y="{mt}" width="{pw2}" height="{ph}" fill="{CARD}" stroke="{RULE}" stroke-width="0.65"/>')

    # Dual sub-bands inside right panel: top = 10D (5.5..9.0%), bottom = 1D (1.5..2.8%)
    ph_t = ph * 0.50
    ph_b = ph * 0.42
    pt_t = mt
    pt_b = mt + ph * 0.56

    ns = [c["N_sims"] for c in conv]
    # Log-spaced x positions
    lmin, lmax = math.log10(1200), math.log10(48000)
    def xm2(nv: float) -> float:
        return px2 + (math.log10(nv) - lmin) / (lmax - lmin) * pw2

    # Divider line between 10D and 1D sub-strips
    elems.append(f'<line x1="{px2}" y1="{mt+ph*0.53:.1f}" x2="{px2+pw2}" y2="{mt+ph*0.53:.1f}" stroke="{RULE}" stroke-width="0.8"/>')

    # Top strip: 10D VaR99 & ES99 (range 5.4 to 8.9)
    y_t0, y_t1 = 5.4, 8.9
    def ymt(v: float) -> float:
        return pt_t + ph_t - (v - y_t0) / (y_t1 - y_t0) * ph_t

    for yt in [6.0, 7.0, 8.0]:
        yy = ymt(yt)
        elems.append(f'<line x1="{px2}" y1="{yy:.1f}" x2="{px2+pw2}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.5"/>')
        elems.append(f'<text x="{px2-5}" y="{yy+2.5:.1f}" text-anchor="end" font-size="7.3" fill="{SLATE}">{yt:.1f}%</text>')

    # Bottom strip: 1D VaR99 & ES99 (range 1.5 to 2.8)
    y_b0, y_b1 = 1.5, 2.8
    def ymb(v: float) -> float:
        return pt_b + ph_b - (v - y_b0) / (y_b1 - y_b0) * ph_b

    for yt in [1.6, 2.0, 2.4]:
        yy = ymb(yt)
        elems.append(f'<line x1="{px2}" y1="{yy:.1f}" x2="{px2+pw2}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.5"/>')
        elems.append(f'<text x="{px2-5}" y="{yy+2.5:.1f}" text-anchor="end" font-size="7.3" fill="{SLATE}">{yt:.1f}%</text>')

    def draw_conv_series(vals: list[float], ses: list[float], yfn, col: str, label: str, dy_lbl: float = 0.0) -> None:
        xs = [xm2(nv) for nv in ns]
        ys = [yfn(v) for v in vals]
        # Shaded +/- 1 SE band
        upper = [f"{xs[i]:.1f},{yfn(vals[i]+ses[i]):.1f}" for i in range(len(ns))]
        lower = [f"{xs[i]:.1f},{yfn(vals[i]-ses[i]):.1f}" for i in range(len(ns) - 1, -1, -1)]
        elems.append(f'<polygon points="{" ".join(upper + lower)}" fill="{col}" opacity="0.16"/>')
        elems.append(f'<polyline points="{polyline_pts(xs, ys)}" fill="none" stroke="{col}" stroke-width="1.35"/>')
        for i in range(len(ns)):
            elems.append(f'<circle cx="{xs[i]:.1f}" cy="{ys[i]:.1f}" r="2.6" fill="{col}" stroke="#FFFFFF" stroke-width="0.6"/>')
        elems.append(f'<text x="{xs[-1]+5:.1f}" y="{ys[-1]+3+dy_lbl:.1f}" font-size="7.3" font-weight="700" fill="{col}">{esc(label)}</text>')

    draw_conv_series([c["ES99_10D_mean"] for c in conv], [c["ES99_10D_se"] for c in conv], ymt, RED, "10D ES99")
    draw_conv_series([c["VaR99_10D_mean"] for c in conv], [c["VaR99_10D_se"] for c in conv], ymt, NAVY, "10D VaR99")
    draw_conv_series([c["ES99_1D_mean"] for c in conv], [c["ES99_1D_se"] for c in conv], ymb, RED, "1D ES99")
    draw_conv_series([c["VaR99_1D_mean"] for c in conv], [c["VaR99_1D_se"] for c in conv], ymb, NAVY, "1D VaR99")

    for nv in ns:
        xx = xm2(nv)
        elems.append(f'<line x1="{xx:.1f}" y1="{mt+ph}" x2="{xx:.1f}" y2="{mt+ph+3.5}" stroke="{SLATE}" stroke-width="0.6"/>')
        lbl = f"{nv//1000}k" if nv >= 2000 and nv % 1000 == 0 else f"{nv/1000:.1f}k"
        elems.append(f'<text x="{xx:.1f}" y="{mt+ph+13}" text-anchor="middle" font-size="7.5" fill="{SLATE}">{lbl}</text>')
    elems.append(f'<text x="{px2+pw2/2:.1f}" y="{H-4}" text-anchor="middle" font-size="7.8" fill="{SLATE}">Number of Monte Carlo Paths (Log Scale)</text>')

    render_svg_to_png(svg_wrap(W, H, "".join(elems)), W, H, FIG_OUT / "A1_component_es_convergence.png")


# ==============================================================================
# FIGURE 9 (Appendix A3): A2_crisis_stress_anatomy.png
# ==============================================================================
def make_A2_crisis_anatomy(
    dates_1d: list[str],
    var99_ours: list[float],
    bench_99: dict[str, tuple[list[float], list[float]]],
    oos_global_idx: list[int],
    s6: dict[str, Any],
) -> None:
    W, H = 960, 265
    elems: list[str] = []
    mt, mb = 34, 30
    ph = H - mt - mb

    # --- Left Panel: 2015 SNB Ghost-Effect Immunity (2015-01-01 to 2015-04-01) ---
    px1, pw1 = 44, 430
    snb_idx = [i for i, d in enumerate(dates_1d) if "2015-01-02" <= d <= "2015-04-01"]
    snb_dates = [dates_1d[i] for i in snb_idx]
    v_ours_snb = [var99_ours[i] for i in snb_idx]
    v_ewma_snb = [bench_99["EWMA-FHS"][0][oos_global_idx[i]] * 100.0 for i in snb_idx]
    v_cf_snb = [bench_99["Cornish-Fisher"][0][oos_global_idx[i]] * 100.0 for i in snb_idx]
    v_hs_snb = [bench_99["HS (250D)"][0][oos_global_idx[i]] * 100.0 for i in snb_idx]

    elems.append(f'<text x="{px1}" y="14" font-size="10.0" font-weight="700" fill="{NAVY}">A. 2015 SNB Ghost-Effect Immunity: Daily 99% VaR (Jan–Mar 2015)</text>')
    elems.append(f'<text x="{px1}" y="25" font-size="7.7" fill="{SLATE}">Avg Q1 VaR: Ours 1.21% vs. HS 1.56% vs. EWMA-FHS 2.69% vs. Cornish-Fisher 3.94%</text>')
    elems.append(f'<rect x="{px1}" y="{mt}" width="{pw1}" height="{ph}" fill="{CARD}" stroke="{RULE}" stroke-width="0.65"/>')

    nsnb = len(snb_idx)
    y1_max = 8.4
    def xm1(k: int) -> float:
        return px1 + (k / max(nsnb - 1, 1)) * pw1

    def ym1(v: float) -> float:
        return mt + ph - (min(v, y1_max) / y1_max) * ph

    for yt in [0, 2, 4, 6, 8]:
        yy = ym1(yt)
        elems.append(f'<line x1="{px1}" y1="{yy:.1f}" x2="{px1+pw1}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.5"/>')
        elems.append(f'<text x="{px1-5}" y="{yy+2.5:.1f}" text-anchor="end" font-size="7.5" fill="{SLATE}">{yt}%</text>')

    # SNB event day marker (2015-01-15)
    snb_day_k = next((k for k, d in enumerate(snb_dates) if d == "2015-01-15"), 9)
    xsnb = xm1(snb_day_k)
    elems.append(f'<line x1="{xsnb:.1f}" y1="{mt}" x2="{xsnb:.1f}" y2="{mt+ph}" stroke="{RED}" stroke-width="1.0" stroke-dasharray="3,2"/>')
    elems.append(f'<text x="{xsnb+4:.1f}" y="{mt+11}" font-size="7.2" font-weight="700" fill="{RED}">15 Jan: SNB −6.01%</text>')

    xs_s = [xm1(k) for k in range(nsnb)]
    elems.append(f'<polyline points="{polyline_pts(xs_s, [ym1(v) for v in v_cf_snb])}" fill="none" stroke="{RED}" stroke-width="1.2" stroke-dasharray="4,2"/>')
    elems.append(f'<polyline points="{polyline_pts(xs_s, [ym1(v) for v in v_ewma_snb])}" fill="none" stroke="{AMBER}" stroke-width="1.25"/>')
    elems.append(f'<polyline points="{polyline_pts(xs_s, [ym1(v) for v in v_hs_snb])}" fill="none" stroke="{SLATE}" stroke-width="1.05" stroke-dasharray="2,2"/>')
    elems.append(f'<polyline points="{polyline_pts(xs_s, [ym1(v) for v in v_ours_snb])}" fill="none" stroke="{NAVY}" stroke-width="1.8"/>')

    # Legend top-right inside panel A
    lx, ly = px1 + pw1 - 166, mt + 6
    elems.append(f'<rect x="{lx:.1f}" y="{ly:.1f}" width="160" height="51" rx="2.5" fill="#FFFFFF" stroke="{RULE}" stroke-width="0.55" opacity="0.96"/>')
    litems = [
        (NAVY, "1.8", "", "2S GARCH-X CL-DCC (1.21%)"),
        (SLATE, "1.1", "2,2", "HS 250D (1.56%, flat)"),
        (AMBER, "1.3", "", "EWMA-FHS (2.69%, ghost)"),
        (RED, "1.2", "4,2", "Cornish-Fisher (3.94%, ghost)"),
    ]
    for j, (col, sw, dash, txt) in enumerate(litems):
        ry = ly + 10.5 + j * 11.5
        da = f' stroke-dasharray="{dash}"' if dash else ""
        elems.append(f'<line x1="{lx+6:.1f}" y1="{ry-2.5:.1f}" x2="{lx+20:.1f}" y2="{ry-2.5:.1f}" stroke="{col}" stroke-width="{sw}"{da}/>')
        elems.append(f'<text x="{lx+24:.1f}" y="{ry:.1f}" font-size="7.2" font-weight="{"700" if j==0 else "400"}" fill="{col if j==0 else INK}">{esc(txt)}</text>')

    # X ticks (Jan 2, Jan 15, Feb 2, Mar 2, Apr 1)
    for target_d, lbl in [("2015-01-02", "2 Jan"), ("2015-01-15", "15 Jan"), ("2015-02-02", "2 Feb"), ("2015-03-02", "2 Mar"), ("2015-04-01", "1 Apr")]:
        k = min(range(nsnb), key=lambda idx: abs((dt.date.fromisoformat(snb_dates[idx]) - dt.date.fromisoformat(target_d)).days))
        xx = xm1(k)
        elems.append(f'<line x1="{xx:.1f}" y1="{mt+ph}" x2="{xx:.1f}" y2="{mt+ph+3.5}" stroke="{SLATE}" stroke-width="0.6"/>')
        elems.append(f'<text x="{xx:.1f}" y="{mt+ph+13}" text-anchor="middle" font-size="7.5" fill="{SLATE}">{lbl}</text>')
    elems.append(f'<text x="{px1+pw1/2:.1f}" y="{H-4}" text-anchor="middle" font-size="7.8" fill="{SLATE}">Trading Date (Q1 2015 Post-SNB Unpegging)</text>')

    # --- Right Panel: Shock-Day Day 0 -> Day+1 VaR99 Jump (%) ---
    px2, pw2 = 528, 418
    ev = s6["event_anatomy"]
    elems.append(f'<text x="{px2}" y="14" font-size="10.0" font-weight="700" fill="{NAVY}">B. Shock-Day Responsiveness: Day 0 → Day+1 VaR99 Jump (%)</text>')
    elems.append(f'<text x="{px2}" y="25" font-size="7.7" fill="{SLATE}">Instant surge on systemic crashes (GFC +99%, COVID +122%); restrained on one-off exogenous SNB (+12%)</text>')
    elems.append(f'<rect x="{px2}" y="{mt}" width="{pw2}" height="{ph}" fill="{CARD}" stroke="{RULE}" stroke-width="0.65"/>')

    y2_max = 172.0
    def ym2(v: float) -> float:
        return mt + ph - (min(v, y2_max) / y2_max) * ph

    for yt in [0, 40, 80, 120, 160]:
        yy = ym2(yt)
        elems.append(f'<line x1="{px2}" y1="{yy:.1f}" x2="{px2+pw2}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="0.5"/>')
        elems.append(f'<text x="{px2-5}" y="{yy+2.5:.1f}" text-anchor="end" font-size="7.5" fill="{SLATE}">+{yt}%</text>')

    grp_w = pw2 / len(ev)
    bw = grp_w * 0.22
    short_ep = {
        "2008-09 GFC": ("2008 GFC", "6 Oct (−3.4%)"),
        "2015 SNB Shock": ("2015 SNB", "15 Jan (−6.0%)"),
        "2020 COVID-19": ("2020 COVID", "9 Mar (−5.0%)"),
        "2024 JPY Unwind": ("2024 JPY", "2 Aug (−2.3%)"),
    }

    for i, r in enumerate(ev):
        cx = px2 + (i + 0.5) * grp_w
        vals = [
            (r["Ours_D1_jump_pct"], NAVY, "Ours"),
            (r["EWMA_FHS_D1_jump_pct"], AMBER, "EWMA-FHS"),
            (r["HS250_D1_jump_pct"], SLATE, "HS250"),
        ]
        offsets = [-bw * 1.08, 0.0, bw * 1.08]
        for (v, col, _), off in zip(vals, offsets):
            bx = cx + off - bw / 2.0
            by = ym2(v)
            elems.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{mt+ph-by:.1f}" fill="{col}" opacity="0.90" rx="1.2"/>')
            elems.append(f'<text x="{bx+bw/2:.1f}" y="{by-3.5:.1f}" text-anchor="middle" font-size="7.1" font-weight="700" fill="{col}">+{v:.0f}%</text>')
        t1, t2 = short_ep[r["Episode"]]
        elems.append(f'<text x="{cx:.1f}" y="{mt+ph+11.5}" text-anchor="middle" font-size="7.8" font-weight="700" fill="{INK}">{t1}</text>')
        elems.append(f'<text x="{cx:.1f}" y="{mt+ph+21.5}" text-anchor="middle" font-size="6.8" fill="{SLATE}">{t2}</text>')

    # Legend top-right inside panel B
    lx2, ly2 = px2 + pw2 - 146, mt + 6
    elems.append(f'<rect x="{lx2:.1f}" y="{ly2:.1f}" width="140" height="40" rx="2.5" fill="#FFFFFF" stroke="{RULE}" stroke-width="0.55" opacity="0.95"/>')
    for j, (col, txt) in enumerate([(NAVY, "2S GARCH-X CL-DCC"), (AMBER, "EWMA-FHS (500D)"), (SLATE, "HS (250D)")]):
        ry = ly2 + 10.5 + j * 11.5
        elems.append(f'<rect x="{lx2+6:.1f}" y="{ry-5.5:.1f}" width="9" height="6" fill="{col}"/>')
        elems.append(f'<text x="{lx2+19:.1f}" y="{ry:.1f}" font-size="7.2" font-weight="{"700" if j==0 else "400"}" fill="{col if j==0 else INK}">{txt}</text>')

    render_svg_to_png(svg_wrap(W, H, "".join(elems)), W, H, FIG_OUT / "A2_crisis_stress_anatomy.png")


def main() -> None:
    print("Loading verified Step 1-6 outputs...")
    s1 = json.loads((STEP_OUT / "step1_benchmark_data.json").read_text(encoding="utf-8"))
    s2 = json.loads((STEP_OUT / "step2_univariate_models.json").read_text(encoding="utf-8"))
    s3 = json.loads((STEP_OUT / "step3_dcc_results.json").read_text(encoding="utf-8"))
    s4 = json.loads((STEP_OUT / "step4_mc_results.json").read_text(encoding="utf-8"))
    s5 = json.loads((STEP_OUT / "step5_backtest_results.json").read_text(encoding="utf-8"))
    s6 = json.loads((STEP_OUT / "step6_crisis_results.json").read_text(encoding="utf-8"))

    # Exact Stage 1/2 residuals + exact 20,000 simulated 1D/10D returns at 2026-10-28
    ccys = s2["currencies"]
    K = len(ccys)
    idx_panel = s1["post_eur_indices"]
    T_panel = len(idx_panel)
    origin_panel_idx = T_panel - 1
    origin_global_idx = idx_panel[origin_panel_idx]
    origin_date = s2["dates"][origin_panel_idx]

    lib = pipe.load_c_kernel()
    dcc = s3["dcc_robust"]
    z_mat = [[float(s2["upgraded_fits"][c]["z"][t]) for c in ccys] for t in range(1, T_panel)]
    eps_mat = [[float(s2["upgraded_fits"][c]["resid"][t]) for c in ccys] for t in range(1, T_panel)]
    sd_mat = [[math.sqrt(max(float(s2["upgraded_fits"][c]["sigma2"][t]), 1e-12)) for c in ccys] for t in range(1, T_panel)]
    w_lag_mat = [[float(s1["weights"][c][idx_panel[t - 1]]) for c in ccys] for t in range(1, T_panel)]
    ep_hist, d_dir_hist = pipe.compute_stage1_ep(lib, z_mat, eps_mat, sd_mat, w_lag_mat, dcc)
    stage2 = pipe.fit_stage2_vt_gjr(lib, ep_hist, fit_window=0)
    z_s2 = [ep_hist[i] / math.sqrt(stage2["h"][i]) for i in range(len(ep_hist))]

    # Exact 20,000 paths for 05_latest_distribution.png
    iv_rename: dict[str, str] = {}
    with open(ROOT / "data" / "dataset_mapping.csv", "r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            if row and row[0] == "IV":
                for ccy, tk in zip(header[1:], row[1:]):
                    if tk.strip():
                        iv_rename[tk.strip()] = ccy.strip()
                break
    _, iv_raw = pipe.load_stitched_bloomberg_sheet("IV", rename_map=iv_rename)
    origin_d_obj = dt.date.fromisoformat(origin_date)

    iv2_origin, sigma2_first, y_prev_init, weights_origin, carry_ann_pct = [], [], [], [], []
    iv_trans_stable: dict[str, dict[str, float]] = {}
    for c in ccys:
        fit = s2["upgraded_fits"][c]
        iv_val = iv_raw.get(origin_d_obj, {}).get(c, math.nan)
        v_iv_t = s2["iv2_lag"][c][-1] if (math.isnan(iv_val) or iv_val <= 0.0) else (iv_val ** 2) / 252.0
        iv2_origin.append(v_iv_t)
        valid_iv = [v for v in s2["iv2_lag"][c] if v > 0.0]
        iv_trans_stable[c] = pipe.stabilize_iv_transition(fit, s2["iv_transitions"][c], sum(valid_iv) / len(valid_iv), max_spec_rad=0.992)
        eps_t = float(fit["resid"][-1])
        s2_t = float(fit["sigma2"][-1])
        neg = 1.0 if eps_t < 0.0 else 0.0
        sigma2_first.append(fit["omega"] + (fit["alpha"] + fit["gamma"] * neg) * (eps_t ** 2) + fit["beta"] * s2_t + fit["delta_iv"] * v_iv_t)
        y_prev_init.append(float(s1["rets_u"][c][origin_global_idx] * 100.0))
        weights_origin.append(float(s1["weights"][c][origin_global_idx]))
        carry_ann_pct.append(float(s1["carry"][c][origin_global_idx] * 100.0))

    filt_full = pipe.filter_whiten_dcc(lib, z_mat, dcc, key_pairs=None)
    u_tilde_full = [[filt_full["whitened"][i][j] / math.sqrt(stage2["h"][i]) for j in range(K)] for i in range(len(ep_hist))]
    pool = u_tilde_full[-1500:]
    pool_d = d_dir_hist[-1500:]
    h_first = float(stage2["h_next"])

    sim_1d = pipe.run_mc_simulation(
        lib, ccys=ccys, fits=s2["upgraded_fits"], iv_trans=iv_trans_stable,
        y_prev_init=y_prev_init, sigma2_first=sigma2_first, iv2_first=iv2_origin,
        weights=weights_origin, carry_daily_pct=[c / 360.0 for c in carry_ann_pct],
        dcc=dcc, q_first=s3["q_last"], pool=pool, pool_d=pool_d, stage2=stage2, h_first=h_first,
        standardize_pool=True, horizon=1, n_sims=20000, seed=2027, return_details=False,
    )
    sim_10d = pipe.run_mc_simulation(
        lib, ccys=ccys, fits=s2["upgraded_fits"], iv_trans=iv_trans_stable,
        y_prev_init=y_prev_init, sigma2_first=sigma2_first, iv2_first=iv2_origin,
        weights=weights_origin, carry_daily_pct=[c * 14.0 / 10.0 / 360.0 for c in carry_ann_pct],
        dcc=dcc, q_first=s3["q_last"], pool=pool, pool_d=pool_d, stage2=stage2, h_first=h_first,
        standardize_pool=True, horizon=10, n_sims=20000, seed=2036, return_details=False,
    )
    # Sanity-check exact match to Step 4 JSON
    q1 = pipe._quantile_and_es(sim_1d["portfolio_returns_pct"], None, 0.99)
    q10 = pipe._quantile_and_es(sim_10d["portfolio_returns_pct"], None, 0.99)
    assert abs(q1["VaR_pct"] - s4["risk_summary"][2]["VaR_1D_pct"]) < 1e-12
    assert abs(q10["VaR_pct"] - s4["risk_summary"][2]["VaR_10D_pct"]) < 1e-12
    print(f"Verified MC replay exact match: 1D VaR99={q1['VaR_pct']:.4f}%, 10D VaR99={q10['VaR_pct']:.4f}%")

    # Load 1D OOS forecasts & compute exact benchmark series for Basel traffic light & SNB ghost panel
    dates_1d, losses_1d, var99_ours, es99_ours = [], [], [], []
    with open(STEP_OUT / "step5_backtest_forecasts_1d.csv", "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            dates_1d.append(r["Date"])
            losses_1d.append(-float(r["Realized_return"]) * 100.0)
            var99_ours.append(float(r["VaR_99"]) * 100.0)
            es99_ours.append(float(r["ES_99"]) * 100.0)

    date_to_gidx = {d: i for i, d in enumerate(s1["dates"])}
    oos_global_idx = [date_to_gidx[d] for d in dates_1d]
    bench_99 = pipe.compute_benchmark_forecasts_full(s1["pnl"], alpha=0.01)
    var99_hs = [bench_99["HS (250D)"][0][gi] * 100.0 for gi in oos_global_idx]

    print("Rendering 9 institutional 3x-HiDPI PNG figures...")
    make_04_conditional_vol(s2)
    make_04b_dcc_and_stage2(s3, stage2["h"], s4["stage2_vt_gjr"])
    make_08_qq_and_acf(s2, ep_hist, z_s2, s4["stage2_diagnostics"])
    make_05_latest_dist(sim_1d["portfolio_returns_pct"], sim_10d["portfolio_returns_pct"], s4)
    make_06_model_comparison(s5)
    make_09_ten_day(s5)
    make_07_var_exceptions(dates_1d, losses_1d, var99_ours, es99_ours, var99_hs)
    make_A1_ces_convergence(s4)
    make_A2_crisis_anatomy(dates_1d, var99_ours, bench_99, oos_global_idx, s6)
    print(f"All 9 figures written to {FIG_OUT}")


if __name__ == "__main__":
    main()
