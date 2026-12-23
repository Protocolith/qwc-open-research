#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Draw every figure of this repository from the stored result records. Standard library only.

Run: python scripts/figures/make_figures.py    writes docs/figures/*.svg
"""
import html
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
HIST, OUT = ROOT / "docs/proofs/hist", ROOT / "docs/figures"
BLUE, GREY, INK, SOFT, FAINT = "#3b82ff", "#93aebb", "#e8f3f5", "#93aebb", "#5f7d8c"
SANS = "'Avenir Next','Helvetica Neue',Arial,sans-serif"
MONO = "'SF Mono',Menlo,Consolas,monospace"


def rec(name):
    return json.loads((HIST / f"{name}.json").read_text())


class Fig:
    def __init__(self, name, height, kicker, title, source, alt):
        self.name, self.h, self.b = name, height, []
        self.b.append(
            f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1200 {height}' role='img' aria-label='{html.escape(alt, True)}'>"
            f"<title>{html.escape(alt)}</title><defs><radialGradient id='a'><stop offset='0' stop-color='#3b82ff' stop-opacity='.22'/>"
            "<stop offset='1' stop-color='#3b82ff' stop-opacity='0'/></radialGradient><radialGradient id='b'><stop offset='0' "
            "stop-color='#34d399' stop-opacity='.14'/><stop offset='1' stop-color='#34d399' stop-opacity='0'/></radialGradient>"
            "<pattern id='p' width='64' height='64' patternUnits='userSpaceOnUse'><path d='M64 0V64H0' fill='none' stroke='#8cc8e6' "
            f"stroke-opacity='.035'/></pattern></defs><rect width='1200' height='{height}' fill='#050d16'/>"
            f"<circle cx='80' cy='40' r='420' fill='url(#a)'/><circle cx='1150' cy='{height - 30}' r='420' fill='url(#b)'/>"
            f"<rect width='1200' height='{height}' fill='url(#p)'/><path d='M60 58H92' stroke='#22d3ee' stroke-width='2'/>")
        self.t(104, 63, kicker.upper(), 14, "#22d3ee", MONO, extra="letter-spacing='2'")
        self.t(60, 106, title, 30, INK, weight=600)
        self.b.append(f"<rect x='60' y='136' width='1080' height='{height - 206}' rx='16' fill='#08172a' fill-opacity='.72' "
                      "stroke='#8cc8e6' stroke-opacity='.16'/>")
        self.t(60, height - 34, source, 14, FAINT)

    def t(self, x, y, s, size=16, fill=SOFT, font=SANS, anchor="start", weight=400, extra=""):
        self.b.append(f"<text x='{x:.1f}' y='{y:.1f}' font-family=\"{font}\" font-size='{size}' fill='{fill}' text-anchor='{anchor}' "
                      f"font-weight='{weight}' {extra}>{html.escape(str(s))}</text>")

    def line(self, x1, y1, x2, y2, c="#8cc8e6", o=.14, w=1):
        self.b.append(f"<path d='M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}' stroke='{c}' stroke-opacity='{o}' stroke-width='{w}'/>")

    def dot(self, x, y, c, r=7):
        self.b.append(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='{r}' fill='{c}' stroke='#08172a' stroke-width='2'/>")

    def bar(self, x0, x1, y, hgt, c):
        x0, x1 = min(x0, x1), max(x0, x1)
        r = min(4, (x1 - x0) / 2)
        self.b.append(f"<path d='M{x0:.1f} {y:.1f}H{x1 - r:.1f}a{r:.1f} {r:.1f} 0 0 1 {r:.1f} {r:.1f}V{y + hgt - r:.1f}"
                      f"a{r:.1f} {r:.1f} 0 0 1 -{r:.1f} {r:.1f}H{x0:.1f}Z' fill='{c}'/>")

    def key(self, items, y=166):
        x = 90
        for c, label in items:
            self.dot(x, y - 5, c)
            self.t(x + 14, y, label, 15)
            x += 44 + 8.2 * len(label)

    def save(self):
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{self.name}.svg").write_text("".join(self.b) + "</svg>\n")


def dumbbell(f, rows, x0, x1, lo, hi, ticks, fmt, top):
    """rows: (label, note, qwc, other)"""
    def X(v):
        return x0 + (v - lo) / (hi - lo) * (x1 - x0)
    bottom = top + 38 * len(rows)
    for v in ticks:
        f.line(X(v), top - 16, X(v), bottom - 10)
        f.t(X(v), bottom + 12, fmt(v), 14, FAINT, MONO, "middle")
    for i, (label, note, a, b) in enumerate(rows):
        y = top + 38 * i
        f.t(90, y + 5, label, 16, INK)
        f.t(x0 - 24, y + 5, note, 14, FAINT, MONO, "end")
        f.line(X(a), y, X(b), y, GREY, .45, 2)
        f.dot(X(b), y, GREY)
        f.dot(X(a), y, BLUE)
        f.t(x1 + 90, y + 5, fmt(a), 15, INK, MONO, "end")
        f.t(x1 + 170, y + 5, fmt(b), 15, SOFT, MONO, "end")
    f.t(x1 + 90, top - 26, "QWC", 14, INK, anchor="end")
    f.t(x1 + 170, top - 26, "other", 14, SOFT, anchor="end")


def domains():
    d = json.loads((ROOT / "docs/reruns/domains.json").read_text())["gate_b_by_target_domain"]
    rows = [(k, f"{v['pairs']} pairs", 100 * v["qwc_usable"] / v["pairs"], 100 * v["range_check_usable"] / v["pairs"]) for k, v in d.items()]
    f = Fig("fig2_domains", 664, "Threshold transfer by domain", "Eight domains, one configuration: ahead in seven, behind on synthetic data",
            "Fig. 2 · TSB-AD-U, 237 family pairs (Gate B), domain of the target family. Descriptive, made after the results were known; small groups; Mixed = several domains.",
            "Share of pairs in which a transferred alarm threshold stays usable, by domain, QWC against a range check")
    f.key([(BLUE, "QWC, usable thresholds"), (GREY, "range check, usable thresholds")])
    dumbbell(f, rows, 380, 900, 0, 60, (0, 20, 40, 60), lambda v: f"{v:.0f} %", 220)
    f.save()


def matrix():
    r = rec("W2.2-cross-domain-matrix")["statistic"]["per_domain"]
    nice = {"finance": "Finance", "NCEI stations": "Weather stations (NCEI)", "et0_fao_evapotranspiration": "Evapotranspiration",
            "cloud_cover_mean": "Cloud cover", "precipitation_sum": "Precipitation", "relative_humidity_2m_mean": "Relative humidity",
            "shortwave_radiation_sum": "Solar radiation", "soil_moisture_0_to_7cm_mean": "Soil moisture",
            "soil_temperature_0_to_7cm_mean": "Soil temperature", "surface_pressure_mean": "Surface pressure",
            "temperature_2m_mean": "Air temperature", "wind_speed_10m_max": "Wind speed"}
    rows = [(nice[k], f"{v['n_series']} series", v["ours"], v["oracle"]) for k, v in sorted(r.items(), key=lambda kv: -kv[1]["ours"])]
    f = Fig("fig3_cross_domain", 784, "Planted changes, twelve domains", "One fixed setting against the setting tuned for each domain",
            "Fig. 3 · AUC, planted changes (W2.2). Parity on average (p = 0.85). The preregistered recheck on a larger set did NOT confirm it.",
            "AUC of one fixed QWC configuration against a configuration tuned per domain, twelve domains")
    f.key([(BLUE, "QWC, one configuration for all"), (GREY, "best competitor tuned for the domain")])
    dumbbell(f, rows, 420, 900, .55, .90, (.6, .7, .8, .9), lambda v: f"{v:.2f}", 220)
    f.save()


def planted_real():
    p, r = rec("H1-nonfinancial-niche")["statistic"], rec("H1-real")["statistic"]
    rows = [("Planted change, finance", p["financial"]), ("Planted change, weather and climate", p["nonfinancial"]),
            ("Natural change, finance", r["financial"]), ("Natural change, weather and climate", r["nonfinancial"])]
    f = Fig("fig4_planted_vs_natural", 470, "The result that limits the method", "It finds changes I planted, not changes that occur naturally",
            "Fig. 4 · AUC minus the best standard detector, 95 % interval (H1, H1-real). Right of zero = QWC is better.",
            "Difference in AUC between QWC and the best standard detector for planted and natural changes")
    lo, hi, x0, x1 = -.1, .2, 460, 980

    def X(v):
        return x0 + (v - lo) / (hi - lo) * (x1 - x0)
    for v in (-.1, 0, .1, .2):
        f.line(X(v), 160, X(v), 352, o=.5 if v == 0 else .14)
        f.t(X(v), 376, f"{v:+.1f}" if v else "0", 14, FAINT, MONO, "middle")
    for i, (label, s) in enumerate(rows):
        y = 186 + 46 * i
        f.t(90, y + 5, label, 16, INK)
        f.line(X(s["gap_ci95"][0]), y, X(s["gap_ci95"][1]), y, BLUE, .7, 3)
        f.dot(X(s["gap"]), y, BLUE)
        f.t(1100, y + 5, f"{s['gap']:+.3f}", 15, INK, MONO, "end")
    f.save()


def benchmarks():
    f = Fig("fig5_public_benchmarks", 720, "Public benchmarks", "As a general anomaly detector it does not work",
            "Fig. 5 · Standard profile. Competitor scores as published by NAB and SKAB. On NAB, QWC lies inside the range of random scores (4.0-18.5).",
            "Leaderboards of NAB and SKAB with the position of QWC near the bottom")
    for x, name, title in ((90, "R4-nab-public-benchmark", "NAB · 58 series"), (650, "R5-skab-regime-benchmark", "SKAB · 33 experiments")):
        s = rec(name)["statistic"]
        rows = sorted([(k, v, GREY) for k, v in s["leaderboard_standard"].items()] + [("QWC", s["our_scores"]["standard"]["score"], BLUE)],
                      key=lambda r: -r[1])
        top = max(r[1] for r in rows)
        f.t(x, 176, title, 17, INK, weight=600)
        for i, (k, v, c) in enumerate(rows):
            y = 200 + 28 * i
            f.t(x + 168, y + 13, k, 14, INK if k == "QWC" else SOFT, anchor="end", weight=700 if k == "QWC" else 400)
            w = 210 * max(v, 0) / top
            if w > 1:
                f.bar(x + 180, x + 180 + w, y, 18, c)
            f.t(x + 190 + w, y + 14, f"{v:.2f}", 13, INK if k == "QWC" else FAINT, MONO)
    f.save()


def abstain():
    c = rec("GateC-abstain-signal-v2")["holdout_result"]["confusion"]
    groups = [("Transfers that turned out bad", c["tp_abstained_and_was_bad"], c["fn_trusted_but_was_bad"]),
              ("Transfers that turned out good", c["fp_abstained_but_was_good"], c["tn_trusted_and_was_good"])]
    f = Fig("fig6_abstention", 380, "Refusing without labels", "It warns about 58 % of bad transfers and about 9 % of good ones",
            "Fig. 6 · Gate C, 132 held-out pairs from 12 families not used to choose the cut-off. 36 bad transfers were NOT flagged.",
            "Share of bad and good threshold transfers flagged by the unlabelled warning signal")
    f.key([(BLUE, "flagged, do not trust"), (GREY, "not flagged")])
    for i, (label, a, b) in enumerate(groups):
        y, k = 196 + 52 * i, 660 / (a + b)
        f.t(90, y + 21, label, 16, INK)
        f.bar(370, 370 + a * k - 1, y, 30, BLUE)
        f.bar(370 + a * k + 1, 1030, y, 30, GREY)
        f.t(1110, y + 21, f"{a} of {a + b}", 15, INK, MONO, "end")
    f.save()


if __name__ == "__main__":
    for draw in (domains, matrix, planted_real, benchmarks, abstain):
        draw()
    print(*sorted(p.name for p in OUT.glob("*.svg")), sep="\n")
