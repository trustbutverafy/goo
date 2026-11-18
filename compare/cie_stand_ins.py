"""How far the stand-ins (an analytic fit to the observer; a black body for daylight) are from the CIE's tables, for
18 bands of 20 nm from 380 to 740 nm. Reads the two CIE files given as arguments as numbers only. Prints."""
import sys, math
def table(path, cols):
    out = {}
    for line in open(path, encoding="ascii", errors="replace"):
        p = line.strip().split(",")
        try: out[int(float(p[0]))] = [float(x) for x in p[1:1 + cols]]
        except (ValueError, IndexError): pass
    return out
cmf, d65 = table(sys.argv[1], 3), table(sys.argv[2], 1)
def fit(nm):
    g = lambda c, a, b: math.exp(-0.5 * ((nm - c) / (a if nm < c else b)) ** 2)
    return [1.056 * g(599.8, 37.9, 31.0) + 0.362 * g(442.0, 16.0, 26.7) - 0.065 * g(501.1, 20.4, 26.2),
            0.821 * g(568.8, 46.9, 40.5) + 0.286 * g(530.9, 16.3, 31.1),
            1.217 * g(437.0, 11.8, 36.0) + 0.681 * g(459.0, 26.0, 13.8)]
planck = lambda nm, T=6504.0: 1.0 / ((nm * 1e-3) ** 5 * (math.exp(1.438776877e-2 / (nm * 1e-9 * T)) - 1.0))
BANDS = [(380 + 20 * b, 400 + 20 * b) for b in range(18)]
def weights(observer, light):
    w = []
    for lo, hi in BANDS:
        s = [0.0, 0.0, 0.0]
        for nm in range(lo, hi):                       # each nanometre by its two ends' mean
            for e in (nm, nm + 1):
                o, l = observer(e), light(e)
                for k in range(3): s[k] += 0.5 * o[k] * l
        w.append(s)
    y = sum(x[1] for x in w)
    return [[v / y for v in x] for x in w]
obs_t = lambda nm: cmf[nm]; obs_f = fit
day_t = lambda nm: d65[nm][0]; day_b = planck
def mat_inv(a):
    c = lambda i, j: a[(i+1)%3][(j+1)%3]*a[(i+2)%3][(j+2)%3] - a[(i+1)%3][(j+2)%3]*a[(i+2)%3][(j+1)%3]
    det = sum(a[0][j] * c(0, j) for j in range(3))
    return [[c(j, i) / det for j in range(3)] for i in range(3)]
mul = lambda a, v: [sum(a[i][k] * v[k] for k in range(3)) for i in range(3)]
xyz_of = lambda x, y: [x / y, 1.0, (1 - x - y) / y]
D65W = xyz_of(0.3127, 0.3290)
BRAD = [[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]]
def lab(w, refl):
    xyz = [sum(r * b[k] for r, b in zip(refl, w)) for k in range(3)]
    white = [sum(b[k] for b in w) for k in range(3)]
    f, t = mul(BRAD, white), mul(BRAD, D65W)
    cone = mul(BRAD, xyz); adapted = mul(mat_inv(BRAD), [cone[i] * t[i] / f[i] for i in range(3)])
    g = lambda v: v ** (1 / 3) if v > (6 / 29) ** 3 else v / (3 * (6 / 29) ** 2) + 4 / 29
    fx, fy, fz = (g(adapted[i] / D65W[i]) for i in range(3))
    return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)]
de = lambda a, b: math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
mid = [lo + 10 for lo, _ in BANDS]
ramp = lambda lo, hi, a, b: [lo + (hi - lo) / (1 + math.exp(-(m - a) / b)) for m in mid]
bump = lambda c, s, top=0.8, floor=0.05: [floor + (top - floor) * math.exp(-0.5 * ((m - c) / s) ** 2) for m in mid]
SCENES = {"paper 0.9": [0.9] * 18, "grey 0.2": [0.2] * 18, "red earth wash (0.36 to 0.67)": ramp(0.36, 0.67, 590, 25), "red earth stroke (0.04 to 0.22)": ramp(0.04, 0.22, 610, 25),
          "white (0.95)": [0.95] * 18, "a yellow (edge at 510)": ramp(0.05, 0.85, 510, 8), "an orange (edge at 570)": ramp(0.05, 0.85, 570, 8), "a red (edge at 610)": ramp(0.04, 0.8, 610, 8),
          "a green (bump at 530)": bump(530, 30), "a blue (bump at 450)": bump(450, 25), "a violet (bump at 410)": bump(410, 20), "a cyan (edge down at 580)": [0.9 - x for x in ramp(0.05, 0.85, 580, 10)],
          "a magenta (dip at 540)": [0.85 - x for x in bump(540, 35, 0.8, 0.0)]}
ref = weights(obs_t, day_t)
cases = {"the fit, under the CIE's D65": weights(obs_f, day_t), "the CIE's observer, under a 6504 K black body": weights(obs_t, day_b), "both stand-ins (what goo has now)": weights(obs_f, day_b)}
print("colour difference (CIELAB, Delta E*ab; about 1 is just noticeable side by side) from the CIE's observer under the CIE's D65:")
for name, w in cases.items():
    ds = {k: de(lab(ref, v), lab(w, v)) for k, v in SCENES.items()}
    worst = max(ds, key=ds.get)
    print(f"  {name}: mean {sum(ds.values()) / len(ds):.2f}, worst {ds[worst]:.2f} ({worst}); the two paints: wash {ds['red earth wash (0.36 to 0.67)']:.2f}, stroke {ds['red earth stroke (0.04 to 0.22)']:.2f}")
print("the fit against the table, 380 to 740 nm: largest difference in x, y, z:", [round(max(abs(fit(nm)[k] - cmf[nm][k]) for nm in range(380, 741)), 4) for k in range(3)], "(the functions peak near 1.06, 1.00, 1.78)")
wt = [sum(b[k] for b in cases["the CIE's observer, under a 6504 K black body"]) for k in range(3)]; wr = [sum(b[k] for b in ref) for k in range(3)]
xy = lambda w: (round(w[0] / sum(w), 4), round(w[1] / sum(w), 4))
print("white point over these bands: D65", xy(wr), "; black body", xy(wt), "; nominal D65 (0.3127, 0.3290)")
