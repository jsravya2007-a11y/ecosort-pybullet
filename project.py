"""
EcoSort v8 - AI waste-segregation robot cell (PyBullet)
Track: AI for Sustainability / Green Tech

What it does
  Items ride a conveyor through a sensor gate (colour, moisture, metal, weight).
  A k-NN classifier reads the noisy sensor values and picks a bin. A 7-axis arm
  then places the item. Low-confidence items go to UNSURE for a human check;
  multi-material items go to MIXED for a secondary sorting line. Full bins are
  collected, and the final report shows purity, weight, CO2e avoided and arm energy.

v8: cleaner wording and smaller on-screen text (still readable).
  3D view: drag = rotate, wheel = zoom, Ctrl+drag = pan, keys 1-6 = camera views.
  Second window ("EcoSort - Live Output"): current item, live bin table,
  MIXED-bin contents, totals, log and final report.

Run:   pip install pybullet numpy
       python ecosort_v8_pybullet.py
       python ecosort_v8_pybullet.py --items 16 --capacity 4 --speed 2.5
       python ecosort_v8_pybullet.py --headless
"""
import argparse
import csv
import math
import random
import time
from collections import Counter, defaultdict

import numpy as np
import pybullet as p
import pybullet_data

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
ap = argparse.ArgumentParser()
ap.add_argument("--headless", action="store_true", help="run without GUI")
ap.add_argument("--items", type=int, default=12, help="number of waste items")
ap.add_argument("--capacity", type=int, default=4, help="items per bin before collection (max 5)")
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--speed", type=float, default=1.5, help="GUI playback speed")
ap.add_argument("--no-window", action="store_true", help="do not open the separate output window")
ARGS = ap.parse_args()
GUI = not ARGS.headless
CAP = max(1, min(5, ARGS.capacity))
random.seed(ARGS.seed)
np.random.seed(ARGS.seed)

DT = 1.0 / 240.0
EE = 6
DOWN = p.getQuaternionFromEuler([math.pi, 0, 0])
IDENT = [0, 0, 0, 1]

# Layout (metres). Robot base at the origin.
BELT_Y, BELT_X0, BELT_X1, BELT_TOP = -0.50, -0.60, 0.35, 0.02
BELT_SPEED = 0.30
SPAWN_X, GATE_X, PICK_X = -0.50, -0.15, 0.25

CLASSES = ["organic", "plastic", "metal", "paper", "mixed"]
BIN_ORDER = ["organic", "plastic", "metal", "paper", "mixed", "reject"]
BIN_ANGLE = {n: 30 * i for i, n in enumerate(BIN_ORDER)}      # 0..150 degrees
BIN_RADIUS, BIN_HALF, BIN_WALL_H = 0.55, 0.10, 0.14

CLASS_RGB = {"organic": (0.20, 0.80, 0.20), "plastic": (0.25, 0.50, 1.00),
             "metal": (0.75, 0.75, 0.80), "paper": (1.00, 0.85, 0.30),
             "mixed": (0.75, 0.45, 0.95), "reject": (1.00, 0.25, 0.25)}
# Dark text colours (readable on the light floor from every camera angle)
INK = (0.04, 0.04, 0.10)
BLUE_INK, GREEN_INK = (0.0, 0.18, 0.60), (0.0, 0.42, 0.0)
AMBER_INK, RED_INK = (0.60, 0.36, 0.0), (0.72, 0.0, 0.0)
CLASS_INK = {"organic": (0.0, 0.42, 0.0), "plastic": (0.0, 0.18, 0.70),
             "metal": (0.22, 0.22, 0.28), "paper": (0.55, 0.38, 0.0),
             "mixed": (0.42, 0.08, 0.60), "reject": (0.72, 0.0, 0.0)}
BIN_TITLE = {"organic": "ORGANIC", "plastic": "PLASTIC", "metal": "METAL",
             "paper": "PAPER", "mixed": "MIXED", "reject": "UNSURE"}
BIN_NOTE = {"organic": "compost / biogas", "plastic": "recycled into pellets",
            "metal": "smelted and reused", "paper": "pulped and recycled",
            "mixed": "secondary sorting line", "reject": "human re-check"}

# Indicative CO2e saved (kg CO2e per kg) vs landfill. Placeholder numbers for
# the demo - replace with sourced factors (e.g. EPA WARM) before presenting.
CO2_FACTOR = {"organic": 0.4, "plastic": 1.5, "metal": 4.0, "paper": 0.9, "mixed": 0.3}

# Sensor model per material: moisture 0-1, inductive(metal) 0-1, weight g
SENSOR = {
    "organic": dict(moist=0.80, ind=0.02, w=(120, 40)),
    "plastic": dict(moist=0.05, ind=0.02, w=(40, 15)),
    "metal":   dict(moist=0.03, ind=0.95, w=(130, 30)),
    "paper":   dict(moist=0.20, ind=0.02, w=(30, 10)),
    "mixed":   dict(moist=0.50, ind=0.30, w=(70, 25)),   # conflicting signals
}
CAN_BE_DIRTY = ("plastic", "metal", "paper")


# ----------------------------------------------------------------------------
# 1. Recognisable 3D waste items built from primitives
# ----------------------------------------------------------------------------
def C(kind, size, rgba, off=(0, 0, 0)):
    return dict(kind=kind, size=size, rgba=rgba, off=off)


WASTE = {
    "plastic": [
        dict(name="PET bottle", rgb=(0.2, 0.5, 0.9), parts=[
            C("cyl", (0.022, 0.09), (0.2, 0.5, 0.9, 0.85)),
            C("cyl", (0.012, 0.03), (0.2, 0.5, 0.9, 0.85), (0, 0, 0.06)),
            C("cyl", (0.014, 0.012), (1, 1, 1, 1), (0, 0, 0.081))]),
        dict(name="Plastic cup", rgb=(0.9, 0.2, 0.2), parts=[
            C("cyl", (0.03, 0.07), (0.9, 0.2, 0.2, 1)),
            C("cyl", (0.034, 0.008), (0.6, 0.1, 0.1, 1), (0, 0, 0.035))]),
    ],
    "metal": [
        dict(name="Soda can", rgb=(0.72, 0.72, 0.75), parts=[
            C("cyl", (0.03, 0.10), (0.75, 0.75, 0.78, 1)),
            C("cyl", (0.0305, 0.03), (0.8, 0.1, 0.1, 1)),
            C("cyl", (0.025, 0.004), (0.5, 0.5, 0.52, 1), (0, 0, 0.052))]),
        dict(name="Tin can", rgb=(0.65, 0.6, 0.55), parts=[
            C("cyl", (0.035, 0.07), (0.6, 0.6, 0.62, 1)),
            C("cyl", (0.0355, 0.04), (0.9, 0.6, 0.2, 1))]),
    ],
    "organic": [
        dict(name="Banana peel", rgb=(0.9, 0.8, 0.25), parts=[
            C("box", (0.05, 0.014, 0.012), (0.95, 0.85, 0.2, 1)),
            C("box", (0.04, 0.01, 0.005), (0.95, 0.85, 0.2, 1), (0, 0, 0.014)),
            C("box", (0.006, 0.01, 0.01), (0.35, 0.22, 0.1, 1), (0.056, 0, 0)),
            C("box", (0.006, 0.01, 0.01), (0.25, 0.15, 0.08, 1), (-0.056, 0, 0))]),
        dict(name="Apple", rgb=(0.8, 0.15, 0.15), parts=[
            C("sph", (0.03,), (0.8, 0.1, 0.1, 1)),
            C("cyl", (0.003, 0.02), (0.4, 0.25, 0.1, 1), (0, 0, 0.035)),
            C("box", (0.012, 0.006, 0.001), (0.1, 0.6, 0.1, 1), (0.01, 0, 0.04))]),
    ],
    "paper": [
        dict(name="Crumpled paper", rgb=(0.9, 0.9, 0.88), parts=[
            C("sph", (0.03,), (0.93, 0.93, 0.9, 1)),
            C("sph", (0.02,), (0.82, 0.82, 0.82, 1), (0.02, 0.01, 0.01)),
            C("sph", (0.02,), (0.88, 0.88, 0.85, 1), (-0.02, -0.01, 0.015)),
            C("sph", (0.018,), (0.8, 0.8, 0.8, 1), (0, 0.02, -0.005))]),
        dict(name="Cardboard box", rgb=(0.72, 0.55, 0.35), parts=[
            C("box", (0.04, 0.03, 0.025), (0.72, 0.55, 0.35, 1)),
            C("box", (0.04, 0.008, 0.001), (0.85, 0.75, 0.55, 1), (0, 0, 0.026))]),
    ],
    "mixed": [   # multi-material: needs a secondary sorting line
        dict(name="Juice carton", rgb=(0.95, 0.6, 0.2), mix="paper + plastic cap + foil lining", parts=[
            C("box", (0.03, 0.02, 0.055), (0.95, 0.6, 0.2, 1)),
            C("box", (0.03, 0.008, 0.012), (1, 1, 1, 1), (0, 0, 0.06)),
            C("cyl", (0.008, 0.01), (0.2, 0.4, 0.9, 1), (0.01, 0, 0.078)),
            C("box", (0.0305, 0.0205, 0.006), (0.8, 0.8, 0.85, 1), (0, 0, -0.02))]),
        dict(name="Greasy pizza box", rgb=(0.6, 0.45, 0.3), mix="cardboard + food grease", parts=[
            C("box", (0.05, 0.05, 0.012), (0.75, 0.58, 0.38, 1)),
            C("box", (0.02, 0.02, 0.0005), (0.35, 0.2, 0.1, 1), (-0.01, 0.01, 0.0125)),
            C("box", (0.012, 0.012, 0.002), (0.95, 0.8, 0.2, 1), (0.02, -0.01, 0.014))]),
    ],
}


def _vis(part):
    k, s, c = part["kind"], part["size"], list(part["rgba"])
    if k == "cyl":
        return p.createVisualShape(p.GEOM_CYLINDER, radius=s[0], length=s[1], rgbaColor=c)
    if k == "box":
        return p.createVisualShape(p.GEOM_BOX, halfExtents=list(s), rgbaColor=c)
    return p.createVisualShape(p.GEOM_SPHERE, radius=s[0], rgbaColor=c)


def _col(part):
    k, s = part["kind"], part["size"]
    if k == "cyl":
        return p.createCollisionShape(p.GEOM_CYLINDER, radius=s[0], height=s[1])
    if k == "box":
        return p.createCollisionShape(p.GEOM_BOX, halfExtents=list(s))
    return p.createCollisionShape(p.GEOM_SPHERE, radius=s[0])


def _rest_height(part):
    k, s = part["kind"], part["size"]
    return s[1] / 2 if k == "cyl" else (s[2] if k == "box" else s[0])


def build_item(parts, pos, mass):
    base, links = parts[0], parts[1:]
    n = len(links)
    return p.createMultiBody(
        baseMass=mass, baseCollisionShapeIndex=_col(base),
        baseVisualShapeIndex=_vis(base), basePosition=pos,
        linkMasses=[0.001] * n, linkCollisionShapeIndices=[-1] * n,
        linkVisualShapeIndices=[_vis(x) for x in links],
        linkPositions=[x["off"] for x in links], linkOrientations=[IDENT] * n,
        linkInertialFramePositions=[[0, 0, 0]] * n,
        linkInertialFrameOrientations=[IDENT] * n,
        linkParentIndices=[0] * n, linkJointTypes=[p.JOINT_FIXED] * n,
        linkJointAxis=[[0, 0, 1]] * n)


# ----------------------------------------------------------------------------
# 2. Sensors + AI classifier
# ----------------------------------------------------------------------------
def read_sensors(material, rgb_dom, dirty=False):
    """Noisy readings: [R, G, B, moisture, metal(inductive), weight/300]."""
    s = SENSOR[material]
    rgb = np.clip(np.array(rgb_dom) + np.random.normal(0, 0.08, 3), 0, 1)
    moist = np.clip(s["moist"] + (0.4 if dirty else 0.0) + np.random.normal(0, 0.10), 0, 1)
    ind = np.clip(s["ind"] + np.random.normal(0, 0.08), 0, 1)
    weight = max(8.0, np.random.normal(*s["w"]))
    return np.array([*rgb, moist, ind, weight / 300.0]), weight


class WasteClassifier:
    """k-Nearest-Neighbours on fused sensor features (pure numpy)."""
    W = np.array([1, 1, 1, 1.5, 2.0, 1])

    def __init__(self, k=7, n_per_variant=150):
        X, y = [], []
        for ci, m in enumerate(CLASSES):
            for v in WASTE[m]:
                for _ in range(n_per_variant):
                    dirty = m in CAN_BE_DIRTY and random.random() < 0.15
                    f, _ = read_sensors(m, v["rgb"], dirty)
                    X.append(f * self.W)
                    y.append(ci)
        self.X, self.y, self.k = np.array(X), np.array(y), k

    def predict(self, feats):
        d = np.linalg.norm(self.X - feats * self.W, axis=1)
        idx = np.argsort(d)[: self.k]
        votes = np.bincount(self.y[idx], minlength=len(CLASSES))
        best = int(np.argmax(votes))
        return CLASSES[best], votes[best] / self.k


# ----------------------------------------------------------------------------
# 3. HUD
# ----------------------------------------------------------------------------
class HUD:
    def __init__(self, origin, n, gap=0.05):
        self.o, self.gap, self.ids = origin, gap, [-1] * n

    def set(self, i, text, color=INK, size=1.0):
        if not GUI:
            return
        pos = [self.o[0], self.o[1], self.o[2] - i * self.gap]
        self.ids[i] = p.addUserDebugText(text, pos, textColorRGB=list(color),
                                         textSize=size, replaceItemUniqueId=self.ids[i])

    def clear(self, start=1, end=None):
        for i in range(start, end if end is not None else len(self.ids)):
            self.set(i, " ")


def bin_xy(name):
    a = math.radians(BIN_ANGLE[name])
    return BIN_RADIUS * math.cos(a), BIN_RADIUS * math.sin(a)


def purity_of(name, truths):
    if name == "reject" or not truths:
        return None
    return 100.0 * sum(t == name for t in truths) / len(truths)


def purity_color(pur):
    if pur is None:
        return INK
    return GREEN_INK if pur >= 90 else (AMBER_INK if pur >= 60 else RED_INK)


def level(v, lo, hi, names):
    return names[0] if v < lo else (names[1] if v < hi else names[2])


def explain(feats, weight_g):
    """Plain-language summary of what the sensors said (shown on the HUD)."""
    return (f"metal={level(feats[4], 0.2, 0.65, ('none', 'weak', 'strong'))}, "
            f"moisture={level(feats[3], 0.15, 0.6, ('dry', 'damp', 'wet'))}, "
            f"weight={level(weight_g, 50, 100, ('light', 'medium', 'heavy'))}")


# ---------------- camera: manual 360-degree view ----------------
def set_camera(dist, yaw, pitch, target):
    if GUI:
        p.resetDebugVisualizerCamera(dist, yaw, pitch, list(target))


def view_preset(name):
    """Jump the camera to a useful viewpoint (you can still rotate by hand after)."""
    if name == "overview":
        set_camera(2.3, 0, -40, [0.0, -0.05, 0.10])
    elif name == "belt":
        set_camera(1.1, 20, -35, [0.05, BELT_Y, 0.08])
    elif name == "bins":
        set_camera(2.0, 0, -58, [0.0, 0.20, 0.15])
    elif name == "top":
        set_camera(2.5, 0, -89, [0.0, 0.0, 0.0])
    elif name in BIN_ORDER:                      # look at one bin from the robot side
        a = math.radians(BIN_ANGLE[name])
        bx, by = bin_xy(name)
        yaw = math.degrees(math.atan2(-math.cos(a), math.sin(a)))
        set_camera(0.95, yaw, -42, [bx, by, 0.12])


PRESET_KEYS = (("1", "overview"), ("2", "belt"), ("3", "bins"),
               ("4", "mixed"), ("5", "reject"), ("6", "top"))


def camera_update():
    """Manual view: mouse drag / arrow keys rotate. Keys 1-6 jump to presets."""
    keys = p.getKeyboardEvents()
    down = lambda k: keys.get(k, 0) & p.KEY_IS_DOWN
    for key, name in PRESET_KEYS:
        if keys.get(ord(key), 0) & p.KEY_WAS_TRIGGERED:
            view_preset(name)
    dyaw = (1.5 if down(p.B3G_RIGHT_ARROW) else 0) - (1.5 if down(p.B3G_LEFT_ARROW) else 0)
    dpit = (1.0 if down(p.B3G_UP_ARROW) else 0) - (1.0 if down(p.B3G_DOWN_ARROW) else 0)
    if dyaw or dpit:
        c = p.getDebugVisualizerCamera()
        yaw, pitch, dist, target = c[8], c[9], c[10], c[11]
        p.resetDebugVisualizerCamera(dist, yaw + dyaw, max(-89, min(-5, pitch + dpit)), target)


# ---------------- separate output window (Tkinter) ----------------
try:
    import tkinter as tk
except Exception:          # tkinter not installed -> console only
    tk = None


def _hex(c):
    return "#%02x%02x%02x" % tuple(int(255 * x) for x in c)


class OutputWindow:
    BG, MIXBG = "#f4f6f8", "#f3eafc"
    FIELDS = [("item", "Item"), ("sensors", "Readings"), ("weight", "Weight"),
              ("decision", "AI decision"), ("why", "Reasoning"), ("action", "Sent to"),
              ("result", "Result")]

    def __init__(self):
        self.ok = False
        if not GUI or ARGS.no_window or tk is None:
            return
        try:
            self.root = r = tk.Tk()
        except Exception as e:                      # no display / no Tk
            _print("[info] output window unavailable:", e)
            return
        bg, mb = self.BG, self.MIXBG
        bold, norm = ("Helvetica", 10, "bold"), ("Helvetica", 10)
        r.title("EcoSort - Live Output")
        r.geometry("1080x620+10+10")
        r.minsize(860, 500)
        r.configure(bg=bg)
        r.protocol("WM_DELETE_WINDOW", self._close)
        tk.Label(r, text="EcoSort - Live Output", font=("Helvetica", 14, "bold"),
                 fg="white", bg="#12356b", pady=4).pack(fill="x")

        # status bar + camera buttons
        bar = tk.Frame(r, bg="#dde6f3")
        bar.pack(fill="x")
        self.status_lbl = tk.Label(bar, text="Starting...", font=("Helvetica", 10, "bold"),
                                   bg="#dde6f3", fg=_hex(BLUE_INK), anchor="w", padx=10, pady=4)
        self.status_lbl.pack(side="left", fill="x", expand=True)
        for label, key in (("Top", "top"), ("Unsure bin", "reject"), ("Mixed bin", "mixed"),
                           ("All bins", "bins"), ("Belt", "belt"), ("Overview", "overview")):
            tk.Button(bar, text=label, font=("Helvetica", 9),
                      command=lambda k=key: view_preset(k)).pack(side="right", padx=2, pady=3)
        tk.Label(bar, text="Camera:", font=("Helvetica", 9), bg="#dde6f3").pack(side="right", padx=4)

        body = tk.Frame(r, bg=bg)
        body.pack(fill="both", expand=True, padx=8, pady=6)
        left = tk.Frame(body, bg=bg)
        left.pack(side="left", fill="y", padx=(0, 8))
        right = tk.Frame(body, bg=bg)
        right.pack(side="left", fill="both", expand=True)

        # --- left: current item card, mixed panel, totals
        card = tk.LabelFrame(left, text=" Current item ", font=bold, bg=bg, padx=10, pady=6)
        card.pack(fill="x")
        self.card_lbl = {}
        for i, (k, title) in enumerate(self.FIELDS):
            tk.Label(card, text=title + ":", font=bold, bg=bg, anchor="w",
                     width=10).grid(row=i, column=0, sticky="nw", pady=2)
            lab = tk.Label(card, text="-", font=norm, bg=bg, anchor="w", justify="left",
                           wraplength=320, fg=_hex(INK))
            lab.grid(row=i, column=1, sticky="w", pady=2)
            self.card_lbl[k] = lab

        mf = tk.LabelFrame(left, text=" Mixed bin (live) ", font=bold,
                           fg=_hex(CLASS_INK["mixed"]), bg=mb, padx=10, pady=6)
        mf.pack(fill="x", pady=8)
        self.mixed_lbl = tk.Label(mf, text="Empty. Waiting for multi-material items.",
                                  font=norm, bg=mb, anchor="w", justify="left", wraplength=450,
                                  fg=_hex(INK))
        self.mixed_lbl.pack(fill="x")

        self.totals_lbl = tk.Label(left, text="Sorted: 0", font=("Helvetica", 10, "bold"),
                                   fg=_hex(BLUE_INK), bg=bg, anchor="w", justify="left",
                                   wraplength=480)
        self.totals_lbl.pack(fill="x", pady=4)

        # --- right: bin table + log
        tb = tk.LabelFrame(right, text=" Bins (live) ", font=bold, bg=bg, padx=10, pady=6)
        tb.pack(fill="x")
        heads = ["Bin", "In bin", "Weight", "Purity", "Contaminants", "Collected"]
        widths = [8, 7, 8, 7, 18, 12]
        for c, (h, w) in enumerate(zip(heads, widths)):
            tk.Label(tb, text=h, font=bold, width=w, anchor="w", bg=bg).grid(row=0, column=c, sticky="w")
        self.rows = {}
        for ri, n in enumerate(BIN_ORDER, start=1):
            rb = mb if n == "mixed" else bg
            labs = []
            for c, w in enumerate(widths):
                l = tk.Label(tb, text=BIN_TITLE[n] if c == 0 else "-", width=w, anchor="w", bg=rb,
                             font=("Helvetica", 10, "bold" if c == 0 else "normal"),
                             fg=_hex(CLASS_INK[n]) if c == 0 else _hex(INK))
                l.grid(row=ri, column=c, sticky="we", pady=1)
                labs.append(l)
            self.rows[n] = labs

        lf = tk.LabelFrame(right, text=" Log and final report ", font=bold, bg=bg, padx=6, pady=6)
        lf.pack(fill="both", expand=True, pady=(8, 0))
        self.text = tk.Text(lf, height=12, font=("Courier", 9), wrap="none", bg="white",
                            state="disabled")
        sb = tk.Scrollbar(lf, command=self.text.yview)
        self.text.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.text.pack(side="left", fill="both", expand=True)
        for tag, col, fnt in (("ok", GREEN_INK, None), ("bad", RED_INK, None),
                              ("warn", AMBER_INK, None),
                              ("head", BLUE_INK, ("Courier", 9, "bold"))):
            self.text.tag_configure(tag, foreground=_hex(col), **({"font": fnt} if fnt else {}))
        self.ok = True
        self.update()

    def _close(self):
        self.ok = False
        try:
            self.root.destroy()
        except Exception:
            pass

    def update(self):
        if self.ok:
            try:
                self.root.update()
            except Exception:
                self.ok = False

    def status(self, text, color=BLUE_INK):
        if self.ok:
            self.status_lbl.config(text=text, fg=_hex(color))
            self.update()

    def card_reset(self):
        for lab in getattr(self, "card_lbl", {}).values():
            lab.config(text="-", fg=_hex(INK))

    def card(self, **kw):
        if not self.ok:
            return
        for k, v in kw.items():
            col = INK
            if isinstance(v, tuple):
                v, col = v
            self.card_lbl[k].config(text=v, fg=_hex(col))
        self.update()

    def totals(self, text):
        if self.ok:
            self.totals_lbl.config(text=text)

    def mixed(self, summary, lines):
        if self.ok:
            self.mixed_lbl.config(text=summary + ("\n" + "\n".join(lines) if lines else ""))

    def bin_row(self, name, vals, color):
        if not self.ok:
            return
        labs = self.rows[name]
        for l, v in zip(labs[1:], vals):
            l.config(text=v)
        labs[3].config(fg=_hex(color))
        labs[4].config(fg=_hex(color))

    def log(self, text, tag=None):
        if not self.ok:
            return
        if tag is None:
            t = text.strip()
            if t.startswith("--- Item") or t.startswith("====") or "REPORT" in t:
                tag = "head"
            elif "CORRECT" in t:
                tag = "ok"
            elif "WRONG" in t or "CONTAMINATED" in t:
                tag = "bad"
            elif "[warn]" in t or "[truck]" in t or "HUMAN" in t:
                tag = "warn"
        self.text.config(state="normal")
        self.text.insert("end", text + "\n", tag)
        self.text.see("end")
        self.text.config(state="disabled")


_print = print
OUT = OutputWindow()


def print(*args, **kw):             # every print also goes to the output window
    _print(*args, **kw)
    OUT.log(" ".join(str(a) for a in args))




# ----------------------------------------------------------------------------
# 4. The robotic work-cell
# ----------------------------------------------------------------------------
class Cell:
    LL = [-2.96, -2.09, -2.96, -2.09, -2.96, -2.09, -3.05]
    UL = [2.96, 2.09, 2.96, 2.09, 2.96, 2.09, 3.05]
    JR = [5.92, 4.18, 5.92, 4.18, 5.92, 4.18, 6.1]
    RP = [0, 0, 0, 0.5 * math.pi, 0, -math.pi * 0.5 * 0.66, 0]

    def __init__(self):
        p.connect(p.GUI if GUI else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(DT)
        if GUI:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
            view_preset("overview")
        plane = p.loadURDF("plane.urdf")
        p.changeVisualShape(plane, -1, textureUniqueId=-1, rgbaColor=[0.95, 0.95, 0.92, 1])
        self.robot = p.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0], useFixedBase=True)
        for j in range(7):
            p.resetJointState(self.robot, j, self.RP[j])
        self.energy = 0.0
        self.item, self.grasp, self.beam, self.label = None, None, -1, -1
        self.belt_on = False
        self.stripes, self.stripe_x = [], []
        self._build_belt()
        self._build_gate()
        self.bins = {n: self._build_bin(n) for n in BIN_ORDER}
        for n in BIN_ORDER:
            self.refresh_bin(n)
        self.hud = HUD([-0.62, BELT_Y, 0.52], 3, 0.07)
        self.stats_txt = -1
        self.hud.set(0, "Sensor gate", BLUE_INK, 1.2)
        self._build_info()

    # ---- scene building --------------------------------------------------------
    def _box(self, he, pos, rgba, collide=True, orn=IDENT):
        vs = p.createVisualShape(p.GEOM_BOX, halfExtents=he, rgbaColor=list(rgba))
        cs = p.createCollisionShape(p.GEOM_BOX, halfExtents=he) if collide else -1
        return p.createMultiBody(0, cs, vs, pos, orn)

    def _build_info(self):
        if GUI:
            p.addUserDebugText("Drag: rotate  |  Wheel: zoom  |  Keys 1-6: views",
                               [-0.45, -0.88, 0.04], list(BLUE_INK), textSize=0.9)

    def _build_belt(self):
        cx, hx = (BELT_X0 + BELT_X1) / 2, (BELT_X1 - BELT_X0) / 2
        self._box([hx, 0.07, BELT_TOP / 2], [cx, BELT_Y, BELT_TOP / 2], [0.15, 0.15, 0.17, 1])
        for sy in (-0.075, 0.075):
            self._box([hx, 0.008, 0.015], [cx, BELT_Y + sy, 0.02], [0.5, 0.5, 0.55, 1])
        n = 14
        for i in range(n):
            x = BELT_X0 + i * (BELT_X1 - BELT_X0) / n
            self.stripes.append(self._box([0.008, 0.065, 0.0008], [x, BELT_Y, BELT_TOP + 0.0009],
                                          [0.9, 0.8, 0.1, 1], collide=False))
            self.stripe_x.append(x)
        if GUI:
            p.addUserDebugText("Conveyor", [-0.1, BELT_Y - 0.12, 0.04], list(INK), textSize=1.0)

    def _build_gate(self):
        for sy in (-0.10, 0.10):
            self._box([0.01, 0.01, 0.12], [GATE_X, BELT_Y + sy, 0.12], [0.3, 0.3, 0.35, 1])
        self._box([0.012, 0.11, 0.012], [GATE_X, BELT_Y, 0.25], [0.3, 0.3, 0.35, 1])
        cam = p.createVisualShape(p.GEOM_SPHERE, radius=0.022, rgbaColor=[0.05, 0.05, 0.1, 1])
        p.createMultiBody(0, -1, cam, [GATE_X, BELT_Y, 0.22])
        lens = p.createVisualShape(p.GEOM_SPHERE, radius=0.01, rgbaColor=[0.2, 0.6, 1, 1])
        p.createMultiBody(0, -1, lens, [GATE_X, BELT_Y, 0.20])
        self._box([0.015, 0.025, 0.012], [GATE_X, BELT_Y + 0.06, 0.25], [1, 0.5, 0.1, 1], False)
        self._box([0.015, 0.025, 0.012], [GATE_X, BELT_Y - 0.06, 0.25], [0.2, 0.9, 0.4, 1], False)
        if GUI:
            p.addUserDebugText("Camera + sensors", [GATE_X, BELT_Y, 0.29], list(BLUE_INK), textSize=0.9)

    def _build_bin(self, name):
        a = math.radians(BIN_ANGLE[name])
        cx, cy = bin_xy(name)
        rad, tan = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        rgb = CLASS_RGB[name]
        col, dark = list(rgb) + [1], [c * 0.45 for c in rgb] + [1]
        t, hw, inner = 0.012, BIN_WALL_H / 2, BIN_HALF
        # floor + 4 walls + white rim (rim makes the bin outline easy to see)
        mat = [0.55 + 0.45 * c for c in rgb] + [1]            # coloured floor mat under the bin
        self._box([inner + 0.06, inner + 0.06, 0.0015], [cx, cy, 0.0015], mat, collide=False)
        self._box([inner + t, inner + t, 0.01], [cx, cy, 0.01], dark)
        for sx, sy, he in ((0, 1, [inner + t, t, hw]), (0, -1, [inner + t, t, hw]),
                           (1, 0, [t, inner + t, hw]), (-1, 0, [t, inner + t, hw])):
            self._box(he, [cx + sx * (inner + t), cy + sy * (inner + t), hw], col)
            rim = [he[0] + 0.004, he[1] + 0.004, 0.004]
            self._box(rim, [cx + sx * (inner + t), cy + sy * (inner + t), BIN_WALL_H + 0.004],
                      [0.95, 0.95, 0.95, 1], collide=False)
        # signboard behind the bin (away from the robot so the arm never hits it)
        bk = np.array([cx, cy]) + rad * (inner + 0.09)
        self._box([0.008, 0.008, 0.11], [bk[0], bk[1], 0.11], [0.3, 0.3, 0.33, 1], collide=False)
        self._box([0.075, 0.006, 0.03], [bk[0], bk[1], 0.25], col, collide=False,
                  orn=p.getQuaternionFromEuler([0, 0, a + math.pi / 2]))
        if name in ("mixed", "reject"):            # tall beacon so these bins stand out
            bc = bk - tan * 0.10
            self._box([0.008, 0.008, 0.20], [bc[0], bc[1], 0.20], [0.3, 0.3, 0.33, 1], collide=False)
            ball = p.createVisualShape(p.GEOM_SPHERE, radius=0.05, rgbaColor=col)
            p.createMultiBody(0, -1, ball, [bc[0], bc[1], 0.45])
        if name != "reject":                       # sample item on top = pictogram
            build_item(WASTE[name][0]["parts"], [bk[0], bk[1], 0.33], 0)
        # fill gauge (segments are recoloured by refresh_bin)
        g = bk + tan * 0.10
        segs = [self._box([0.012, 0.012, 0.015], [g[0], g[1], 0.03 + i * 0.036],
                          [0.22, 0.22, 0.22, 1], collide=False) for i in range(CAP)]
        tpos = [[bk[0], bk[1], z] for z in (0.74, 0.68, 0.62, 0.56)]
        b = dict(name=name, segs=segs, tpos=tpos, txt=[-1] * 4, contents=[], hist=[],
                 batches=[], wts=[], wt_total=0.0, wt_collected=0.0, items=[])
        if GUI:
            self._txt(b, 0, BIN_TITLE[name], CLASS_INK[name], 1.6 if name in ("mixed", "reject") else 1.3)
            self._txt(b, 1, BIN_NOTE[name], INK, 0.85)
        return b

    def _txt(self, b, i, text, color, size=0.9):
        if GUI:
            b["txt"][i] = p.addUserDebugText(text, b["tpos"][i], list(color), textSize=size,
                                             replaceItemUniqueId=b["txt"][i])

    # ---- bin bookkeeping ---------------------------------------------------------
    def refresh_bin(self, name):
        b = self.bins[name]
        truths = [t for _, t in b["contents"]]
        if GUI:
            for i, seg in enumerate(b["segs"]):
                rgb = CLASS_RGB[truths[i]] if i < len(truths) else (0.22, 0.22, 0.22)
                p.changeVisualShape(seg, -1, rgbaColor=list(rgb) + [1])
        pur = purity_of(name, truths)
        wt = sum(b["wts"])
        self._txt(b, 2, f"{len(truths)}/{CAP} items | {wt:.0f} g", INK, 1.0)
        bad = Counter(t for t in truths if t != name) if name != "reject" else Counter()
        if name == "reject":
            line, lc = ("waiting for human check" if truths else " "), RED_INK
            ptxt, ctxt = "-", ("waiting for check" if truths else "-")
        elif not truths:
            line, lc, ptxt, ctxt = " ", INK, "-", "-"
        elif bad:
            ctxt = ", ".join(f"{k} x{v}" for k, v in bad.items())
            line, lc, ptxt = f"{pur:.0f}% pure ({ctxt})", purity_color(pur), f"{pur:.0f}%"
        else:
            line, lc, ptxt, ctxt = "100% pure", GREEN_INK, "100%", "clean"
        self._txt(b, 3, line, lc, 0.9)
        OUT.bin_row(name, [f"{len(truths)}/{CAP}", f"{wt:.0f} g", ptxt, ctxt,
                           f"{len(b['batches'])} / {b['wt_collected']:.0f} g"], lc)
        if name == "mixed":
            lines = []
            for nm, w, tr, mx in b["items"]:
                lines.append(f"- {nm}: {w:.0f} g" + (f" ({mx})" if tr == "mixed" else f" [misplaced: is {tr}]"))
            summ = (f"{len(truths)}/{CAP} items, {wt:.0f} g now. Goes to secondary sorting. "
                    f"Collected so far: {len(b['batches'])} batch(es), {b['wt_collected']:.0f} g")
            OUT.mixed(summ, lines)

    def register(self, name, truth, placed, weight_g=0.0, item_name="item", mix=""):
        """Record an item that has just been dropped into a bin."""
        b = self.bins[name]
        if not placed:
            print("  [warn] item bounced out of the bin and was removed")
            p.removeBody(self.item)
            return False
        b["contents"].append((self.item, truth))
        b["hist"].append(truth)
        b["wts"].append(weight_g)
        b["wt_total"] += weight_g
        b["items"].append((item_name, weight_g, truth, mix))
        self.refresh_bin(name)
        if len(b["contents"]) >= CAP:
            self.collect(name)
        return True

    def collect(self, name):
        b = self.bins[name]
        truths = [t for _, t in b["contents"]]
        wt = sum(b["wts"])
        pur = purity_of(name, truths)
        b["batches"].append((len(truths), pur, wt))
        b["wt_collected"] += wt
        msg = f"purity {pur:.0f}%" if pur is not None else "needs human sorting"
        print(f"  [truck] {BIN_TITLE[name]} bin full: collected {len(truths)} items, "
              f"{wt:.0f} g ({msg})")
        OUT.status(f"{BIN_TITLE[name]} bin full: collected {len(truths)} items, {wt:.0f} g", AMBER_INK)
        self._txt(b, 2, f"Full: {wt:.0f} g collected ({msg})", AMBER_INK, 1.0)
        self.step(90)
        for body, _ in b["contents"]:
            p.removeBody(body)
        b["contents"].clear()
        b["wts"].clear()
        b["items"].clear()
        self.refresh_bin(name)

    # ---- simulation stepping --------------------------------------------------------
    def step(self, n=1):
        for _ in range(n):
            if self.belt_on:
                span = BELT_X1 - BELT_X0
                for i, sid in enumerate(self.stripes):
                    self.stripe_x[i] = BELT_X0 + (self.stripe_x[i] - BELT_X0 + BELT_SPEED * DT) % span
                    p.resetBasePositionAndOrientation(
                        sid, [self.stripe_x[i], BELT_Y, BELT_TOP + 0.0009], IDENT)
            p.stepSimulation()
            for j in range(7):
                s = p.getJointState(self.robot, j)
                self.energy += abs(s[3] * s[1]) * DT
            if GUI:
                if self.grasp is not None:
                    ee = p.getLinkState(self.robot, EE)[0]
                    ip = p.getBasePositionAndOrientation(self.item)[0]
                    self.beam = p.addUserDebugLine(ee, ip, [0, 1, 1], 3,
                                                   replaceItemUniqueId=self.beam)
                camera_update()
                self._tick = getattr(self, '_tick', 0) + 1
                if self._tick % 4 == 0:
                    OUT.update()
                time.sleep(DT / ARGS.speed)

    def ride_belt(self, x_target, max_steps=3000):
        self.belt_on = True
        for _ in range(max_steps):
            pos = p.getBasePositionAndOrientation(self.item)[0]
            if pos[0] >= x_target:
                break
            vz = p.getBaseVelocity(self.item)[0][2]
            p.resetBaseVelocity(self.item, [BELT_SPEED, 0, vz], [0, 0, 0])
            self.step()
        self.belt_on = False
        p.resetBaseVelocity(self.item, [0, 0, 0], [0, 0, 0])
        self.step(20)

    # ---- robot motion -------------------------------------------------------------
    def ee_pos(self):
        return np.array(p.getLinkState(self.robot, EE)[0])

    def move_to(self, pos, max_steps=500, tol=0.02):
        for _ in range(max_steps):
            q = p.calculateInverseKinematics(
                self.robot, EE, pos, DOWN, lowerLimits=self.LL, upperLimits=self.UL,
                jointRanges=self.JR, restPoses=self.RP, maxNumIterations=100)
            for j in range(7):
                p.setJointMotorControl2(self.robot, j, p.POSITION_CONTROL, q[j],
                                        force=300, maxVelocity=1.8)
            self.step()
            if np.linalg.norm(self.ee_pos() - np.array(pos)) < tol:
                return True
        return False

    def suction_on(self):
        ee = p.getLinkState(self.robot, EE)
        op, oo = p.getBasePositionAndOrientation(self.item)
        ip, io = p.invertTransform(ee[0], ee[1])
        rp, ro = p.multiplyTransforms(ip, io, op, oo)
        self.grasp = p.createConstraint(self.robot, EE, self.item, -1, p.JOINT_FIXED,
                                        [0, 0, 0], rp, [0, 0, 0], ro)

    def suction_off(self):
        if self.grasp is not None:
            p.removeConstraint(self.grasp)
            self.grasp = None
            if GUI and self.beam != -1:
                p.removeUserDebugItem(self.beam)
                self.beam = -1

    def pick_and_place(self, target):
        ix, iy, iz = p.getBasePositionAndOrientation(self.item)[0]
        self.move_to([ix, iy, 0.32])
        self.move_to([ix, iy, iz + 0.075])
        self.suction_on()
        self.step(10)
        self.move_to([ix, iy, 0.45])
        bx, by = bin_xy(target)
        OUT.status(f"Arm moving item to the {BIN_TITLE[target]} bin", CLASS_INK[target])
        self.move_to([0.8 * bx, 0.8 * by, 0.50])
        reached = self.move_to([bx, by, 0.40], max_steps=700, tol=0.02)
        err = np.linalg.norm(self.ee_pos()[:2] - np.array([bx, by]))
        if not reached and err > 0.05:
            print(f"  [warn] arm could not reach the {target} bin (off by {err:.2f} m), assisted drop")
            self.suction_off()
            p.resetBasePositionAndOrientation(self.item, [bx, by, 0.30], IDENT)
        else:
            self.suction_off()
        self.step(120)
        self.move_to([0.30, -0.10, 0.50])

    def item_in_bin(self, target):
        pos = p.getBasePositionAndOrientation(self.item)[0]
        bx, by = bin_xy(target)
        return abs(pos[0] - bx) < BIN_HALF and abs(pos[1] - by) < BIN_HALF and pos[2] < 0.25

    # ---- item lifecycle -----------------------------------------------------------
    def spawn(self, variant):
        parts = variant["parts"]
        z = BELT_TOP + _rest_height(parts[0]) + 0.003
        self.item = build_item(parts, [SPAWN_X, BELT_Y, z], mass=0.08)
        for link in range(-1, p.getNumJoints(self.robot)):
            p.setCollisionFilterPair(self.robot, self.item, link, -1, 0)
        self.label = -1
        if GUI:
            self.label = p.addUserDebugText(variant["name"], [0, 0, 0.11],
                                            list(INK), textSize=1.0,
                                            parentObjectUniqueId=self.item, parentLinkIndex=-1)
        self.step(30)

    def relabel(self, text, color):
        if GUI:
            self.label = p.addUserDebugText(text, [0, 0, 0.11], list(color), textSize=1.1,
                                            parentObjectUniqueId=self.item, parentLinkIndex=-1,
                                            replaceItemUniqueId=self.label)

    def drop_label(self):
        if GUI and self.label != -1:
            p.removeUserDebugItem(self.label)
            self.label = -1

    def laser_scan(self, color):
        if not GUI:
            return
        ip = p.getBasePositionAndOrientation(self.item)[0]
        ln = p.addUserDebugLine([GATE_X, BELT_Y, 0.20], ip, list(color), 3)
        self.step(40)
        p.removeUserDebugItem(ln)

    def show_stats(self, text):
        OUT.totals(text)


# ----------------------------------------------------------------------------
# 5. Main
# ----------------------------------------------------------------------------
def main():
    _print(__doc__.split("Run:")[0])
    cell = Cell()
    clf = WasteClassifier()
    rows = []
    confusion = defaultdict(Counter)            # confusion[truth][bin]
    kg = co2 = 0.0
    misplaced = 0
    total_g = wrong_g = unsure_g = 0.0
    weight_by_truth = Counter()
    cell.show_stats("Sorted: 0 | Weight: 0 g | Misplaced: 0 | CO2e saved: 0 g")

    for i in range(ARGS.items):
        truth = random.choices(CLASSES, weights=[.2, .22, .2, .2, .18])[0]
        variant = random.choice(WASTE[truth])
        dirty = truth in CAN_BE_DIRTY and random.random() < 0.15
        name = variant["name"] + (" (dirty)" if dirty else "")
        print(f"\n--- Item {i+1}/{ARGS.items}: {name} ---")

        OUT.card_reset()
        OUT.status(f"Item {i+1}/{ARGS.items}: {name} on the conveyor")
        cell.spawn(variant)
        cell.ride_belt(GATE_X)

        feats, weight_g = read_sensors(truth, variant["rgb"], dirty)
        OUT.status(f"Item {i+1}/{ARGS.items}: scanning and weighing")
        cell.laser_scan((1, 0.2, 0.2))
        cell.hud.set(1, f"Item: {name}", INK, 1.1)
        OUT.card(item=name, weight=f"{weight_g:.0f} g",
                 sensors=f"RGB {feats[0]:.2f}/{feats[1]:.2f}/{feats[2]:.2f}, "
                         f"moisture {feats[3]:.2f}, metal {feats[4]:.2f}")
        print(f"  sensors  RGB=({feats[0]:.2f},{feats[1]:.2f},{feats[2]:.2f}) "
              f"moisture={feats[3]:.2f} metal={feats[4]:.2f} weight={weight_g:.0f}g")
        total_g += weight_g
        weight_by_truth[truth] += weight_g
        print(f"  weighed  {weight_g:.0f} g  |  total waste so far: {total_g:.0f} g "
              f"({total_g/1000:.2f} kg)")

        pred, conf = clf.predict(feats)
        target = pred if conf >= 0.6 else "reject"
        col = CLASS_INK[target]
        cell.hud.set(2, f"AI: {pred} ({conf:.0%})", col, 1.2)
        OUT.card(decision=(f"{pred.title()} ({conf:.0%} confident)", col),
                 why=explain(feats, weight_g),
                 action=(f"{BIN_TITLE[target].title()} bin ({BIN_NOTE[target]})", col))
        OUT.status(f"AI: {pred} ({conf:.0%}), sending to the {BIN_TITLE[target].title()} bin", col)
        cell.relabel(f"{BIN_TITLE[target].title()} {conf:.0%}", col)
        cell.laser_scan((0.2, 1, 0.3))
        print(f"  AI says  {pred} ({conf:.0%}) -> {BIN_TITLE[target]} bin"
              f"{'  [low confidence, human check]' if target == 'reject' else ''}")

        OUT.status("Moving item to the pick station", INK)
        cell.ride_belt(PICK_X)
        cell.pick_and_place(target)
        placed = cell.item_in_bin(target)
        cell.drop_label()

        correct = (target == truth)
        wrong_bin = (target != truth and target != "reject")
        if placed and correct:
            kg += weight_g / 1000
            co2 += CO2_FACTOR[truth] * weight_g / 1000
        if placed and wrong_bin:
            misplaced += 1
            wrong_g += weight_g
        if placed and target == "reject":
            unsure_g += weight_g
        if placed:
            confusion[truth][target] += 1
        rows.append([i + 1, name, truth, pred, f"{conf:.2f}", target, int(correct),
                     int(placed), f"{weight_g:.0f}"])
        cell.register(target, truth, placed, weight_g, name, variant.get("mix", ""))
        cell.show_stats(f"Sorted: {len(rows)} | Weight: {total_g/1000:.2f} kg | "
                        f"Misplaced: {misplaced} | CO2e saved: {co2*1000:.0f} g")
        verdict = ("CORRECT" if correct else
                   "HUMAN CHECK (low confidence)" if target == "reject" else
                   f"WRONG BIN: was {truth}, contaminates {BIN_TITLE[target].title()}")
        vcol = GREEN_INK if correct else (AMBER_INK if target == "reject" else RED_INK)
        OUT.card(result=(verdict, vcol))
        print(f"  result   {verdict}")
        cell.step(60)
        cell.hud.clear(1)

    # ---- report ---------------------------------------------------------------
    total = len(rows)
    n_ok = sum(r[6] for r in rows)
    print("\n" + "=" * 72)
    print("                         ECOSORT REPORT")
    print("=" * 72)
    print(f"{'Bin':9s}{'Total':>6s}{'Pure':>6s}{'Purity':>8s}  {'Contaminants':22s}{'Batches'}")
    for n in BIN_ORDER:
        h = cell.bins[n]["hist"]
        pur = purity_of(n, h)
        bad = Counter(t for t in h if t != n) if n != "reject" else Counter()
        ptxt = f"{pur:.0f}%" if pur is not None else "-"
        okn = sum(t == n for t in h) if n != "reject" else 0
        btxt = ", ".join(f"{c} items/{w:.0f}g/{(f'{q:.0f}%' if q is not None else '-')}"
                         for c, q, w in cell.bins[n]["batches"]) or "-"
        print(f"{BIN_TITLE[n]:9s}{len(h):6d}{okn:6d}{ptxt:>8s}  "
              f"{(', '.join(f'{k} x{v}' for k, v in bad.items()) or '-'):22s}{btxt}")
    print("\nConfusion matrix (rows = true material, columns = bin it went to)")
    print(f"{'':9s}" + "".join(f"{BIN_TITLE[n][:7]:>8s}" for n in BIN_ORDER))
    for m in CLASSES:
        print(f"{m:9s}" + "".join(f"{confusion[m][n]:8d}" for n in BIN_ORDER))
    print("\nWEIGHT REPORT (load-cell readings)")
    tot_bins = sum(cell.bins[n]["wt_total"] for n in BIN_ORDER) or 1.0
    print(f"{'Bin':9s}{'Items':>6s}{'Weight g':>10s}{'Share':>8s}{'Collected g':>13s}{'In bin now g':>14s}")
    for n in BIN_ORDER:
        b = cell.bins[n]
        print(f"{BIN_TITLE[n]:9s}{len(b['hist']):6d}{b['wt_total']:10.0f}"
              f"{100*b['wt_total']/tot_bins:7.0f}%{b['wt_collected']:13.0f}{sum(b['wts']):14.0f}")
    print("Weight by true material (g): " +
          ", ".join(f"{m} {weight_by_truth[m]:.0f}" for m in CLASSES))
    print(f"TOTAL waste weighed     : {total_g:.0f} g ({total_g/1000:.2f} kg)")
    print(f"  recovered (right bin) : {kg*1000:.0f} g")
    print(f"  in wrong bin          : {wrong_g:.0f} g")
    print(f"  sent to human check   : {unsure_g:.0f} g")
    print("-" * 72)
    print(f"Items processed         : {total}")
    print(f"Correctly sorted        : {n_ok}/{total} ({100*n_ok/total:.0f}%)")
    print(f"Wrong bin (contaminated): {misplaced}")
    print(f"Sent to human check     : {sum(1 for r in rows if r[5] == 'reject')}")
    print(f"Material recovered      : {kg*1000:.0f} g")
    print(f"CO2e avoided (approx.)  : {co2*1000:.0f} g")
    print(f"Arm energy              : {cell.energy:.1f} J ({cell.energy/total:.1f} J/item)")

    with open("ecosort_log.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "item", "truth", "ai_pred", "confidence", "bin",
                    "correct", "landed_in_bin", "weight_g"])
        w.writerows(rows)
    print("Log saved to ecosort_log.csv")

    if GUI:
        OUT.status("Done. Drag to rotate the 3D view, keys 1-6 for camera views.", GREEN_INK)
        print("\nDone. Close the PyBullet window to exit.")
        while p.isConnected():
            time.sleep(0.05)
            OUT.update()
    else:
        p.disconnect()


if __name__ == "__main__":
    main()