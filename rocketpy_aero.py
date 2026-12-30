
import math
import subprocess
import sys
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FINISH = {"rough": 500e-6, "unfinished": 150e-6, "normal": 60e-6,
          "smooth": 20e-6, "optimum": 2e-6}

NOSE_KINDS = {
    "conical": ("conical", 0.0), "ogive": ("ogive", 1.0), "tangent": ("ogive", 1.0),
    "tangentogive": ("ogive", 1.0), "elliptical": ("ellipsoid", 0.0),
    "vonkarman": ("haack", 0.0), "lvhaack": ("haack", 1 / 3),
    "parabolic": ("parabolic", 1.0), "powerseries": ("power", None),
}


GAMMA = 1.4
SOUND_SPEED, KINEMATIC_VISCOSITY = 340.3, 1.461e-5  # ISA, poziom morza
STRIPS = 48

_ELLIPSOID = ([1.2, 1.25, 1.3, 1.4, 1.6, 2.0, 2.4],
              [0.110, 0.128, 0.140, 0.148, 0.152, 0.159, 0.162])
_X14 = ([1.2, 1.3, 1.4, 1.6, 1.8, 2.2, 2.6, 3.0, 3.6],
        [0.140, 0.156, 0.169, 0.192, 0.206, 0.227, 0.241, 0.249, 0.252])
_X12 = ([0.925, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3, 1.7, 2.0],
        [0, 0.014, 0.050, 0.060, 0.059, 0.081, 0.084, 0.085, 0.078])
_X34 = ([0.8, 0.9, 1.0, 1.06, 1.2, 1.4, 1.6, 2.0, 2.8, 3.4],
        [0, 0.015, 0.078, 0.121, 0.110, 0.098, 0.090, 0.084, 0.078, 0.074])
_VON_KARMAN = ([0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.4, 1.6, 2.0, 3.0],
               [0, 0.010, 0.027, 0.055, 0.070, 0.081, 0.095, 0.097, 0.091, 0.083])
_LV_HAACK = ([0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.4, 1.6, 2.0],
             [0, 0.010, 0.024, 0.066, 0.084, 0.100, 0.114, 0.117, 0.113])
_PARABOLIC = ([0.95, 0.975, 1.0, 1.05, 1.1, 1.2, 1.4, 1.7],
              [0, 0.016, 0.041, 0.092, 0.109, 0.119, 0.113, 0.108])
_PARABOLIC12 = ([0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.3, 1.5, 1.8],
                [0, 0.016, 0.042, 0.100, 0.126, 0.125, 0.100, 0.090, 0.088])
_PARABOLIC34 = ([0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.4, 1.7],
                [0, 0.023, 0.073, 0.098, 0.107, 0.106, 0.089, 0.082])
_BUTTON = ([0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0, 1.6, 2.0, 2.8, 100.0],
           [1.2, 1.22, 1.25, 1.3, 1.4, 1.5, 1.6, 2.1, 1.5, 1.45, 1.33, 1.33])


def stagnation_cd(mach):
    if mach <= 1:
        return 0.85 * (1 + mach**2 / 4 + mach**4 / 40)
    return 0.85 * (1.84 - 0.76 / mach**2 + 0.166 / mach**4 + 0.035 / mach**6)


def base_cd(mach):
    return 0.12 + 0.13 * mach**2 if mach <= 1 else 0.25 / mach


def skin_friction(mach, reynolds):
    """Turbulentna warstwa przyścienna z poprawkami na ściśliwość."""
    cf = 1.48e-2 if reynolds < 1e4 else 1 / (1.5 * math.log(reynolds) - 5.6) ** 2
    sub = 1 - 0.1 * mach**2
    sup = 1 / (1 + 0.15 * mach**2) ** 0.58
    return cf * _blend(mach, sub, sup)


def _roughness_correction(mach):
    if mach < 0.9:
        return 1 - 0.1 * mach**2
    if mach > 1.1:
        return 1 / (1 + 0.18 * mach**2)
    return _blend(mach, 1 - 0.1 * 0.9**2, 1 / (1 + 0.18 * 1.1**2))


def _blend(mach, subsonic, supersonic):
    if mach < 0.9:
        return subsonic
    if mach > 1.1:
        return supersonic
    return supersonic * (mach - 0.9) / 0.2 + subsonic * (1.1 - mach) / 0.2


def _nose_radius(x, radius, length, shape, param):
    t = min(max(x / length, 0.0), 1.0)
    if shape == "conical":
        return radius * t
    if shape == "ogive":
        if length < radius:
            x, length = x * radius / length, radius
        if param < 0.001:
            return radius * t
        big = math.sqrt((length**2 + radius**2)
                        * (((2 - param) * length) ** 2 + (param * radius) ** 2)
                        / (4 * (param * radius) ** 2))
        half = length / param
        return math.sqrt(max(big**2 - (half - x) ** 2, 0)) - math.sqrt(max(big**2 - half**2, 0))
    if shape == "ellipsoid":
        return radius * math.sqrt(max(2 * t - t * t, 0))
    if shape == "power":
        return radius * t**param
    if shape == "parabolic":
        return radius * (2 * t - param * t * t) / (2 - param)
    theta = math.acos(1 - 2 * t)  # haack
    value = theta - math.sin(2 * theta) / 2 + param * math.sin(theta) ** 3
    return radius * math.sqrt(max(value, 0) / math.pi)


def _wet_area(radius, length, shape, param, steps=400):
    x = length * (1 - np.cos(np.linspace(0, np.pi / 2, steps + 1)))  
    r = np.array([_nose_radius(v, radius, length, shape, param) for v in x])
    return float(np.sum(np.pi * (r[1:] + r[:-1]) * np.hypot(np.diff(x), np.diff(r))))


def _hermite(x0, x1, v0, v1, d0, d1):
    a = np.array([[1, x, x**2, x**3] for x in (x0, x1)]
                 + [[0, 1, 2 * x, 3 * x**2] for x in (x0, x1)], float)
    return np.linalg.solve(a, [v0, v1, d0, d1])


def _cone_curve(param, sinphi):
    at1 = sinphi
    at13 = 2.1 * sinphi**2 + 0.6019 * sinphi
    poly = _hermite(1.0, 1.3, at1, at13, 4 / (GAMMA + 1) * (1 - 0.5 * at1), -1.1341 * sinphi)
    mul = 0.72 * (param - 0.5) ** 2 + 0.82
    low = 1 + 0.02 * np.arange(16)
    high = 1.32 + 0.02 * np.arange(134)
    cd_low = sum(c * low**i for i, c in enumerate(poly))
    cd_high = 2.1 * sinphi**2 + 0.5 * sinphi / np.sqrt(high**2 - 1)
    return np.concatenate([low, high]), mul * np.concatenate([cd_low, cd_high])


def _mix(a, b, p):
    x = np.union1d(a[0], b[0])
    return x, p * np.interp(x, *b) + (1 - p) * np.interp(x, *a)


_BLUNT_M = np.arange(0, 3, 0.05)
_BLUNT = (_BLUNT_M, np.array([stagnation_cd(m) for m in _BLUNT_M]))


def forebody_curve(shape, param, fineness, sinphi_joint, or_version="26.11"):
    sin_cone = 1 / math.sqrt(1 + 4 * fineness**2)
    table = None
    if shape == "conical":
        x, y = _cone_curve(0.0, sinphi_joint)
    elif shape == "ogive":
        x, y = _cone_curve(param, sinphi_joint if or_version == "24.12" else sin_cone)
    elif shape == "ellipsoid":
        table = _ELLIPSOID
    elif shape == "haack":
        table = _mix(_VON_KARMAN, _LV_HAACK, param * 3)
    elif shape == "parabolic":
        if param <= 0.5:
            table = _mix(_cone_curve(0.0, sin_cone), _PARABOLIC12, param * 2)
        elif param <= 0.75:
            table = _mix(_PARABOLIC12, _PARABOLIC34, (param - 0.5) * 4)
        else:
            table = _mix(_PARABOLIC34, _PARABOLIC, (param - 0.75) * 4)
    else:  # power
        if param <= 0.25:
            table = _mix(_BLUNT, _X14, param * 4)
        elif param <= 0.5:
            table = _mix(_X14, _X12, (param - 0.25) * 4)
        elif param <= 0.75:
            table = _mix(_X12, _X34, (param - 0.5) * 4)
        else:
            table = _mix(_X34, _cone_curve(0.0, sin_cone), (param - 0.75) * 4)

    if table is not None:  
        x = np.asarray(table[0], float)
        stag = np.interp(x, *_BLUNT)
        y = stag * (np.asarray(table[1], float) / stag) ** math.log(fineness + 1, 4)


    m0, v0 = x[0], y[0]
    if v0 < 0.001:
        return x, y
    at_zero = 0.8 * sinphi_joint**2
    slope = (np.interp(m0 + 0.01, x, y) - v0) / 0.01
    if at_zero >= v0 - 0.01 or slope <= 0.01:
        return x, y
    b = m0 * slope / (v0 - at_zero)
    a = (v0 - at_zero) / m0**b
    low = np.arange(0, m0, 0.05)
    return np.concatenate([low, x]), np.concatenate([a * low**b + at_zero, y])


def fin_properties(fins):
    pts = np.array(fins.outline, float)
    span = pts[:, 1].max() - min(pts[-1, 1], 0.0)
    y = np.linspace(0, span, STRIPS)
    lead = np.full(STRIPS, np.inf)
    trail = np.full(STRIPS, -np.inf)
    closed = np.vstack([pts, pts[:1]])
    for (x1, y1), (x2, y2) in zip(closed[:-1], closed[1:]):
        if abs(y1 - y2) < 1e-9:
            continue
        hit = (y >= min(y1, y2) - 1e-9) & (y <= max(y1, y2) + 1e-9)
        x = x1 + (y[hit] - y1) * (x2 - x1) / (y2 - y1)
        lead[hit] = np.minimum(lead[hit], x)
        trail[hit] = np.maximum(trail[hit], x)
    valid = np.isfinite(lead) & np.isfinite(trail)
    lead, trail = np.where(valid, lead, 0), np.where(valid, trail, 0)
    chord = trail - lead
    mac = float(np.sum(chord**2) / np.sum(chord))
    dy = span / (STRIPS - 1)
    cos_lead = float(np.mean(dy / np.hypot(np.diff(lead), dy)))
    shoelace = pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1]
    area = float(abs(shoelace.sum()) / 2)
    return area, mac, float(span), cos_lead


def axial_factor(aoa):
    """Mnożnik przeliczający Cd przy zerowym kącie natarcia na składową osiową."""
    reverse = aoa > math.pi / 2
    a = math.pi - aoa if reverse else aoa
    knee = math.radians(17)
    if a < knee:
        t = a / knee
        mul = 1 + 0.3 * (3 * t**2 - 2 * t**3)
    else: 
        t = (math.pi / 2 - a) / (math.pi / 2 - knee)
        mul = 1.3 * (4 * t**3 - 3 * t**4)
    return -mul if reverse else mul




@dataclass
class Segment:
    """Kawałek korpusu: nos, rura albo przejście. x liczone od czubka nosa."""

    x: float
    length: float
    r0: float
    r1: float
    shape: str = "conical"
    param: float = 0.0


@dataclass
class Fins:
    count: int
    x: float  
    outline: tuple  
    thickness: float
    cross_section: str


class Drag:

    def cd(self, mach, reynolds=None, nozzle_radius=0.0):
        raise NotImplementedError

    def function(self, nozzle_radius=0.0):
        def drag(alpha, beta, mach, reynolds, pitch_rate, yaw_rate, roll_rate):
            aoa = math.atan(math.hypot(math.tan(alpha), math.tan(beta)))
            if abs(alpha) > math.pi / 2 or abs(beta) > math.pi / 2:
                aoa = math.pi - aoa
            return axial_factor(aoa) * self.cd(mach, reynolds, nozzle_radius)

        return drag

    def curve(self, machs=None, nozzle_radius=0.0):
        machs = np.linspace(0.05, 2.0, 40) if machs is None else machs
        return np.array([[m, self.cd(m, nozzle_radius=nozzle_radius)] for m in machs])


class GeometryDrag(Drag):

    def __init__(self, segments, fins, ref_radius, finish="normal", buttons=None,
                 or_version="26.11"):
        if finish not in FINISH:
            raise ValueError(f"finish: {', '.join(FINISH)}")
        self.segments, self.fins, self.buttons = segments, fins, buttons
        self.radius, self.finish, self.or_version = ref_radius, finish, or_version
        self.ref_area = math.pi * ref_radius**2
        self._wet, self._curves = 0.0, []
        for s in segments:
            curve = None
            if abs(s.r1 - s.r0) < 1e-9:
                self._wet += 2 * math.pi * s.r0 * s.length
            elif s.r0 == 0:  # nos
                self._wet += _wet_area(s.r1, s.length, s.shape, s.param)
                dx = 0.01 * s.length
                r99 = _nose_radius(0.99 * s.length, s.r1, s.length, s.shape, s.param)
                flat = s.shape == "ogive" and s.param == 1 and or_version != "24.12"
                sinphi = 0.0 if flat else (s.r1 - r99) / math.hypot(s.r1 - r99, dx)
                curve = forebody_curve(s.shape, s.param, s.length / (2 * s.r1), sinphi,
                                       or_version)
            else:  
                dr = s.r1 - s.r0
                self._wet += math.pi * (s.r0 + s.r1) * math.hypot(s.length, dr)
                if dr > 0:
                    curve = forebody_curve("conical", 0.0, s.length / (2 * dr),
                                           dr / math.hypot(dr, s.length))
            self._curves.append(curve)
        self.max_radius = max(max(s.r0, s.r1) for s in segments)
        self.body_length = segments[-1].x + segments[-1].length - segments[0].x
        self._fins = [(f, *fin_properties(f)) for f in fins]
        ends = [f.x + max(p[0] for p in f.outline) for f in fins]
        self.aero_length = max([self.body_length, *ends])

    def breakdown(self, mach, reynolds=None, nozzle_radius=0.0):
        mach = max(float(mach), 0.0)
        diameter = 2 * self.radius
        if not reynolds or reynolds <= 0: 
            reynolds = mach * SOUND_SPEED * diameter / KINEMATIC_VISCOSITY
        re_length = reynolds * self.aero_length / diameter
        cf = max(skin_friction(mach, re_length),
                 0.032 * (FINISH[self.finish] / self.aero_length) ** 0.2
                 * _roughness_correction(mach))
        stag, base = stagnation_cd(mach), base_cd(mach)
        area = self.ref_area

        across = self.max_radius * (1 if self.or_version == "24.12" else 2)
        fineness = (self.body_length + 0.0001) / across
        friction = (1 + 1 / (2 * fineness)) * cf * self._wet / area
        pressure = base_drag = 0.0

        previous = 0.0
        for i, (s, curve) in enumerate(zip(self.segments, self._curves)):
            if s.r0 > previous + 1e-9: 
                pressure += stag * math.pi * (s.r0**2 - previous**2) / area
            frontal = math.pi * abs(s.r1**2 - s.r0**2) / area
            if curve is not None:
                pressure += float(np.interp(mach, *curve)) * frontal
            elif s.r1 < s.r0 - 1e-9:  
                fineness = s.length / (2 * (s.r0 - s.r1))
                pressure += min(max((3 - fineness) / 2, 0.0), 1.0) * base * frontal
            previous = s.r1

            last = i == len(self.segments) - 1
            following = 0.0 if last else self.segments[i + 1].r0
            if following < s.r1 - 1e-9:
                open_area = math.pi * (s.r1**2 - following**2)
                if last:  
                    open_area = max(open_area - math.pi * nozzle_radius**2, 0.0)
                base_drag += base * open_area / area

        for f, fin_area, mac, span, cos_lead in self._fins:
            frontal = f.count * span * f.thickness / area
            friction += f.count * cf * (1 + 2 * f.thickness / mac) * 2 * fin_area / area
            if f.cross_section == "square":
                leading, trailing = stag, base
            else:
                if mach < 0.9:
                    leading = (1 - mach**2) ** -0.417 - 1
                elif mach < 1:
                    leading = 1 - 1.785 * (mach - 0.9)
                else:
                    leading = 1.214 - 0.502 / mach**2 + 0.1095 / mach**4
                trailing = base / 2 if f.cross_section == "rounded" else 0.0
            pressure += leading * cos_lead**2 * frontal
            base_drag += trailing * frontal

        pressure += self._button_cd(mach, re_length, stag)
        return {"friction": friction, "pressure": pressure, "base": base_drag}

    def _button_cd(self, mach, re_length, stag):
        b = self.buttons
        if not b or mach <= 1e-9:
            return 0.0
        outer, inner, height, inner_height = b["size"]
        area = height * outer - (outer - inner) * inner_height
        total = 0.0
        for x in b["positions"]:
            re_x = re_length * x / self.aero_length
            layer = 0.37 * x / re_x**0.2 if x > 0 and re_x > 0 else 0.0
            local = (height - 0.5 * layer) * mach / height if height > layer \
                else mach * (height / 2) / layer
            total += float(np.interp(local, *_BUTTON)) * (local / mach) ** 2
        return total * stag * area / self.ref_area

    def cd(self, mach, reynolds=None, nozzle_radius=0.0):
        return sum(self.breakdown(mach, reynolds, nozzle_radius).values())


def _nose_shape(nose):
    key = str(nose.kind).lower().replace(" ", "").replace("_", "").replace("-", "")
    if key not in NOSE_KINDS:
        raise ValueError(f"Nieobsługiwany kształt nosa: {nose.kind!r}")
    shape, param = NOSE_KINDS[key]
    return shape, nose.power if param is None else param


def from_rocket(rocket, fin_thickness=None, cross_section="rounded", finish="normal",
                length=None, button_size=(0.011, 0.008, 0.011, 0.004),
                or_version="26.11"):


    noses, tails, fin_sets = [], [], []
    tip_first = []
    for surface, position in _original_surfaces(rocket):
        z = float(getattr(position, "z", position))
        name = type(surface).__name__
        if "NoseCone" in name:
            noses.append((surface, z))
        elif "Tail" in name:
            tails.append((surface, z))
        elif "Fin" in name:
            fin_sets.append((surface, z))
        else:
            warnings.warn(f"rocketpy_aero pomija element {name} (brak go w obliczeniu oporu)")
    if len(noses) != 1:
        raise ValueError("rakieta musi mieć dokładnie jeden nos (add_nose)")
    nose, z_tip = noses[0]
    sign = rocket._csys  # 1: tail_to_nose, -1: nose_to_tail

    def x_of(z):
        return sign * (z_tip - z)

    fin_sets.sort(key=lambda item: x_of(item[1]))
    if fin_sets and fin_thickness is None:
        raise ValueError("podaj fin_thickness (grubość lotek w metrach)")

    def per_set(value):
        values = value if isinstance(value, (list, tuple)) else [value] * len(fin_sets)
        if len(values) != len(fin_sets):
            raise ValueError("lista musi mieć po jednej wartości na komplet lotek")
        return values

    fins = []
    for (f, z), thick, section in zip(fin_sets, per_set(fin_thickness), per_set(cross_section)):
        if section not in ("square", "rounded", "airfoil"):
            raise ValueError("cross_section: square, rounded albo airfoil")
        points = getattr(f, "shape_points", None)
        if points is None:
            root, span = f.root_chord, f.span
            if "Elliptical" in type(f).__name__:
                t = np.linspace(math.pi, 0, 31)
                points = [(root / 2 + root / 2 * math.cos(a), span * math.sin(a)) for a in t]
            else:
                sweep, tip = f.sweep_length, f.tip_chord
                points = [(0, 0), (sweep, span), (sweep + tip, span), (root, 0)]
        if not 0 <= thick < rocket.radius / 2:
            raise ValueError(f"fin_thickness={thick} m wygląda na błąd (podaj w metrach)")
        fins.append(Fins(int(getattr(f, "n", 1)), x_of(z),
                         tuple((float(a), float(b)) for a, b in points), thick, section))

    shape, param = _nose_shape(nose)
    radius = nose.base_radius
    segments = [Segment(0.0, nose.length, 0.0, radius, shape, param)]
    end = nose.length
    for tail, z in sorted(tails, key=lambda item: x_of(item[1])):
        x = x_of(z)
        if x > end + 1e-6:
            segments.append(Segment(end, x - end, radius, radius))
        segments.append(Segment(x, tail.length, tail.top_radius, tail.bottom_radius))
        radius, end = tail.bottom_radius, x + tail.length

    buttons = []
    for item, position in rocket.rail_buttons:
        z = float(getattr(position, "z", position))
        buttons = [x_of(z), x_of(z + sign * item.buttons_distance)] 

    requested = length
    ends = [end, *[f.x + max(p[0] for p in f.outline) for f in fins], *buttons]
    nozzle = getattr(rocket, "nozzle_position", None)
    if nozzle is not None and type(rocket.motor).__name__ != "EmptyMotor":
        ends.append(x_of(nozzle))
    known = max(ends)
    if requested is None:
        length = known
        warnings.warn(f"rocketpy_aero: nie podano length, przyjmuję {length:.3f} m z położenia części")
    elif requested < max([end, *[f.x for f in fins]]) - 1e-3:  # lotki mogą wystawać za kadłub
        raise ValueError(f"length={requested} m jest krótsze niż kadłub z dodanymi częściami")
    else:
        length = requested
    if length > end + 1e-6:
        segments.append(Segment(end, length - end, radius, radius))

    model = GeometryDrag(
        segments, fins, rocket.radius, finish,
        {"positions": buttons, "size": button_size} if buttons else None, or_version)
    return model



_JAVA = r'''import info.openrocket.core.startup.OpenRocketCore;
import info.openrocket.core.file.GeneralRocketLoader;
import info.openrocket.core.aerodynamics.*;
import info.openrocket.core.logging.WarningSet;
import info.openrocket.core.models.atmosphere.ExtendedISAModel;
import info.openrocket.core.rocketcomponent.*;
import java.io.*;
import java.util.*;

public class OrCd {
    // OpenRocket 24.12 ma pole x, 26.11 metodę getX()
    static double xOf(Object cp) throws Exception {
        try { return (Double) cp.getClass().getMethod("getX").invoke(cp); }
        catch (NoSuchMethodException e) { return cp.getClass().getField("x").getDouble(cp); }
    }

    public static void main(String[] a) throws Exception {
        OpenRocketCore.initialize(new info.openrocket.core.plugin.PluginModule(), new com.google.inject.AbstractModule() {
            protected void configure() {
                bind(info.openrocket.core.database.ComponentPresetDao.class)
                    .toInstance(new info.openrocket.core.database.ComponentPresetDatabase());
            }
        });
        Rocket rocket = new GeneralRocketLoader(new File(a[0])).load().getRocket();
        boolean keepOverrides = a.length > 2 && a[2].equals("keep");
        if (!keepOverrides) {
            int removed = 0;
            for (Iterator<RocketComponent> it = rocket.iterator(true); it.hasNext(); ) {
                RocketComponent c = it.next();
                if (c.isCDOverridden()) { c.setCDOverridden(false); removed++; }
            }
            if (removed > 0) System.out.println("Pominieto reczne nadpisania Cd: " + removed);
        }
        FlightConfiguration config = rocket.getSelectedConfiguration();
        BarrowmanCalculator calc = new BarrowmanCalculator();
        ExtendedISAModel isa = new ExtendedISAModel();
        WarningSet warnings = new WarningSet();
        try (PrintWriter w = new PrintWriter(a[1], "UTF-8")) {
            FlightConditions ref = new FlightConditions(config);
            w.println("# ref_diameter=" + ref.getRefLength());
            w.println("mach,altitude,reynolds_d,cd,friction,pressure,base");
            for (int i = 1; i <= 120; i++) {
                double mach = 0.025 * i;
                for (double h : new double[]{0, 3000, 6000, 9000, 12000, 18000, 25000, 40000}) {
                    FlightConditions c = new FlightConditions(config);
                    c.setAtmosphericConditions(isa.getConditions(h));
                    c.setAOA(0); c.setTheta(0); c.setRollRate(0);
                    c.setMach(mach);
                    AerodynamicForces f = calc.getAerodynamicForces(config, c, warnings);
                    double reD = c.getVelocity() * c.getRefLength()
                        / c.getAtmosphericConditions().getKinematicViscosity();
                    w.println(mach + "," + h + "," + reD + "," + f.getCD() + "," + f.getFrictionCD()
                        + "," + f.getPressureCD() + "," + f.getBaseCD());
                }
            }
        }
        try (PrintWriter w = new PrintWriter(a[1] + ".lift", "UTF-8")) {
            for (int i = 1; i <= 60; i++) {
                for (double deg : new double[]{0.5, 4, 8, 12, 17}) {
                    FlightConditions c = new FlightConditions(config);
                    c.setAtmosphericConditions(isa.getConditions(0));
                    c.setMach(0.05 * i); c.setAOA(Math.toRadians(deg)); c.setTheta(0); c.setRollRate(0);
                    int index = 0;
                    for (java.util.Map.Entry<RocketComponent, AerodynamicForces> e
                            : calc.getForceAnalysis(config, c, warnings).entrySet()) {
                        RocketComponent comp = e.getKey();
                        if (comp instanceof ComponentAssembly) continue;
                        index++;
                        AerodynamicForces f = e.getValue();
                        if (f.getCP() == null || Double.isNaN(f.getCN())) continue;
                        w.println(index + "," + (0.05 * i) + "," + Math.toRadians(deg) + ","
                            + f.getCN() + "," + xOf(f.getCP()));
                    }
                }
            }
        }
        if (!warnings.isEmpty()) System.out.println("Ostrzezenia OpenRocket: " + warnings);
    }
}
'''


class OrkDrag(Drag):
    """Cd dowolnej rakiety z .ork: stopnie, boostery, gondole, lotki rurowe itd."""

    def __init__(self, ork, jar, java="java", keep_overrides=False):
        for path in (ork, jar):
            if not Path(path).is_file():
                raise FileNotFoundError(path)
        self.scale = 1.0
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "cd.csv"
            source = Path(tmp) / "OrCd.java"
            source.write_text(_JAVA, encoding="utf-8")
            command = [java, "-Djava.awt.headless=true", "-cp", str(Path(jar).resolve()),
                       str(source), str(Path(ork).resolve()), str(out),
                       "keep" if keep_overrides else "ignore"]
            run = subprocess.run(command, capture_output=True, text=True, errors="replace")
            if run.returncode != 0 or not out.exists():
                raise RuntimeError("OpenRocket nie policzył pliku:\n" + run.stderr[-3000:])
            self.messages = [line for line in run.stdout.splitlines()
                             if line.startswith(("Pominieto", "Ostrzezenia"))]
            lines = out.read_text(encoding="utf-8").splitlines()
            lift = np.loadtxt(str(out) + ".lift", delimiter=",", ndmin=2)
        self.lift_rows = [(f"element {int(i)}", lift[lift[:, 0] == i, 1:])
                          for i in np.unique(lift[:, 0])
                          if np.abs(lift[lift[:, 0] == i, 3]).max() > 1e-9]
        self.diameter = float(lines[0].split("=")[1])
        self.radius = self.diameter / 2
        data = np.array([[float(v) for v in line.split(",")] for line in lines[2:]])
        self.machs = np.unique(data[:, 0])
        self._tables = []
        for mach in self.machs:
            rows = data[data[:, 0] == mach]
            rows = rows[np.argsort(rows[:, 2])]  
            self._tables.append((np.log(rows[:, 2]), rows[:, 3], rows[:, 6]))

    def _at(self, mach, reynolds):
        """(cd, opór denny) interpolowane po Machu i Reynoldsie."""
        def one(index):
            log_re, cd, base = self._tables[index]
            x = math.log(reynolds) if reynolds and reynolds > 0 else log_re[-1]
            return np.interp(x, log_re, cd), np.interp(x, log_re, base)

        mach = min(max(mach, self.machs[0]), self.machs[-1])
        hi = int(np.clip(np.searchsorted(self.machs, mach), 1, len(self.machs) - 1))
        lo = hi - 1
        w = (mach - self.machs[lo]) / (self.machs[hi] - self.machs[lo])
        a, b = one(lo), one(hi)
        return (1 - w) * a[0] + w * b[0], (1 - w) * a[1] + w * b[1]

    def cd(self, mach, reynolds=None, nozzle_radius=0.0):
        cd, base = self._at(mach, reynolds)
        nozzle = (0.12 + 0.13 * mach**2 if mach <= 1 else 0.25 / mach)
        return self.scale * float(cd - min(nozzle * (nozzle_radius / self.radius) ** 2, base))


_STALL = math.radians(20)


class BodyLift:

    def __init__(self, s, ref_area):
        x = np.linspace(0, s.length, 801)
        if s.r0 == 0:
            x = s.length * (1 - np.cos(np.linspace(0, np.pi / 2, 801)))
            r = np.array([_nose_radius(v, s.r1, s.length, s.shape, s.param) for v in x])
        else:
            r = s.r0 + (s.r1 - s.r0) * x / s.length
        a0, a1 = math.pi * s.r0**2, math.pi * s.r1**2
        volume = float(np.sum((r[1:]**2 + r[1:] * r[:-1] + r[:-1]**2) * np.diff(x)) * math.pi / 3)
        plan = float(np.sum((r[1:] + r[:-1]) * np.diff(x)))
        center = float(np.sum((r[1:] + r[:-1]) * (x[1:] + x[:-1]) / 2 * np.diff(x))) / plan
        tube = abs(a1 - a0) < 1e-12
        self.cna = 0.0 if tube else 2 * (a1 - a0) / ref_area
        self.x_pot = center if tube else s.x + (s.length * a1 - volume) / (a1 - a0)
        self.x_lift = s.x + center
        if tube:
            self.x_pot = self.x_lift
        self.k = 1.1 * plan / ref_area

    def cn(self, alpha, mach):
        return self.cna * math.sin(alpha) + self.k * math.sin(alpha) ** 2

    def xcp(self, alpha, mach):
        a, b = self.cna, self.k * math.sin(alpha)
        if abs(a + b) < 1e-9:
            return self.x_pot
        return (a * self.x_pot + b * self.x_lift) / (a + b)

    def slope(self, mach):
        return self.cna


def _supersonic_k(mach):
    beta = math.sqrt(mach**2 - 1)
    g = 1.4
    return (2 / beta,
            ((g + 1) * mach**4 - 4 * beta**2) / (4 * beta**4),
            ((g + 1) * mach**8 + (2 * g**2 - 7 * g - 5) * mach**6
             + 10 * (g + 1) * mach**4 + 8) / (6 * beta**7))


class FinLift:

    def __init__(self, f, body_radius, ref_area):
        area, _, _, _ = fin_properties(f)
        pts = np.array(f.outline, float)
        span = float(pts[:, 1].max() - min(pts[-1, 1], 0.0))
        y = np.linspace(0, span, STRIPS)
        lead, trail = np.full(STRIPS, np.inf), np.full(STRIPS, -np.inf)
        closed = np.vstack([pts, pts[:1]])
        for (x1, y1), (x2, y2) in zip(closed[:-1], closed[1:]):
            if abs(y1 - y2) < 1e-9:
                continue
            hit = (y >= min(y1, y2) - 1e-9) & (y <= max(y1, y2) + 1e-9)
            x = x1 + (y[hit] - y1) * (x2 - x1) / (y2 - y1)
            lead[hit] = np.minimum(lead[hit], x)
            trail[hit] = np.maximum(trail[hit], x)
        valid = np.isfinite(lead) & np.isfinite(trail)
        lead, trail = np.where(valid, lead, 0), np.where(valid, trail, 0)
        chord = trail - lead
        self.mac = float(np.sum(chord**2) / np.sum(chord))
        self.mac_lead = float(np.sum(lead * chord) / np.sum(chord))
        dy = span / (STRIPS - 1)
        self.cos_mid = float(np.mean(dy / np.hypot(np.diff((lead + trail) / 2), dy)))
        self.span, self.area, self.ref_area, self.x = span, area, ref_area, f.x
        self.ar = 2 * span**2 / area
        n = f.count
        many = {5: 0.948, 6: 0.913, 7: 0.854, 8: 0.81}.get(n, 1.0 if n <= 4 else 0.75)
        tau = body_radius / (span + body_radius)
        self.factor = n / 2 * many * (1 + tau)
        r = math.sqrt(3) * self.ar
        rows, values = [], []
        for m, order, value in ((0.5, 0, 0.25), (0.5, 1, 0.0),
                                (2.0, 0, (self.ar * math.sqrt(3) - 0.67) / (2 * r - 1)),
                                (2.0, 1, None), (2.0, 2, 0.0), (2.0, 3, 0.0)):
            if value is None:  
                value = self.ar * 0.34 / (2 * r - 1) ** 2 * (2 / math.sqrt(3))
            rows.append([0 if k < order else
                         math.prod(range(k - order + 1, k + 1)) * m ** (k - order)
                         for k in range(6)])
            values.append(value)
        self._poly = np.linalg.solve(np.array(rows, float), values)

    def _single(self, alpha, mach):
        s, area, cg, ref = self.span, self.area, self.cos_mid, self.ref_area
        alpha = min(alpha, math.pi - alpha, _STALL)
        root = math.sqrt(1 + (1 - min(mach, 0.9) ** 2) * (s**2 / (area * cg)) ** 2)
        if mach <= 0.9:
            return 2 * math.pi * s**2 / (1 + root) / ref

        def supersonic(m):
            k1, k2, k3 = _supersonic_k(m)
            return area * (k1 + k2 * alpha + k3 * alpha**2) / ref

        if mach >= 1.5:
            return supersonic(mach)
        v0 = 2 * math.pi * s**2 / ref / (1 + root)
        d0 = 2 * 0.9 * math.pi * s**6 / ((area * cg) ** 2 * ref * root * (1 + root) ** 2)
        v1, d1 = supersonic(1.5), -area / ref * 2 * 1.5 / (1.5**2 - 1) ** 1.5
        rows = [[m**k for k in range(5)] for m in (0.9, 1.5)]
        rows += [[k * m ** (k - 1) if k else 0 for k in range(5)] for m in (0.9, 1.5)]
        rows.append([0, 0, 2, 6 * 0.9, 12 * 0.81]) 
        c = np.linalg.solve(rows, [v0, v1, d0, d1, 0])
        return float(sum(c_k * mach**k for k, c_k in enumerate(c)))

    def slope(self, mach):
        return self.factor * self._single(0.0, mach)

    def cn(self, alpha, mach):
        return self.factor * self._single(alpha, mach) * min(alpha, _STALL)

    def xcp(self, alpha, mach):
        if mach <= 0.5:
            position = 0.25
        elif mach >= 2:
            beta = math.sqrt(mach**2 - 1)
            position = (self.ar * beta - 0.67) / (2 * self.ar * beta - 1)
        else:
            position = float(sum(c * mach**i for i, c in enumerate(self._poly)))
        return self.x + self.mac_lead + position * self.mac


class TableLift:

    def __init__(self, rows, scale=1.0):
        self.machs = np.unique(rows[:, 0])
        self.aoas = np.unique(rows[:, 1])
        shape = (len(self.machs), len(self.aoas))
        order = np.lexsort((rows[:, 1], rows[:, 0]))
        self._cn = rows[order, 2].reshape(shape) * scale
        self._x = rows[order, 3].reshape(shape)

    def _at(self, table, alpha, mach):
        column = [np.interp(alpha, self.aoas, row) for row in table]
        return float(np.interp(mach, self.machs, column))

    def cn(self, alpha, mach):
        small = self.aoas[0]
        if alpha < small:
            return self._at(self._cn, small, mach) * alpha / small
        return self._at(self._cn, alpha, mach)

    def xcp(self, alpha, mach):
        return self._at(self._x, alpha, mach)

    def slope(self, mach):
        return self._at(self._cn, self.aoas[0], mach) / self.aoas[0]


def lift_parts(model):
    parts = [(f"korpus {i + 1}", BodyLift(s, model.ref_area))
             for i, s in enumerate(model.segments)]
    for i, f in enumerate(model.fins):
        radius = max((s.r0 + (s.r1 - s.r0) * min(max((f.x - s.x) / s.length, 0), 1)
                      for s in model.segments if s.x - 1e-9 <= f.x <= s.x + s.length + 1e-9),
                     default=model.radius)
        parts.append((f"lotki {i + 1}", FinLift(f, radius, model.ref_area)))
    return parts


def total_cp(parts, mach, alpha=0.0):
    """(CN_alpha, środek parcia od czubka nosa [m]) całej rakiety."""
    alpha = max(alpha, math.radians(0.5))
    values = [(p.cn(alpha, mach), p.xcp(alpha, mach)) for _, p in parts]
    cn = sum(v for v, _ in values)
    return cn / alpha, sum(v * x for v, x in values) / cn


def _replace_lift(rocket, parts, original, z_tip):
    from rocketpy import Function
    from rocketpy.mathutils.vector_matrix import Vector
    from rocketpy.rocket.aero_surface.aero_surface import AeroSurface
    from rocketpy.rocket.components import Components

    sign = rocket._csys

    class OrLift(AeroSurface):
        def __init__(self, name, part):
            super().__init__(name, math.pi * rocket.radius**2, 2 * rocket.radius)
            self.evaluate_center_of_pressure()
            self.part, self.rocket_radius = part, rocket.radius
            self.x0 = part.xcp(math.radians(0.5), 0.3)
            self.evaluate_lift_coefficient()

        def evaluate_lift_coefficient(self):
            self.clalpha = Function(self.part.slope, "Mach", "CN_alpha")
            self.cl = Function(self.part.cn, ["Alpha (rad)", "Mach"], "CN")

        def evaluate_center_of_pressure(self):
            self.cpz = 0
            self.cp = (0, 0, 0)  

        def evaluate_geometrical_parameters(self):
            pass

        def info(self):
            print(f"{self.name}: CN_alpha(0.3) = {self.part.slope(0.3):.3f}, x = {self.x0:.3f} m")

        all_info = info

        def draw(self, *args, **kwargs):
            pass

        def compute_forces_and_moments(self, stream_velocity, stream_speed, stream_mach,
                                       rho, cp, *args):
            vx, vy, vz = stream_velocity
            side = math.hypot(vx, vy)
            if side == 0 or -vz / stream_speed >= 1:
                return 0, 0, 0, 0, 0, 0
            alpha = math.acos(max(-1.0, -vz / stream_speed))
            lift = (0.5 * rho * stream_speed**2 * self.reference_area
                    * self.part.cn(alpha, stream_mach))
            lx, ly = lift * vx / side, lift * vy / side
            arm = cp[2] - (self.part.xcp(alpha, stream_mach) - self.x0)
            return lx, ly, 0, -arm * ly, arm * lx, 0

    surfaces = Components()
    for name, part in parts:
        surface = OrLift(name, part)
        surfaces.add(surface, Vector([0, 0, z_tip - sign * surface.x0]))
    rocket._aero_original = original
    rocket.aerodynamic_surfaces = surfaces
    rocket.surfaces_cp_to_cdm = {}
    rocket.evaluate_surfaces_cp_to_cdm()
    rocket.total_lift_coeff_der = Function(
        lambda mach: total_cp(parts, mach)[0], "Mach Number", "Total Lift Coefficient Derivative")
    rocket.cp_position = Function(
        lambda mach: z_tip - sign * total_cp(parts, mach)[1],
        "Mach Number", "Center of Pressure Position (m)")
    rocket.evaluate_stability_margin()
    if hasattr(rocket, "_invalidate_static_margin"):
        rocket._invalidate_static_margin()
    else:
        rocket.evaluate_static_margin()


def _original_surfaces(rocket):
    old = list(getattr(rocket, "_aero_original", []))
    new = [(s, p) for s, p in rocket.aerodynamic_surfaces if type(s).__name__ != "OrLift"]
    return old + new


def _by_mach(drag):
    return lambda mach: drag(0, 0, mach, 0, 0, 0, 0)


def apply_aero(rocket, ork=None, jar=None, nozzle_radius=None, java="java",
               keep_overrides=False, lift=True, **geometry):
    from rocketpy import Function

    if nozzle_radius is None: 
        nozzle_radius = float(getattr(rocket.motor, "nozzle_radius", 0) or 0)
        if type(rocket.motor).__name__ == "EmptyMotor":
            nozzle_radius = 0.0
            warnings.warn("rocketpy_aero: brak silnika, dodaj go (add_motor) przed apply_aero")
    if not 0 <= nozzle_radius <= rocket.radius:
        raise ValueError(f"nozzle_radius={nozzle_radius} m: ma być od 0 do promienia rakiety")

    if ork is None:
        model = from_rocket(rocket, **geometry)
    else:
        if jar is None:
            raise ValueError("dla pliku .ork podaj jar=ścieżka do OpenRocket.jar")
        if geometry:
            raise ValueError(f"przy .ork geometrii nie podaje się ręcznie: {list(geometry)}")
        model = OrkDrag(ork, jar, java, keep_overrides)
        if abs(model.radius - rocket.radius) > 1e-4:
            warnings.warn(f"promień w .ork ({model.radius:.4f} m) i w RocketPy "
                          f"({rocket.radius:.4f} m) są różne; przeliczam Cd na pole z RocketPy")
            model.scale = (model.radius / rocket.radius) ** 2
        for message in model.messages:
            print(message)

    inputs = ["alpha", "beta", "mach", "reynolds", "pitch_rate", "yaw_rate", "roll_rate"]
    for state, nozzle in (("off", 0.0), ("on", nozzle_radius)):
        label = f"Drag Coefficient with Power {state.title()}"
        full = Function(model.function(nozzle), inputs, [label])
        by_mach = Function(
            _by_mach(model.function(nozzle)),
            inputs="Mach Number", outputs=label,
            interpolation="linear", extrapolation="constant")
        setattr(rocket, f"power_{state}_drag_7d", full)
        setattr(rocket, f"power_{state}_drag_by_mach", by_mach)
        setattr(rocket, f"power_{state}_drag", by_mach)
        setattr(rocket, f"_power_{state}_drag_input", full)

    if lift:
        original = _original_surfaces(rocket)
        noses = [(s, p) for s, p in original if "NoseCone" in type(s).__name__]
        if len(noses) != 1:
            raise ValueError("siła nośna wymaga dokładnie jednego nosa (add_nose)")
        if any(getattr(s, "cant_angle", 0) for s, _ in original):
            raise ValueError("lotki z kątem zaklinowania: użyj lift=False")
        if ork is None:
            parts = lift_parts(model)
        else:
            parts = [(name, TableLift(rows, model.scale)) for name, rows in model.lift_rows]
        z_tip = float(getattr(noses[0][1], "z", noses[0][1]))
        _replace_lift(rocket, parts, original, z_tip)
        model.lift = parts
    return model


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("użycie: python rocketpy_aero.py rakieta.ork OpenRocket.jar")
    aero = OrkDrag(sys.argv[1], sys.argv[2])
    print(*aero.messages, sep="\n")
    print(f"średnica odniesienia: {aero.diameter:.4f} m")
    print("Ma    Cd (poziom morza)")
    for m in (0.3, 0.6, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0):
        print(f"{m:<5} {aero.cd(m):.3f}")
    out = Path(sys.argv[1]).with_name(Path(sys.argv[1]).stem + "_cd.csv")
    np.savetxt(out, aero.curve(np.arange(0.025, 3.0001, 0.025)), delimiter=",", fmt="%.6f")
    print("krzywa zapisana:", out)
