"""Figure 3.3 (fig:ch3-stralen): ray paths from the sea surface to storey 6 of IL07 and the arrival
elevation against the distance of the source.

Sound-speed profile: the temperature measured at the ANTARES site in summer 2007 (Lahmann et al. 2012,
Fig. 3, digitised by hand: ``data/lahmann2012_temperature_digitised.csv``), salinity 38 and the formula
of Mackenzie (1981). Storey 6 at 2175 m depth, sea floor at 2478 m. Rays leave the storey at elevation
e (positive upward); Snell's invariant cos(theta)/c(z) is constant. A ray that turns before the sea
floor goes back up; a ray that reaches the floor is discarded (no bottom reflection).
Left: rays for e = 30, 10, 5, 2, 0, -2, -4, -5 deg (stepped in depth). Right: the surface distance
for every e, exact for a profile that is linear between the digitised depths (circular arcs).

Input: ``data/lahmann2012_temperature_digitised.csv`` (``ACOUSTICS_DATA``).

Usage: python figures/ch3/ch3_rays.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np

from acoustics import data, style

STOREY_DEPTH = 2175.0       # m, storey 6 of IL07
FLOOR_DEPTH = 2478.0        # m
SALINITY = 38.0
RAY_ELEVATIONS = (30, 10, 5, 2, 0, -2, -4, -5)


def mackenzie(T, S, z):
    """Speed of sound in m/s (Mackenzie 1981, as printed in Erbe et al. 2022); T in C, S in psu, z in m."""
    return (1448.96 + 4.591 * T - 5.304e-2 * T ** 2 + 2.374e-4 * T ** 3 + 1.340 * (S - 35) + 1.630e-2 * z
            + 1.675e-7 * z ** 2 - 1.025e-2 * T * (S - 35) - 7.139e-13 * T * z ** 3)


class Profile:
    """Sound speed interpolated linearly between the digitised depths."""

    def __init__(self, path):
        t = np.loadtxt(path, delimiter=",", skiprows=1)
        self.z = t[:, 0]
        self.c_z = mackenzie(t[:, 1], SALINITY, self.z)

    def __call__(self, z):
        return np.interp(z, self.z, self.c_z)


def ray(c, e_deg, dz=0.5):
    """Path (x, z) of a ray leaving the storey at elevation e, z positive down; None if it reaches the floor."""
    xi = np.cos(np.radians(e_deg)) / c(STOREY_DEPTH)
    x, z = 0.0, STOREY_DEPTH
    xs, zs = [x], [z]
    if e_deg <= 0:                                        # down to the turning point
        while True:
            cz = c(z + dz)
            if xi * cz >= 1.0:
                break
            if z + dz >= FLOOR_DEPTH:
                return None
            cos = xi * cz
            x += dz * cos / np.sqrt(1 - cos ** 2)
            z += dz
            xs.append(x)
            zs.append(z)
    while z > 0:                                          # up to the surface
        cz = c(z - dz / 2)
        cos = min(xi * cz, 1 - 1e-12)
        x += dz * cos / np.sqrt(1 - cos ** 2)
        z -= dz
        xs.append(x)
        zs.append(max(z, 0))
    return np.array(xs), np.array(zs)


def surface_distance(c, e_deg):
    """Exact surface distance of a ray leaving the storey at elevation e; NaN if it reaches the floor.

    In a layer with a linear profile the ray is a circular arc, and between depths a and b
    dx = |sqrt(1 - (xi c_a)^2) - sqrt(1 - (xi c_b)^2)| / (xi |g|).
    """
    xi = np.cos(np.radians(e_deg)) / c(STOREY_DEPTH)

    def dx(a, b):
        ca, cb = c(a), c(b)
        g = (cb - ca) / (b - a)
        return abs(np.sqrt(max(1 - (xi * ca) ** 2, 0)) - np.sqrt(max(1 - (xi * cb) ** 2, 0))) / (xi * abs(g))

    x = 0.0
    if e_deg <= 0:
        if xi * c(FLOOR_DEPTH) < 1:
            return np.nan                                 # no turning point above the floor
        zs = np.linspace(STOREY_DEPTH, FLOOR_DEPTH, 200001)
        z_turn = zs[np.argmax(xi * c(zs) >= 1)]
        x += 2 * dx(STOREY_DEPTH, z_turn)                 # down to the turning point and back up
    for a, b in zip(c.z[:-1], c.z[1:]):                   # from the storey depth up to the surface
        if a >= STOREY_DEPTH:
            continue
        x += dx(a, min(b, STOREY_DEPTH))
    return x


def main():
    c = Profile(os.path.join(data.DATA_DIR, "lahmann2012_temperature_digitised.csv"))
    print("speed of sound [m/s] at 0, 100, 1000, 2000, 2475 m:",
          [round(float(c(z)), 1) for z in (0, 100, 1000, 2000, 2475)])
    e_all = np.concatenate([np.linspace(-8, 0, 161), np.linspace(0.05, 30, 300)])
    R = np.array([surface_distance(c, e) for e in e_all])

    style.setup()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=style.figsize("full", 0.42), width_ratios=[1.5, 1])
    for e in RAY_ELEVATIONS:
        path = ray(c, e)
        if path is not None:
            a1.plot(path[0] / 1e3, path[1], color=style.DATA, lw=0.7)
    a1.axhline(FLOOR_DEPTH, color=style.GREY, lw=1.0)
    a1.plot(0, STOREY_DEPTH, marker="o", ms=5, color="#c0392b", zorder=5)
    a1.set_xlim(-0.5, 35)
    a1.set_ylim(FLOOR_DEPTH + 50, -50)
    a1.set_xlabel("horizontal distance [km]")
    a1.set_ylabel("depth [m]")
    a1.grid(True, color="0.9", lw=0.4)
    a1.set_axisbelow(True)
    ok = np.isfinite(R)
    a2.plot(R[ok] / 1e3, e_all[ok], color=style.DATA)
    a2.axhline(0, color=style.GREY, lw=0.6, ls=":")
    a2.set_xlim(0, 35)
    a2.set_ylim(-8, 30)
    a2.set_xlabel("distance of the source [km]")
    a2.set_ylabel(style.ELEV_LABEL)
    a2.grid(True, color="0.9", lw=0.4)
    a2.set_axisbelow(True)

    up = e_all[ok] > 0
    print(f"horizontal arrival (e = 0): surface source at {R[ok][np.argmin(abs(e_all[ok]))] / 1e3:.1f} km")
    print(f"steepest downward ray that avoids the floor: e = {e_all[ok].min():.2f} deg, "
          f"surface distance {np.nanmax(R) / 1e3:.1f} km")
    for e in (30, 10, 5, 2, 1):
        print(f"e = {e:4.1f} deg: surface source at {np.interp(e, e_all[ok][up], R[ok][up]) / 1e3:5.1f} km")
    print("->", style.save(fig, "ch3/ch3_rays"))


if __name__ == "__main__":
    main()
