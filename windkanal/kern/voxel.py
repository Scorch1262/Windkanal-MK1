"""Dreiecksnetz -> Raster: innen/außen, Abstand zur Oberfläche (numba)."""
from __future__ import annotations

import numpy as np
from numba import njit, prange

VERSATZ = (0.013713, 0.0171931)     # Strahlen leicht versetzt, damit sie keine Netzkanten treffen


@njit(cache=True, nogil=True)
def _spalten_zaehlen(t, o0, o1, dx, n0, n1, a0, a1, v0, v1):
    zahl = np.zeros((n0, n1), np.int32)
    for i in range(t.shape[0]):
        _spalte(t, i, o0, o1, dx, n0, n1, a0, a1, 0, v0, v1, zahl, None, None, None)
    return zahl


@njit(cache=True, nogil=True)
def _spalte(t, i, o0, o1, dx, n0, n1, a0, a1, a2, v0, v1, zahl, start, tiefe, vorz):
    ax, ay = t[i, 0, a0], t[i, 0, a1]
    bx, by = t[i, 1, a0], t[i, 1, a1]
    cx, cy = t[i, 2, a0], t[i, 2, a1]
    det = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
    if det == 0.0:
        return
    i0 = max(0, int(np.ceil((min(ax, bx, cx) - o0) / dx - v0)))
    i1 = min(n0 - 1, int(np.floor((max(ax, bx, cx) - o0) / dx - v0)))
    j0 = max(0, int(np.ceil((min(ay, by, cy) - o1) / dx - v1)))
    j1 = min(n1 - 1, int(np.floor((max(ay, by, cy) - o1) / dx - v1)))
    for ii in range(i0, i1 + 1):
        px = o0 + (ii + v0) * dx
        for jj in range(j0, j1 + 1):
            py = o1 + (jj + v1) * dx
            u = ((px - ax) * (cy - ay) - (cx - ax) * (py - ay)) / det
            v = ((bx - ax) * (py - ay) - (px - ax) * (by - ay)) / det
            if u < 0.0 or v < 0.0 or u + v > 1.0:
                continue
            if start is not None:
                k = start[ii, jj] + zahl[ii, jj]
                tiefe[k] = t[i, 0, a2] + u * (t[i, 1, a2] - t[i, 0, a2]) + v * (t[i, 2, a2] - t[i, 0, a2])
                vorz[k] = 1 if det > 0 else -1
            zahl[ii, jj] += 1


@njit(cache=True, nogil=True)
def _strahlen(t, urspr, dx, n, achse):
    """Windungszahl entlang einer Achse; liefert Raster innen(uint8) und undichte Spalten."""
    a2 = achse
    a0 = (achse + 1) % 3
    a1 = (achse + 2) % 3
    v0, v1 = VERSATZ
    n0, n1, n2 = n[a0], n[a1], n[a2]
    o0, o1, o2 = urspr[a0], urspr[a1], urspr[a2]
    zahl = np.zeros((n0, n1), np.int32)
    for i in range(t.shape[0]):
        _spalte(t, i, o0, o1, dx, n0, n1, a0, a1, a2, v0, v1, zahl, None, None, None)
    start = np.zeros((n0, n1), np.int64)
    s = 0
    for i in range(n0):
        for j in range(n1):
            start[i, j] = s
            s += zahl[i, j]
    tiefe = np.zeros(s)
    vorz = np.zeros(s, np.int8)
    z2 = np.zeros((n0, n1), np.int32)
    for i in range(t.shape[0]):
        _spalte(t, i, o0, o1, dx, n0, n1, a0, a1, a2, v0, v1, z2, start, tiefe, vorz)
    innen = np.zeros((n[0], n[1], n[2]), np.uint8)
    undicht = 0
    idx = np.zeros(3, np.int64)
    for i in range(n0):
        for j in range(n1):
            m = zahl[i, j]
            if m == 0:
                continue
            s0 = start[i, j]
            ordn = np.argsort(tiefe[s0:s0 + m])
            w = 0
            for q in range(m):
                w += vorz[s0 + ordn[q]]
            if w != 0:
                undicht += 1
                continue
            idx[a0], idx[a1] = i, j
            w = 0
            for q in range(m - 1):
                w += vorz[s0 + ordn[q]]
                if w != 0:
                    k0 = max(0, int(np.ceil((tiefe[s0 + ordn[q]] - o2) / dx)))
                    k1 = min(n2 - 1, int(np.floor((tiefe[s0 + ordn[q + 1]] - o2) / dx)))
                    for k in range(k0, k1 + 1):
                        idx[a2] = k
                        innen[idx[0], idx[1], idx[2]] = 1
    return innen, undicht


@njit(cache=True, nogil=True)
def _dist2_dreieck(px, py, pz, a, b, c):
    """Quadrat des Abstands Punkt–Dreieck (Ericson)."""
    abx, aby, abz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    acx, acy, acz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    apx, apy, apz = px - a[0], py - a[1], pz - a[2]
    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz
    if d1 <= 0 and d2 <= 0:
        return apx * apx + apy * apy + apz * apz
    bpx, bpy, bpz = px - b[0], py - b[1], pz - b[2]
    d3 = abx * bpx + aby * bpy + abz * bpz
    d4 = acx * bpx + acy * bpy + acz * bpz
    if d3 >= 0 and d4 <= d3:
        return bpx * bpx + bpy * bpy + bpz * bpz
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3)
        x, y, z = apx - v * abx, apy - v * aby, apz - v * abz
        return x * x + y * y + z * z
    cpx, cpy, cpz = px - c[0], py - c[1], pz - c[2]
    d5 = abx * cpx + aby * cpy + abz * cpz
    d6 = acx * cpx + acy * cpy + acz * cpz
    if d6 >= 0 and d5 <= d6:
        return cpx * cpx + cpy * cpy + cpz * cpz
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6)
        x, y, z = apx - w * acx, apy - w * acy, apz - w * acz
        return x * x + y * y + z * z
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        x = bpx - w * (c[0] - b[0])
        y = bpy - w * (c[1] - b[1])
        z = bpz - w * (c[2] - b[2])
        return x * x + y * y + z * z
    den = va + vb + vc
    if den <= 0:
        return apx * apx + apy * apy + apz * apz
    v, w = vb / den, vc / den
    x = apx - v * abx - w * acx
    y = apy - v * aby - w * acy
    z = apz - v * abz - w * acz
    return x * x + y * y + z * z


@njit(cache=True, nogil=True, parallel=True)
def _abstand(t, urspr, dx, n, band):
    """Abstand zur Oberfläche in Zellen, nur bis ``band`` Zellen Entfernung (sonst ``band``)."""
    d = np.full((n[0], n[1], n[2]), np.float32(band))
    m = t.shape[0]
    lo = np.empty((m, 3), np.int64)
    hi = np.empty((m, 3), np.int64)
    for i in prange(m):
        for a in range(3):
            mi = min(t[i, 0, a], t[i, 1, a], t[i, 2, a])
            ma = max(t[i, 0, a], t[i, 1, a], t[i, 2, a])
            lo[i, a] = max(0, int(np.ceil((mi - urspr[a]) / dx - band)))
            hi[i, a] = min(n[a] - 1, int(np.floor((ma - urspr[a]) / dx + band)))
    bloecke = 64
    for bl in prange(bloecke):
        x0 = n[0] * bl // bloecke
        x1 = n[0] * (bl + 1) // bloecke
        if x1 <= x0:
            continue
        for i in range(m):
            a0, a1 = max(lo[i, 0], x0), min(hi[i, 0], x1 - 1)
            if a1 < a0:
                continue
            for ix in range(a0, a1 + 1):
                px = urspr[0] + ix * dx
                for iy in range(lo[i, 1], hi[i, 1] + 1):
                    py = urspr[1] + iy * dx
                    for iz in range(lo[i, 2], hi[i, 2] + 1):
                        pz = urspr[2] + iz * dx
                        q = np.sqrt(_dist2_dreieck(px, py, pz, t[i, 0], t[i, 1], t[i, 2])) / dx
                        if q < d[ix, iy, iz]:
                            d[ix, iy, iz] = q
    return d


@njit(cache=True, nogil=True)
def _fluten(sperre):
    """Von den Rändern aus erreichbare Zellen (6er-Nachbarschaft)."""
    nx, ny, nz = sperre.shape
    frei = np.zeros((nx, ny, nz), np.uint8)
    stapel = [0]
    stapel.clear()

    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if (i in (0, nx - 1) or j in (0, ny - 1) or k in (0, nz - 1)) and not sperre[i, j, k] and not frei[i, j, k]:
                    frei[i, j, k] = 1
                    stapel.append((i * ny + j) * nz + k)
    while stapel:
        c = stapel.pop()
        k = c % nz
        j = (c // nz) % ny
        i = c // (nz * ny)
        for r in range(6):
            a, b, e = i, j, k
            if r == 0:
                a += 1
            elif r == 1:
                a -= 1
            elif r == 2:
                b += 1
            elif r == 3:
                b -= 1
            elif r == 4:
                e += 1
            else:
                e -= 1
            if a < 0 or b < 0 or e < 0 or a >= nx or b >= ny or e >= nz:
                continue
            if sperre[a, b, e] or frei[a, b, e]:
                continue
            frei[a, b, e] = 1
            stapel.append((a * ny + b) * nz + e)
    return frei


def rastern(t: np.ndarray, urspr, dx: float, n, band: float = 2.5, mindestdicke: bool = True):
    """Rastert das Netz. Liefert (fest: bool, sdf: float32 in Zellen, <0 innen, begrenzt auf ±band).

    Hohlräume, die von außen nicht erreichbar sind (hohle Rümpfe, 3D-Druck-Schalen), gelten als fest.
    ``mindestdicke``: dünne Bleche (dünner als eine Zelle) werden als geschlossene Zellschicht gesetzt.
    """
    t = np.ascontiguousarray(t, dtype=np.float64)
    u = np.asarray(urspr, float)
    nn = np.asarray(n, np.int64)
    innen, undicht = _strahlen(t, u, dx, nn, 2)
    if undicht:
        ix, _ = _strahlen(t, u, dx, nn, 0)
        iy, _ = _strahlen(t, u, dx, nn, 1)
        innen = ((innen + ix + iy) >= 2).astype(np.uint8)
    d = _abstand(t, u, dx, nn, band)
    haut = d < 0.5
    frei = _fluten((innen.astype(bool) | haut).astype(np.uint8)).astype(bool)
    kern = innen.astype(bool)
    # von außen erreichbar = Luft; Hautzellen außerhalb des Körpers zählen nur bei dünnen Teilen als fest
    from scipy import ndimage
    hohl = ~(frei | haut | kern)
    fest = kern | hohl
    if mindestdicke:
        nahe_kern = ndimage.binary_dilation(kern, ndimage.generate_binary_structure(3, 3))
        fest |= haut & ~nahe_kern
        # Haut von undichten Schalen, hinter der ein Hohlraum liegt
        fest |= haut & ndimage.binary_dilation(hohl)
    sdf = np.where(fest, -d, d).astype(np.float32)
    # künstlich verdickte Zellen: Wand in Zellmitte annehmen
    sdf[fest & ~kern] = np.minimum(sdf[fest & ~kern], -0.25)
    return fest, sdf
