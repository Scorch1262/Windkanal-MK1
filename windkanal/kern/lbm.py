"""Räumliche Strömungssimulation (Lattice-Boltzmann, D3Q19) um das ganze Flugzeug.

Regularisiertes Stoßmodell mit Smagorinsky-Wirbelviskosität, gekrümmte Wände mit Interpolation
(Bouzidi) und teilweisem Gleiten: Die echte Grenzschicht ist viel dünner als eine Zelle, eine
Haftbedingung würde sie künstlich aufdicken. Am Rand des Rechengebiets wird die Fernfeldströmung
aus dem Wirbelgitter vorgegeben, deshalb genügt ein kleines Gebiet um das Modell.
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

C = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
              [1, 1, 0], [-1, -1, 0], [1, 0, 1], [-1, 0, -1], [0, 1, 1], [0, -1, -1],
              [1, -1, 0], [-1, 1, 0], [1, 0, -1], [-1, 0, 1], [0, 1, -1], [0, -1, 1]], np.int64)
W = np.array([1 / 3] + [1 / 18] * 6 + [1 / 36] * 12, np.float32)
GEGEN = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17], np.int64)
SPIEGEL_Y = np.array([int(np.nonzero((C == c * [1, -1, 1]).all(1))[0][0]) for c in C], np.int64)
CF = C.astype(np.float32)


@njit(cache=True, nogil=True, fastmath=True, error_model="numpy", inline="always")
def _feq(q, r, u, v, w, c, wg):
    """Gleichgewicht abzüglich Gewicht (r = Dichteabweichung)."""
    cu = 3.0 * (c[q, 0] * u + c[q, 1] * v + c[q, 2] * w)
    return wg[q] * (r + (1.0 + r) * (cu + 0.5 * cu * cu - 1.5 * (u * u + v * v + w * w)))


@njit(cache=True, nogil=True, parallel=True, fastmath=True, error_model="numpy")
def schritt(f, g, tau0, csm, sr_x, su_x, sy, su_y, sz, su_z, fern, m, speichern):
    """Ein Zeitschritt: strömen (aus f) und stoßen (nach g). m: (4, nx, ny, nz) Dichte und Geschwindigkeit.

    In den Randzonen (sr_x, su_x, sy, su_y, sz, su_z > 0; sr = Druck, su = Geschwindigkeit) wird die Lösung sanft an das Fernfeld ``fern`` herangeführt.
    Das schluckt Schallwellen, die sonst zwischen den Wänden hin- und herlaufen.
    """
    _, nx, ny, nz = f.shape
    n = nz - 2
    c18 = np.float32(18.0 * np.sqrt(2.0) * csm * csm)
    ein, halb = np.float32(1.0), np.float32(0.5)
    dritt = np.float32(1.0 / 3.0)
    for i in prange(1, nx - 1):
        b = np.empty((19, n), np.float32)
        r = np.empty(n, np.float32)
        u = np.empty(n, np.float32)
        v = np.empty(n, np.float32)
        w = np.empty(n, np.float32)
        xx = np.empty(n, np.float32)
        yy = np.empty(n, np.float32)
        zz = np.empty(n, np.float32)
        xy = np.empty(n, np.float32)
        xz = np.empty(n, np.float32)
        yz = np.empty(n, np.float32)
        t = np.empty(n, np.float32)
        e = np.empty(n, np.float32)
        xxy = np.empty(n, np.float32)
        yyx = np.empty(n, np.float32)
        xxz = np.empty(n, np.float32)
        zzx = np.empty(n, np.float32)
        yyz = np.empty(n, np.float32)
        zzy = np.empty(n, np.float32)
        for j in range(1, ny - 1):
            for q in range(19):
                z0 = 1 - C[q, 2]
                quelle = f[q, i - C[q, 0], j - C[q, 1]]
                ziel = b[q]
                for k in range(n):
                    ziel[k] = quelle[z0 + k]
            _summe(b, r, u, v, w, xx, yy, zz, xy, xz, yz, n)
            for k in range(n):
                rho = ein + r[k]
                iv = ein / rho
                u[k] *= iv
                v[k] *= iv
                w[k] *= iv
            a_r, a_u = max(sr_x[i], sy[j]), max(su_x[i], su_y[j])
            for k in range(n):
                rho = ein + r[k]
                xx[k] -= rho * u[k] * u[k]
                yy[k] -= rho * v[k] * v[k]
                zz[k] -= rho * w[k] * w[k]
            for k in range(n):
                rho = ein + r[k]
                xy[k] -= rho * u[k] * v[k]
                xz[k] -= rho * u[k] * w[k]
                yz[k] -= rho * v[k] * w[k]
            for k in range(n):
                sk = sz[k + 1]
                if a_r + sk <= 0:
                    continue
                ar, au = max(a_r, sk), max(a_u, su_z[k + 1])
                r[k] += ar * (fern[0, i, j, k + 1] - r[k])
                u[k] += au * (fern[1, i, j, k + 1] - u[k])
                v[k] += au * (fern[2, i, j, k + 1] - v[k])
                w[k] += au * (fern[3, i, j, k + 1] - w[k])
                xx[k] *= ein - ar
                yy[k] *= ein - ar
                zz[k] *= ein - ar
                xy[k] *= ein - ar
                xz[k] *= ein - ar
                yz[k] *= ein - ar
            # nur der deviatorische Anteil überlebt den Stoß: hohe Volumenviskosität dämpft Schall und Gitterrauschen
            for k in range(n):
                sp = (xx[k] + yy[k] + zz[k]) * dritt
                xx[k] -= sp
                yy[k] -= sp
                zz[k] -= sp
            for k in range(n):
                p2 = xx[k] * xx[k] + yy[k] * yy[k] + zz[k] * zz[k] + np.float32(2.0) * (
                    xy[k] * xy[k] + xz[k] * xz[k] + yz[k] * yz[k])
                t0 = tau0
                te = halb * (t0 + np.sqrt(t0 * t0 + c18 * np.sqrt(p2)))
                t[k] = np.float32(4.5) * (ein - ein / te)
            for k in range(n):
                e[k] = np.float32(1.5) * (u[k] * u[k] + v[k] * v[k] + w[k] * w[k])
                xx[k] = t[k] * (xx[k])
                yy[k] = t[k] * (yy[k])
                zz[k] = t[k] * (zz[k])
                xy[k] *= np.float32(2.0) * t[k]
                xz[k] *= np.float32(2.0) * t[k]
                yz[k] *= np.float32(2.0) * t[k]
            neun, zwei = np.float32(9.0), np.float32(2.0)
            for k in range(n):                              # Anteile dritter Ordnung (rekursive Regularisierung)
                rho = neun * (ein + r[k])
                xxy[k] = rho * u[k] * u[k] * v[k] + zwei * (u[k] * xy[k] + v[k] * xx[k])
                yyx[k] = rho * v[k] * v[k] * u[k] + zwei * (v[k] * xy[k] + u[k] * yy[k])
            for k in range(n):
                rho = neun * (ein + r[k])
                xxz[k] = rho * u[k] * u[k] * w[k] + zwei * (u[k] * xz[k] + w[k] * xx[k])
                zzx[k] = rho * w[k] * w[k] * u[k] + zwei * (w[k] * xz[k] + u[k] * zz[k])
            for k in range(n):
                rho = neun * (ein + r[k])
                yyz[k] = rho * v[k] * v[k] * w[k] + zwei * (v[k] * yz[k] + w[k] * yy[k])
                zzy[k] = rho * w[k] * w[k] * v[k] + zwei * (w[k] * yz[k] + v[k] * zz[k])
            _verteilen(g, i, j, r, u, v, w, xx, yy, zz, xy, xz, yz, e, xxy, yyx, xxz, zzx, yyz, zzy, n)
            if speichern:
                for k in range(n):
                    m[0, i, j, k + 1] = r[k]
                    m[1, i, j, k + 1] = u[k]
                    m[2, i, j, k + 1] = v[k]
                    m[3, i, j, k + 1] = w[k]


@njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _summe(b, r, u, v, w, xx, yy, zz, xy, xz, yz, n):
    for k in range(n):
        r[k] = b[0, k] + b[1, k] + b[2, k] + b[3, k] + b[4, k] + b[5, k] + b[6, k]
    for k in range(n):
        u[k] = b[1, k] - b[2, k]
        xx[k] = b[1, k] + b[2, k]
    for k in range(n):
        v[k] = b[3, k] - b[4, k]
        yy[k] = b[3, k] + b[4, k]
    for k in range(n):
        w[k] = b[5, k] - b[6, k]
        zz[k] = b[5, k] + b[6, k]
    for k in range(n):
        s, d = b[7, k] + b[8, k], b[7, k] - b[8, k]
        s2, d2 = b[13, k] + b[14, k], b[13, k] - b[14, k]
        r[k] += s + s2
        u[k] += d + d2
        v[k] += d - d2
        xx[k] += s + s2
        yy[k] += s + s2
        xy[k] = s - s2
    for k in range(n):
        s, d = b[9, k] + b[10, k], b[9, k] - b[10, k]
        s2, d2 = b[15, k] + b[16, k], b[15, k] - b[16, k]
        r[k] += s + s2
        u[k] += d + d2
        w[k] += d - d2
        xx[k] += s + s2
        zz[k] += s + s2
        xz[k] = s - s2
    for k in range(n):
        s, d = b[11, k] + b[12, k], b[11, k] - b[12, k]
        s2, d2 = b[17, k] + b[18, k], b[17, k] - b[18, k]
        r[k] += s + s2
        v[k] += d + d2
        w[k] += d - d2
        yy[k] += s + s2
        zz[k] += s + s2
        yz[k] = s - s2


@njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _verteilen(g, i, j, r, u, v, w, xx, yy, zz, xy, xz, yz, e, xxy, yyx, xxz, zzx, yyz, zzy, n):
    w0, w1, w2 = np.float32(1 / 3), np.float32(1 / 18), np.float32(1 / 36)
    ein, drei, h45 = np.float32(1), np.float32(3), np.float32(4.5)
    z = g[0, i, j]
    for k in range(n):
        z[k + 1] = w0 * (r[k] - (ein + r[k]) * e[k])
    # Achsrichtungen
    for a in range(3):
        uu = u if a == 0 else (v if a == 1 else w)
        pp = xx if a == 0 else (yy if a == 1 else zz)
        d1 = yyx if a == 0 else (xxy if a == 1 else xxz)
        d2 = zzx if a == 0 else (zzy if a == 1 else yyz)
        p, m = g[1 + 2 * a, i, j], g[2 + 2 * a, i, j]
        for k in range(n):
            rho = ein + r[k]
            s = r[k] + rho * (h45 * uu[k] * uu[k] - e[k]) + pp[k]
            d = rho * drei * uu[k] - d1[k] - d2[k]
            p[k + 1] = w1 * (s + d)
            m[k + 1] = w1 * (s - d)
    # Diagonalen
    for a in range(3):
        if a == 0:
            u1, u2, p1, p2, p12, q1, q2, d1, d2 = u, v, xx, yy, xy, 7, 13, yyx, xxy
        elif a == 1:
            u1, u2, p1, p2, p12, q1, q2, d1, d2 = u, w, xx, zz, xz, 9, 15, zzx, xxz
        else:
            u1, u2, p1, p2, p12, q1, q2, d1, d2 = v, w, yy, zz, yz, 11, 17, zzy, yyz
        p, m = g[q1, i, j], g[q1 + 1, i, j]
        for k in range(n):
            rho = ein + r[k]
            c = u1[k] + u2[k]
            s = r[k] + rho * (h45 * c * c - e[k]) + p1[k] + p2[k] + p12[k]
            d = rho * drei * c + d1[k] + d2[k]
            p[k + 1] = w2 * (s + d)
            m[k + 1] = w2 * (s - d)
        p, m = g[q2, i, j], g[q2 + 1, i, j]
        for k in range(n):
            rho = ein + r[k]
            c = u1[k] - u2[k]
            s = r[k] + rho * (h45 * c * c - e[k]) + p1[k] + p2[k] - p12[k]
            d = rho * drei * c + d1[k] - d2[k]
            p[k + 1] = w2 * (s + d)
            m[k + 1] = w2 * (s - d)


@njit(cache=True, nogil=True, parallel=True, error_model="numpy")
def _schnitte(t, urspr, dx, nr, m):
    """Schneidet jede Gitterverbindung wandnaher Zellen mit den Dreiecken.

    nr: Nummer der wandnahen Zelle oder -1. Liefert Wandabstand je Richtung (2 = kein Schnitt)
    und die gemittelte Wandnormale (zur Zelle hin). So wirken auch Bleche, die dünner als eine Zelle sind.
    """
    nx, ny, nz = nr.shape
    qw = np.full((m, 19), np.float32(2.0))
    nor = np.zeros((m, 3))
    nt = t.shape[0]
    lo = np.empty((nt, 3), np.int64)
    hi = np.empty((nt, 3), np.int64)
    nn = np.empty((nt, 3))
    gr = (nx, ny, nz)
    for i in prange(nt):
        for a in range(3):
            mi, ma = min(t[i, 0, a], t[i, 1, a], t[i, 2, a]), max(t[i, 0, a], t[i, 1, a], t[i, 2, a])
            lo[i, a] = max(0, int(np.floor((mi - urspr[a]) / dx - 1.0)))
            hi[i, a] = min(gr[a] - 1, int(np.ceil((ma - urspr[a]) / dx + 1.0)))
        e1, e2 = t[i, 1] - t[i, 0], t[i, 2] - t[i, 0]
        x, y, z = e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]
        le = np.sqrt(x * x + y * y + z * z)
        nn[i, 0], nn[i, 1], nn[i, 2] = x / le, y / le, z / le
    bloecke = 64
    for bl in prange(bloecke):
        x0, x1 = nx * bl // bloecke, nx * (bl + 1) // bloecke
        for i in range(nt):
            a0, a1 = max(lo[i, 0], x0), min(hi[i, 0], x1 - 1)
            if a1 < a0:
                continue
            n0, n1, n2 = nn[i, 0], nn[i, 1], nn[i, 2]
            ax, ay, az = t[i, 0, 0], t[i, 0, 1], t[i, 0, 2]
            e1x, e1y, e1z = t[i, 1, 0] - ax, t[i, 1, 1] - ay, t[i, 1, 2] - az
            e2x, e2y, e2z = t[i, 2, 0] - ax, t[i, 2, 1] - ay, t[i, 2, 2] - az
            d11, d12, d22 = e1x * e1x + e1y * e1y + e1z * e1z, e1x * e2x + e1y * e2y + e1z * e2z, \
                e2x * e2x + e2y * e2y + e2z * e2z
            det = d11 * d22 - d12 * d12
            if det <= 0:
                continue
            for ix in range(a0, a1 + 1):
                px = urspr[0] + ix * dx - ax
                for iy in range(lo[i, 1], hi[i, 1] + 1):
                    py = urspr[1] + iy * dx - ay
                    for iz in range(lo[i, 2], hi[i, 2] + 1):
                        z = nr[ix, iy, iz]
                        if z < 0:
                            continue
                        pz = urspr[2] + iz * dx - az
                        h0 = n0 * px + n1 * py + n2 * pz
                        if abs(h0) > 1.4143 * dx:
                            continue
                        for q in range(1, 19):
                            dh = (n0 * C[q, 0] + n1 * C[q, 1] + n2 * C[q, 2]) * dx
                            if h0 * dh > 0 or dh == 0:
                                continue
                            f = -h0 / dh
                            if f > 1.0 or f >= qw[z, q]:
                                continue
                            rx, ry, rz = px + f * dx * C[q, 0], py + f * dx * C[q, 1], pz + f * dx * C[q, 2]
                            r1, r2 = rx * e1x + ry * e1y + rz * e1z, rx * e2x + ry * e2y + rz * e2z
                            u, v = (d22 * r1 - d12 * r2) / det, (d11 * r2 - d12 * r1) / det
                            if u < -1e-5 or v < -1e-5 or u + v > 1.00001:
                                continue
                            qw[z, q] = f
                            vz = W[q] if dh < 0 else -W[q]
                            nor[z, 0] += vz * n0
                            nor[z, 1] += vz * n1
                            nor[z, 2] += vz * n2
    return qw, nor


@njit(cache=True, nogil=True)
def _wand_lauf(fest, nr, qw, sym, fuellen, knoten, start, richt, abst, zweite, herk):
    nx, ny, nz = fest.shape
    nk = nv = 0
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                z = nr[i, j, k]
                if fest[i, j, k] or z < 0:
                    continue
                erst = True
                for q in range(1, 19):
                    a, b, c = i + C[q, 0], j + C[q, 1], k + C[q, 2]
                    if b == 0 and sym:                       # Spiegelebene erledigt die Geisterschicht
                        continue
                    if qw[z, q] > 1.0 and not fest[a, b, c]:
                        continue
                    if erst:
                        if fuellen:
                            knoten[nk, 0], knoten[nk, 1], knoten[nk, 2] = i, j, k
                            start[nk] = nv
                            herk[nk] = z
                        nk += 1
                        erst = False
                    if fuellen:
                        d = qw[z, q] if qw[z, q] <= 1.0 else np.float32(0.5)
                        richt[nv] = q
                        abst[nv] = max(d, 0.02)
                        o = GEGEN[q]
                        i2, j2, k2 = i + C[o, 0], j + C[o, 1], k + C[o, 2]
                        zweite[nv] = qw[z, o] > 1.0 and not fest[i2, j2, k2]
                    nv += 1
    if fuellen:
        start[nk] = nv
    return nk, nv


def wandverbindungen(dreiecke, urspr, dx, fest, abstand, sym):
    """Alle Gitterverbindungen, die eine Wand schneiden, mit genauem Wandabstand q (0..1).

    Liefert (knoten, start, richtung, q, zweiter Knoten frei, normalen, eindeutig). „eindeutig“ ist 1 an glatten
    Wänden und geht gegen 0, wo Wände von mehreren Seiten auf eine Zelle treffen (Spalte, Ecken).
    """
    nahe = (~fest) & (np.abs(abstand) < 1.75)
    nr = np.full(fest.shape, -1, np.int64)
    nr[nahe] = np.arange(nahe.sum())
    qw, nor = _schnitte(np.ascontiguousarray(dreiecke, np.float64), np.asarray(urspr, float), dx, nr, int(nahe.sum()))
    leer = [np.zeros((1, 3), np.int64), np.zeros(1, np.int64), np.zeros(1, np.int64), np.zeros(1, np.float32),
            np.zeros(1, np.bool_), np.zeros(1, np.int64)]
    nk, nv = _wand_lauf(fest, nr, qw, sym, False, *leer)
    k, s, r, a, w, h = (np.zeros((nk, 3), np.int64), np.zeros(nk + 1, np.int64), np.zeros(nv, np.int64),
                        np.zeros(nv, np.float32), np.zeros(nv, np.bool_), np.zeros(nk, np.int64))
    _wand_lauf(fest, nr, qw, sym, True, k, s, r, a, w, h)
    n = nor[h]
    le = np.linalg.norm(n, axis=1, keepdims=True)
    summe = np.add.reduceat(W[r], s[:-1]) if nk else np.zeros(0)
    eindeutig = np.clip(le[:, 0] / np.maximum(summe, 1e-9), 0, 1)
    return k, s, r, a, w, (n / np.maximum(le, 1e-9)).astype(np.float32), eindeutig


@njit(cache=True, nogil=True, parallel=True, fastmath=True, error_model="numpy")
def waende(f, kn, st, ri, qa, zw, nor, gleit, umax, wert, kraft):
    """Rückwurf an den Wänden (Bouzidi, mit Wandgeschwindigkeit).

    Die neuen Werte kommen genau dorthin, wo die Wandzelle sie im nächsten Strömungsschritt abholt.
    Erst alles berechnen, dann schreiben: Bei dünnen Blechen liegen auf beiden Seiten Luftzellen.
    kraft: (n_knoten, 3) übertragener Impuls je Wandknoten.
    """
    for n in prange(len(kn)):
        i, j, k = kn[n, 0], kn[n, 1], kn[n, 2]
        r = u = v = w = np.float32(0)
        for q in range(19):
            x = f[q, i, j, k]
            r += x
            u += CF[q, 0] * x
            v += CF[q, 1] * x
            w += CF[q, 2] * x
        rho = 1 + r
        u, v, w = u / rho, v / rho, w / rho
        un = u * nor[n, 0] + v * nor[n, 1] + w * nor[n, 2]
        s = gleit[n]
        t = np.sqrt(u * u + v * v + w * w)
        if t > umax:
            s *= umax / t
        uw, vw, ww = s * (u - un * nor[n, 0]), s * (v - un * nor[n, 1]), s * (w - un * nor[n, 2])
        fx = fy = fz = np.float32(0)
        for e in range(st[n], st[n + 1]):
            q = ri[e]
            d = qa[e]
            o = GEGEN[q]
            aus = f[q, i, j, k]
            cu = CF[q, 0] * uw + CF[q, 1] * vw + CF[q, 2] * ww
            if d >= 0.5:
                x = aus / (2 * d) + (1 - 1 / (2 * d)) * f[o, i, j, k] - 3 / d * W[q] * rho * cu
            elif zw[e]:
                x = 2 * d * aus + (1 - 2 * d) * f[q, i - C[q, 0], j - C[q, 1], k - C[q, 2]] - 6 * W[q] * rho * cu
            else:
                x = aus - 6 * W[q] * rho * cu
            wert[e] = x
            p = aus + x
            fx += CF[q, 0] * p
            fy += CF[q, 1] * p
            fz += CF[q, 2] * p
        kraft[n, 0], kraft[n, 1], kraft[n, 2] = fx, fy, fz
    for n in prange(len(kn)):
        i, j, k = kn[n, 0], kn[n, 1], kn[n, 2]
        for e in range(st[n], st[n + 1]):
            q = ri[e]
            f[GEGEN[q], i + C[q, 0], j + C[q, 1], k + C[q, 2]] = wert[e]


@njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _rand_zelle(f, i, j, k, a, b, c, ur, dichte, rr):
    """Setzt Randzelle (i,j,k) aus der Nachbarzelle (a,b,c) mit Sollgeschwindigkeit bzw. Solldichte."""
    r = u = v = w = np.float32(0)
    for q in range(19):
        x = f[q, a, b, c]
        r += x
        u += CF[q, 0] * x
        v += CF[q, 1] * x
        w += CF[q, 2] * x
    u, v, w = u / (1 + r), v / (1 + r), w / (1 + r)
    if dichte:
        u1, v1, w1, r1 = u, v, w, rr
    else:
        u1, v1, w1, r1 = ur[0], ur[1], ur[2], r
    for q in range(19):
        f[q, i, j, k] = f[q, a, b, c] - _feq(q, r, u, v, w, CF, W) + _feq(q, r1, u1, v1, w1, CF, W)


@njit(cache=True, nogil=True, parallel=True, fastmath=True, error_model="numpy")
def raender(f, uxa, uxe, uya, uye, uza, uze, rxe, sym, hinten_offen=True, rza=None):
    """Randschichten: Einlauf, Seiten, oben/unten = Fernfeld; hinten = Druck (offen).

    rza: Dichte am unteren Rand; damit ist auch er offen (Abwind von Rotoren)."""
    _, nx, ny, nz = f.shape
    for ii in prange(nx):
        i = np.int64(ii)
        a = min(max(i, 1), nx - 2)
        for j in range(ny):
            b = min(max(j, 1), ny - 2)
            if i == 0 or i == nx - 1:
                for k in range(nz):
                    c = min(max(k, 1), nz - 2)
                    _rand_zelle(f, i, j, k, a, b, c, uxa[j, k] if i == 0 else uxe[j, k], i > 0 and hinten_offen, rxe[j, k])
            else:
                if j == ny - 1 or (j == 0 and not sym):
                    for k in range(nz):
                        c = min(max(k, 1), nz - 2)
                        _rand_zelle(f, i, j, k, a, b, c, uye[i, k] if j > 0 else uya[i, k], False, np.float32(0))
                else:
                    if j == 0:
                        continue
                    if rza is None:
                        _rand_zelle(f, i, j, 0, a, b, 1, uza[i, j], False, np.float32(0))
                    else:
                        _rand_zelle(f, i, j, 0, a, b, 1, uza[i, j], True, rza[i, j])
                    _rand_zelle(f, i, j, nz - 1, a, b, nz - 2, uze[i, j], False, np.float32(0))
    if sym:
        for i in prange(nx):
            for q in range(19):
                p = SPIEGEL_Y[q]
                for k in range(nz):
                    f[q, i, 0, k] = f[p, i, 1, k]


@njit(cache=True, nogil=True, parallel=True, fastmath=True, error_model="numpy")
def rotorkraft(f, zellen, du):
    """Wirkscheibe: gibt der Luft in den Zellen der Propellerebene je Schritt den Impuls du mit."""
    for n in prange(len(zellen)):
        i, j, k = zellen[n, 0], zellen[n, 1], zellen[n, 2]
        r = u = v = w = np.float32(0)
        for q in range(19):
            x = f[q, i, j, k]
            r += x
            u += CF[q, 0] * x
            v += CF[q, 1] * x
            w += CF[q, 2] * x
        u, v, w = u / (1 + r), v / (1 + r), w / (1 + r)
        a, b, c = u + du[n, 0], v + du[n, 1], w + du[n, 2]
        for q in range(19):
            f[q, i, j, k] += _feq(q, r, a, b, c, CF, W) - _feq(q, r, u, v, w, CF, W)


@njit(cache=True, nogil=True, parallel=True, fastmath=True, error_model="numpy")
def anfang(f, u):
    _, nx, ny, nz = f.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                a, b, c = u[0, i, j, k], u[1, i, j, k], u[2, i, j, k]
                for q in range(19):
                    f[q, i, j, k] = _feq(q, np.float32(0), a, b, c, CF, W)


@njit(cache=True, nogil=True, parallel=True)
def feste_ruhig(f, zellen):
    """Verhindert, dass sich in festen Zellen unbrauchbare Werte aufschaukeln."""
    for n in prange(len(zellen)):
        i, j, k = zellen[n]
        for q in range(19):
            f[q, i, j, k] = 0.0


@njit(cache=True, nogil=True, parallel=True, fastmath=True)
def aufsummieren(s, m):
    _, nx, ny, nz = m.shape
    for i in prange(nx):
        for q in range(4):
            for j in range(ny):
                for k in range(nz):
                    s[q, i, j, k] += m[q, i, j, k]


# ------------------------------------------------------------------------ Start vom Boden
@njit(cache=True, nogil=True, parallel=True, fastmath=True, error_model="numpy")
def fernfeld_start(fern, s, q, wind, w, a, u0, d):
    """Fernfeld in den Randzonen (d Zellen): Anströmung + Sog der Propeller (s, mal w) + Verdrängung (q, mal a)."""
    _, nx, ny, nz = fern.shape
    ruhe = np.float32(wind[0]**2 + wind[1]**2 + wind[2]**2)
    p = np.float32(1.5 * u0 * u0)
    for i in prange(nx):
        for j in range(ny):
            rand = i < d or i >= nx - d or j < d or j >= ny - d
            for k in range(nz):
                if not rand and d <= k < nz - d:
                    continue
                x = np.float32(wind[0]) + w * s[0, i, j, k] + a * q[0, i, j, k]
                y = np.float32(wind[1]) + w * s[1, i, j, k] + a * q[1, i, j, k]
                z = np.float32(wind[2]) + w * s[2, i, j, k] + a * q[2, i, j, k]
                fern[0, i, j, k] = p * (ruhe - x * x - y * y - z * z)
                fern[1, i, j, k], fern[2, i, j, k], fern[3, i, j, k] = u0 * x, u0 * y, u0 * z


@njit(cache=True, nogil=True, parallel=True, fastmath=True, error_model="numpy")
def raender_start(f, fern, sym, offen):
    """Randschichten beim Start: oben Zuströmung, unten und hinten Druck; vorn und seitlich Druck (offen) oder Zuströmung."""
    _, nx, ny, nz = f.shape
    for ii in prange(nx):
        i = np.int64(ii)
        a = min(max(i, 1), nx - 2)
        for j in range(ny):
            b = min(max(j, 1), ny - 2)
            if i == 0 or i == nx - 1:
                druck = i > 0 or offen
                for k in range(nz):
                    _rand_zelle(f, i, j, k, a, b, min(max(k, 1), nz - 2), fern[1:, i, j, k], druck, fern[0, i, j, k])
            elif j == ny - 1 or (j == 0 and not sym):
                for k in range(nz):
                    _rand_zelle(f, i, j, k, a, b, min(max(k, 1), nz - 2), fern[1:, i, j, k], offen, fern[0, i, j, k])
            elif j > 0:
                _rand_zelle(f, i, j, 0, a, b, 1, fern[1:, i, j, 0], True, fern[0, i, j, 0])
                _rand_zelle(f, i, j, nz - 1, a, b, nz - 2, fern[1:, i, j, nz - 1], False, np.float32(0))
    if sym:
        for i in prange(nx):
            for q in range(19):
                p = SPIEGEL_Y[q]
                for k in range(nz):
                    f[q, i, 0, k] = f[p, i, 1, k]


@njit(cache=True, nogil=True, parallel=True, fastmath=True, error_model="numpy")
def boden(f, k0, u):
    """Boden als Wand mit der Geschwindigkeit u in der Schicht k0; darunter ruht die Luft."""
    _, nx, ny, _ = f.shape
    for i in prange(nx):
        for j in range(ny):
            _rand_zelle(f, i, j, k0, i, j, k0 + 1, u, False, np.float32(0))
            for k in range(k0):
                for q in range(19):
                    f[q, i, j, k] = _feq(q, np.float32(0), u[0], u[1], u[2], CF, W)


@njit(cache=True, nogil=True, parallel=True, fastmath=True, error_model="numpy")
def umrechnen(f, k, alt, neu):
    """Wechselt das Bezugssystem: Alle Luft bekommt die geänderte Fluggeschwindigkeit, Störungen werden mit k umgerechnet.

    alt, neu: ungestörte Anströmung vorher und nachher (Gittereinheiten). k: alte durch neue Bezugsgeschwindigkeit.
    Das entspricht der Trägheitskraft in einem beschleunigten Bezugssystem und wirkt überall gleichzeitig.
    """
    _, nx, ny, nz = f.shape
    kk = k * k
    for i in prange(nx):
        r = np.empty(nz, np.float32)
        u = np.empty(nz, np.float32)
        v = np.empty(nz, np.float32)
        w = np.empty(nz, np.float32)
        for j in range(ny):
            r[:] = 0
            u[:] = 0
            v[:] = 0
            w[:] = 0
            for q in range(19):
                a, b, c = CF[q, 0], CF[q, 1], CF[q, 2]
                x = f[q, i, j]
                for n in range(nz):
                    r[n] += x[n]
                    u[n] += a * x[n]
                    v[n] += b * x[n]
                    w[n] += c * x[n]
            for n in range(nz):
                iv = 1 / (1 + r[n])
                u[n] *= iv
                v[n] *= iv
                w[n] *= iv
            for q in range(19):
                x = f[q, i, j]
                for n in range(nz):
                    x[n] = k * (x[n] - _feq(q, r[n], u[n], v[n], w[n], CF, W)) + _feq(
                        q, kk * r[n], k * (u[n] - alt[0]) + neu[0], k * (v[n] - alt[1]) + neu[1], k * (w[n] - alt[2]) + neu[2], CF, W)
