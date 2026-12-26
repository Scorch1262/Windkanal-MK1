"""Fertige Netze großer STEP-Dateien aufheben: dieselbe Datei öffnet sich beim nächsten Mal in etwa einer Sekunde."""
from __future__ import annotations

import hashlib
import os

import numpy as np

STAND = "2"                    # erhöhen, wenn sich das Einlesen ändert. 1: Dateien aus SolidWorks konnten unvollständig sein
PLATZ = 1_500_000_000          # Zeichen für alle gemerkten Netze zusammen
ordner = ""                    # setzt das Programm beim Start; leer = nichts merken
_FELDER = ("dreiecke", "koerper", "volumen", "schwerpunkte", "zylinder")


def schluessel(pfad: str) -> str:
    """Fingerabdruck des Inhalts. Name, Ort und Datum der Datei spielen keine Rolle."""
    h = hashlib.blake2b(STAND.encode(), digest_size=16)
    with open(pfad, "rb") as f:
        while teil := f.read(1 << 22):
            h.update(teil)
    return h.hexdigest()


def holen(k: str) -> dict | None:
    datei = os.path.join(ordner, k + ".npz")
    if not ordner or not os.path.isfile(datei):
        return None
    try:
        with np.load(datei) as d:
            aus = {x: d[x] for x in _FELDER}
        os.utime(datei)                          # zuletzt benutzte bleiben am längsten
        aus["dreiecke"] = aus["dreiecke"].astype(np.float64)
        return aus
    except Exception:  # noqa: BLE001  (beschädigt oder unvollständig: neu einlesen)
        return None


def ablegen(k: str, m):
    if not ordner:
        return
    try:
        os.makedirs(ordner, exist_ok=True)
        ziel = os.path.join(ordner, k + ".npz")
        with open(ziel + ".tmp", "wb") as f:
            np.savez(f, dreiecke=m.dreiecke.astype(np.float32), **{x: getattr(m, x) for x in _FELDER[1:]})
        os.replace(ziel + ".tmp", ziel)
        dateien = sorted((os.path.join(ordner, x) for x in os.listdir(ordner)), key=os.path.getmtime, reverse=True)
        summe = 0
        for d in dateien:
            summe += os.path.getsize(d)
            if summe > PLATZ and d != ziel:
                os.remove(d)
    except OSError:                              # voller Datenträger o. ä. darf das Laden nicht stören
        pass
