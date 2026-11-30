#!/usr/bin/env python3
"""Vergleicht die Masken des Boniturmodells mit den Helios-Labels.

Eingabe-Ordner (je Szene NN):  szene_NN_label.png (Wahrheit, Klassen siehe
generate_scenes.py) und szene_NN.bonitur.mask.png (Vorhersage von bonitur.py,
0 Boden, 1 Beikraut, 2 Kultur, 3 Stamm, 4 Hindernis, 255 unbekannt).

Ausgabe: auswertung.json und auswertung.md mit der Verwechslungsmatrix
(wahre Klasse x vorhergesagte Klasse) und der Frage, ob Gras und
Ackerwinde unterschieden werden.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

TRUE = {1: "boden", 2: "gras", 3: "ackerwinde", 4: "baum"}
PRED = {0: "boden", 1: "beikraut", 2: "kultur", 3: "stamm", 4: "hindernis", 255: "unbekannt"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    a = ap.parse_args()
    d = Path(a.folder)
    conf = np.zeros((len(TRUE), len(PRED)), dtype=np.int64)
    per_image = []
    keys = list(PRED)
    for lab_path in sorted(d.glob("szene_*_label.png")):
        name = lab_path.name.replace("_label.png", "")
        mask_path = d / f"{name}.bonitur.mask.png"
        if not mask_path.exists():
            continue
        lab = np.array(Image.open(lab_path))
        pred = np.array(Image.open(mask_path).resize(lab.shape[::-1], Image.NEAREST))
        c = np.zeros_like(conf)
        for i, t in enumerate(TRUE):
            sel = pred[lab == t]
            for j, p in enumerate(keys):
                c[i, j] = int((sel == p).sum())
        conf += c
        valid = lab > 0
        bind_true = float((lab == 3).sum() / max((lab > 0).sum(), 1) * 100)
        weed_pred = float(((pred == 1) & valid).sum() / max(valid.sum(), 1) * 100)
        per_image.append(dict(szene=name, winde_wahr_prozent=round(bind_true, 2),
                              modell_beikraut_prozent=round(weed_pred, 2)))
    rows = conf / np.maximum(conf.sum(1, keepdims=True), 1) * 100
    out = dict(klassen_wahr=list(TRUE.values()), klassen_vorhergesagt=list(PRED.values()),
               pixel=conf.tolist(), zeilenprozent=np.round(rows, 1).tolist(), pro_bild=per_image)
    (d / "auswertung.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    lines = ["| wahr \\ Modell | " + " | ".join(PRED.values()) + " |", "|---|" + "---|" * len(PRED)]
    for i, t in enumerate(TRUE.values()):
        lines.append(f"| {t} | " + " | ".join(f"{v:.1f} %" for v in rows[i]) + " |")
    lines += ["", "| Szene | Winde wahr (% der Bildfläche) | Modell: Beikraut (%) |", "|---|---|---|"]
    lines += [f"| {r['szene']} | {r['winde_wahr_prozent']} | {r['modell_beikraut_prozent']} |" for r in per_image]
    (d / "auswertung.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
