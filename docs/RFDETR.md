# RF-DETR-Pflanzenerkennung

Aktiver Detektor: RF-DETR Small, offizielles Paket `rfdetr[train]==1.12.1`.
Small/Medium und dieses Paket sind Apache-2.0-lizenziert; keine Modelle aus
`rfdetr[plus]` verwenden. Die CropAndWeed-Bedingungen gelten weiterhin für
Daten und abgeleitete Modelle. Quellen: https://github.com/roboflow/rf-detr
und https://rfdetr.roboflow.com/learn/train/.

## Installation

Python 3.11 ist verifiziert. Zuerst die treiberkompatiblen
PyTorch-Wheels installieren (verifiziert mit 2.6.0+cu118 / torchvision 0.21.0+cu118), dann:

```bash
python -m pip install -r requirements-rfdetr.txt
python -m pip install -e . --no-deps
python -m pip check
python -m pytest -q
```

Torchmetrics 1.8.2 ist für den neuen RF-DETR-Lightning-Trainer erforderlich.
Die archivierte Baseline behält ihre ursprüngliche Umgebung mit 1.6.3.
## Training und Datenbezug

`configs/rfdetr.yaml` ist eine generische Einklassen-Konfiguration. Für das
Artenmodell werden Klassen/IDs ausschließlich aus der eingefrorenen Konfiguration
des vorigen Versuchs übernommen. Die neuen Dateien entstehen mit:

```bash
python scripts/prepare_rfdetr_run.py --previous /PFAD/ZUM/VORIGEN/LAUF --output /PFAD/ZUM/NEUEN/LAUF
python -m weedanalyzer.training.train_detection --config /PFAD/ZUM/NEUEN/LAUF/configs/rfdetr.yaml
```

Die Pfade im Beispiel sind explizit zu ersetzende CLI-Argumente.

- Training 4.980, Validierung 800 Bilder; identisch zum vorigen Lauf.
- Kalibrierung 733 und Test 1.521 Bilder verbleiben im Manifest, werden **nicht**
  in den RF-DETR-Trainingsordner exportiert. `run_test=False` bleibt verbindlich.
- Echte Boxen als COCO-JSON, Symlinks statt Bildkopien. Keine Masken erzeugt.
- WeedAnalyzer-IDs 1–9 werden durch RF-DETR auf 0–8 abgebildet und beim
  Inferenzexport wieder auf 1–9 zurückgeführt.
- 768 × 768, Batch 8, Akkumulation 2 (effektiver Batch 16), 16 Loader-Prozesse,
  BF16 auf A100, COCO-Initialisierung, EMA, AdamW, Cosine-Scheduler, 60 Epochen,
  Early Stopping nach 12 Validierungen ohne bessere EMA-mAP (min_delta 0).
- Feste Bildgröße; kein Multiscale-/Scale-Jitter. Native CPU-Augmentation ohne
  zusätzliches Albumentations verwendet torchvision-Resize; Inferenz entsprechend
  mit Antialiasing. Diese RF-DETR-Umgebung nicht nachträglich um `[augment]` erweitern.
- Auflösung und Trainingsrezept unterscheiden sich von Faster R-CNN. Ein späterer
  Vergleich ist ein Vergleich der konfigurierten Systeme, keine reine Architekturableitung.

## Artefakte und Wiederaufnahme

`metrics.csv` und TensorBoard enthalten die Lernkurve, `last.ckpt` vollständigen
Lightning-Zustand einschließlich Optimizer und Scheduler. Beste native Gewichte:
`checkpoint_best_ema.pth` / `checkpoint_best_total.pth`. Zusätzliche periodische
Checkpointarchive sind durch Intervall > Epochenzahl deaktiviert, um Speicher zu sparen.

```bash
python -m weedanalyzer.training.train_detection --config /PFAD/ZUM/LAUF/configs/rfdetr.yaml --resume /PFAD/ZUM/LAUF/detector/last.ckpt
```

Nach Trainingsende wird der beste native Checkpoint als `best.pt` in das gemeinsame
WeedAnalyzer-Format exportiert. Danach funktionieren `weedanalyzer.inference.plants`,
`weedanalyzer.evaluation.calibrate`, `weedanalyzer.evaluation.evaluate` und das Boniturmodul
mit RF-DETR. Bestehende Faster-R-CNN-Checkpoints bleiben lesbar.
Fine-Tuning verwendet `weedanalyzer.training.finetune --task detection` mit identischer
Arten-ID-Zuordnung; geänderte Artenlisten benötigen eine explizite Kopf-Migration.

Der Launcher `scripts/run_rfdetr_pipeline.py` führt RF-DETR, Kalibrierung, Test,
anschließend die unabhängige U-Net-Deckungsgradkomponente einschließlich Kalibrierung
und Test aus. Fehler führen zu `stage: failed`; kein automatischer Neustart nach
Reboot oder Fehler. Es gibt keine Schutzgarantie gegen fremde GPU-Prozesse.

## Start der Pipeline

```bash
cd /PFAD/ZUM/PROJEKT
PYTHONPATH=src python scripts/run_rfdetr_pipeline.py \
  --run /PFAD/ZUM/LAUFVERZEICHNIS --skip-smoke
```

Dieser Befehl zeigt den fachlichen Aufruf; bei bereits laufendem Prozess nicht
nochmals ausführen. `pipeline.pid` und `pipeline_status.json` identifizieren ihn.
Für einen neuen Versuch zuerst ein neues Laufverzeichnis erzeugen. Der Prozess
startet nach Fehlern nicht selbst neu. Exakte transitive Bibliotheksversionen
stehen in `pip-freeze.txt` des Laufarchivs.
