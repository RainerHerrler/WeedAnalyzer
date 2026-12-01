# WeedAnalyzer – KI-Bonitur von Beikraut im Baumstreifen

## Worum geht es?

In Obstanlagen wächst unter den Bäumen, im **Baumstreifen**, Beikraut, das mit den Bäumen um Wasser und Nährstoffe konkurriert. Es wird mechanisch gehackt, oft mehrmals pro Saison. Wann sich ein Hackgang lohnt, entscheidet heute der Mensch per Augenschein (**Bonitur**: Schätzung des Beikrautanteils). Das kostet Arbeitszeit, ist subjektiv und fehlt dort, wo ein Roboter selbstständig fahren soll.

Dieses Projekt ist eine **Vorstudie** zu einer automatischen, bildbasierten Bonitur: Aus einem RGB-Foto des Baumstreifens soll das System berechnen, wie viel Prozent der Fläche mit Beikraut bedeckt sind, dazu Pflanzen erkennen und die Sicherheit der Aussage angeben. Daraus könnte später eine Handlungsempfehlung („jetzt hacken oder warten") entstehen. Es ist die Vorarbeit zu einem geplanten Forschungsvorhaben zur robotergestützten Unkrautregulierung. Der Code ist offen (MIT), Daten und trainierte Modelle sind es aus Lizenzgründen nicht.

## Wichtigste Ergebnisse (Stand 24.11.2026)

Training und Test auf dem öffentlichen Datensatz **CropAndWeed** (Acker, Reihenkulturen), gruppenweise getrennte Splits, Test auf 1.521 Bildern, die nie zum Training oder zur Kalibrierung dienten.

| Aufgabe | Modell | Ergebnis auf dem Test |
|---|---|---|
| Deckungsgrad (Segmentierung) | U-Net / ResNet18 | Fehler **0,33** Prozentpunkte, Beikraut-IoU 0,727 |
| Deckungsgrad (Segmentierung) | SegFormer MiT-B1 | Fehler **0,28** Prozentpunkte, Beikraut-IoU 0,740 |
| Pflanzenerkennung (Detektion) | RF-DETR Small | mAP@[.50:.95] **32,1 %**, Recall 0,41 |

**Einordnung:**
- Die Beikraut-Deckung liegt in den Daten im Mittel bei nur 1,87 %. Ein Modell, das immer „kein Beikraut" meldet, hätte etwa 1,87 Prozentpunkte Fehler. Die Segmentierung ist damit rund fünfmal besser.
- **SegFormer gegen U-Net:** nur ein schwacher Vorteil (Differenz 0,049 Prozentpunkte, Konfidenzintervall [0,003; 0,103]). Bei hoher Deckung (ab 10 %) ist das U-Net besser. Eine Architekturüberlegenheit ist nicht belegt: ein Trainingslauf, unterschiedliche Trainingsrezepte, SegFormer endete am Epochenlimit.
- **Schwachstellen:** Bei hoher Deckung (ab 10 %) steigt der Fehler auf rund 1,8 Prozentpunkte, der größte Einzelfehler liegt bei 20,5 Prozentpunkten. Die Detektion findet nur etwa 41 % der Pflanzen und zählt im Schnitt 3,3 Objekte pro Bild zu wenig. Für Pflanzenzahlen je Quadratmeter reicht sie nicht.

### Beispielausgabe

![Beispielausgabe der Bonitur: Eingangsbild, Vorhersage, Überlagerung](docs/images/bonitur_beispiel.png)

*Ausgabe des SegFormer-Modells (ohne Nachtraining) auf einem Bild einer Apfelbaumreihe: links das Eingangsbild, in der Mitte die Vorhersage (braun Boden, grün Beikraut, gelb Kultur, hier Gras und Bäume), rechts die Überlagerung. **Das Eingangsbild ist KI-generiert** und kein Feldfoto, die Ausgabe ist daher nur eine Illustration der Pipeline und keine Validierung.*

## Was diese Ergebnisse nicht zeigen

- **Keine Validierung im Baumstreifen.** CropAndWeed zeigt Ackerkulturen aus der Vogelperspektive. Baumstreifen haben Stämme, Pfähle, Mulch, Gras und eine andere Kameraperspektive. Die Zahlen belegen die Funktionsfähigkeit der Pipeline, nicht die Eignung für den Anwendungsfall.
- **Eigene Daten fehlen noch.** Fotos aus Obstanlagen, die den Fall abbilden, werden im geplanten Vorhaben erhoben. Ein Fine-Tuning-Weg dafür ist vorbereitet.
- **Nur Vorstudie.** Trainierte Modelle stammen aus nichtkommerziellen Daten und werden nicht veröffentlicht, siehe [THIRD_PARTY.md](THIRD_PARTY.md).

## Vorwissen der THWS

Die Technische Hochschule Würzburg-Schweinfurt (THWS) baut für dieses Vorhaben auf Vorwissen in der Bildverarbeitung in der Landwirtschaft und in der Datengenerierung auf:

- **Bildverarbeitung in der Landwirtschaft:** Ein aktuelles Promotionsprojekt untersucht die KI-gestützte Segmentierung von Pflanzzeilen in Weinbergen aus Satellitenbildern (Patil et al. 2026). Diese Vorarbeit liefert Erfahrungen zur Auswertung von Bilddaten und zur Erkennung landwirtschaftlicher Reihenstrukturen.
- **Vorstudie WeedAnalyzer (dieses Repository):** Die Erkennung von Pflanzen im Baumstreifen wurde mit Standardmethoden erprobt. Auf den Referenzdaten lässt sich der Deckungsgrad gut bestimmen und einzelne Pflanzen lassen sich klassifizieren. Schwierigkeiten bestehen vor allem bei der Bestimmung der Pflanzenzahl bei hohem Deckungsgrad. Eine Validierung im Baumstreifen steht noch aus (siehe oben).
- **Datengenerierung:** Ein weiteres Projekt am Center für Robotik (CERI) nutzte synthetische Bilddaten, um KI-Modelle zur Segmentierung von Objekten zu trainieren (Endres et al. 2022; GRASS). Dieser Ansatz ist auch hier vielversprechend und lässt sich auf Pflanzenbilder aus der Roboterperspektive übertragen. Ein erster Generator für synthetische Baumstreifen-Bilder liegt in [`generator/`](generator/README.md).

## Was das Repository enthält

Ausführbares PyTorch-Forschungsprojekt für RGB-Bilder: U-Net, DeepLabV3+ und SegFormer liefern semantische Masken und den Deckungsgrad. RF-DETR Small liefert Pflanzenboxen und Artenklassen. Das Boniturmodul verbindet die unabhängig trainierten Komponenten. Dazu kommen Datenaufbereitung, Kalibrierung (Temperature Scaling, isotone Regression), Auswertung mit Bootstrap-Konfidenzintervallen und Tests (30 bestanden). Detektor-Anleitung: [RF-DETR](docs/RFDETR.md).

[Datensatzprüfung](docs/DATASETS.md) · [Methodik und Grenzen](docs/METHODS.md) · [Roboter-Integration](docs/ROBOT.md) · [tatsächliche Verifikation](docs/VERIFICATION.md)

## Installation

Python 3.10–3.12, frische virtuelle Umgebung. Beispiel Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python -m pytest -q
python scripts/smoke_test.py --detection
```

Windows: `py -3.10 -m venv .venv`, dann `.venv\Scripts\activate`. Danach dieselben `python -m pip`-Befehle. Für CUDA die zum Treiber passende offizielle PyTorch-Distribution verwenden; torch 2.6.0 und torchvision 0.21.0 gehören zusammen ([offizielle Versionstabelle](https://pytorch.org/get-started/previous-versions/)). `device: auto` wählt verfügbare CUDA-Hardware, sonst CPU. Kein CUDA vorausgesetzt. Abhängigkeiten sind bewusst auf einen getesteten Stand festgelegt; keine Behauptung, dies sei die neueste Veröffentlichung. Transitive Versionen der tatsächlichen Prüfung siehe `docs/test-environment-lock.txt`.

Torchvision ist BSD-3-Clause ([Lizenz](https://github.com/pytorch/vision/blob/main/LICENSE)), segmentation-models-pytorch MIT ([Lizenz](https://github.com/qubvel-org/segmentation_models.pytorch/blob/main/LICENSE)). Softwarelizenz, Gewichtelizenz und Datennutzungsrechte müssen getrennt betrachtet werden. ImageNet-Encoder sind optional; `pretrained: false` benötigt keine Gewichtsdownloads. Der neu erstellte eigene Quellcode ist unter MIT bereitgestellt; die Abgrenzung zu Daten, Gewichten, Abhängigkeiten und vorbestehenden Projektunterlagen steht in THIRD_PARTY.md.

## Daten vorbereiten

Die offiziellen Quellen und tatsächlichen Downloadprüfungen stehen im [Datensatzbericht](docs/DATASETS.md). Große Archive werden bewusst nicht automatisch geladen. Daten nach `data/` entpacken, nicht ins Repository aufnehmen. Pfade in den folgenden Befehlen sind **Zielkonventionen**, keine Behauptung bereits vorhandener Daten.

CWFID aus dem Originalrepository:

```bash
python scripts/prepare_datasets.py --dataset cwfid --input data/cwfid --output data/cwfid.jsonl
```

CWFID wird mangels verlässlicher Aufnahmegruppen als eine Fläche gruppiert. Für einen unabhängigen train/val/calibration/test-Split reicht dieser eine Standort allein nicht. Weitere unabhängige Flächen ergänzen oder einen gesondert dokumentierten Benchmark-Split verwenden.

CropAndWeed nach offiziellem Entpacken und Verzeichnisaufbau (`images`, `labelIds/CropAndWeed`, `bboxes/CropAndWeed`):

```bash
python scripts/prepare_datasets.py --dataset cropandweed --input data/cropandweed --mapping configs/cropandweed_mapping.json --output data/cropandweed.jsonl
```

Die konservative Mapping-Datei ist aus den offiziellen CropOrWeed2-Quellenlisten abgeleitet. Sie gilt ausschließlich für originale CropAndWeed-IDs. Andere Varianten brauchen eine eigene explizite Zuordnung. 255 bleibt ignoriert. Fehlende Masken werden nicht aus Boxen erzeugt.

Campaneta: RGB-Bilder und YOLO-TXT-Dateien in einer CSV mit den Spalten aus `docs/campaneta_pairs_template.csv` explizit zuordnen. Pfade beziehen sich auf das Arbeitsverzeichnis, `group` auf zusammengehörende räumliche Aufnahmen einschließlich überlappender Flüge. Klassenreihenfolge vor Verwendung gegen das entpackte Archiv prüfen:

```bash
python scripts/prepare_datasets.py --dataset campaneta --input data/campaneta_pairs.csv --mapping configs/campaneta_mapping.json --output data/campaneta.jsonl
```

Campaneta unterstützt im Projekt Boxdetektion, keine Segmentierung. Die Wühlstellenklasse wird ausgeschlossen. Den veröffentlichten GSD nicht als Kalibrierung bodennaher Roboterbilder verwenden.

Manifeste zusammenführen und nach Gruppen splitten:

```bash
python scripts/prepare_datasets.py --dataset merge --input data/cwfid.jsonl data/cropandweed.jsonl --output data/manifest.jsonl --split
```

Standard ungefähr 60/10/10/20 Prozent **der Gruppen**, nicht garantierte Bildprozente. Kleine Gruppenzahlen können den Split unmöglich machen; dann wird abgebrochen. Für externe Standorttests `--test-sites STANDORT_ID` verwenden. Gruppennamen müssen globale Flächenidentitäten abbilden; wenn mehrere Sessions dieselbe Fläche zeigen, vor dem Split zusammenführen. Datei-Duplikate werden geprüft; visuelle Beinaheduplikate müssen zusätzlich fachlich geprüft werden. Räumliche Puffer um Testflächen sind bei überlappender Aufnahmegeometrie erforderlich.

## Trainieren, wiederaufnehmen, vergleichen

```bash
python -m weedanalyzer.training.train_segmentation --config configs/segmentation.yaml
python -m weedanalyzer.training.train_segmentation --config configs/deeplabv3plus.yaml
python -m weedanalyzer.training.train_segmentation --config configs/segmentation.yaml --resume outputs/unet/last.pt
python -m tensorboard.main --logdir outputs
```

Jeder Lauf speichert letzten/besten Checkpoint, Optimizer, Scheduler, AMP-Scaler, Zufallszustände, Abbruchzähler, Protokolle, Manifest und Datenstatistik. Wiederaufnahme ist an Epochengrenzen reproduzierbar; `num_workers=0` ist dafür bewusst festgelegt. Early Stopping verwendet ausschließlich Validierungsdaten. Eine Bildgröße als Vielfaches von 32 wählen; für ResNet-BatchNorm Batchgröße mindestens 2 bei 64-Pixel-Entwicklungstests. Neue fachliche Daten brauchen neu abgestimmte Hyperparameter.

Instanzmasken- bzw. Boxtraining:

```bash
python -m weedanalyzer.training.train_detection --config configs/detection.yaml
python -m weedanalyzer.training.train_detection --config configs/detection_instances.yaml  # nur bei echten Instanzmasken
```

Für RF-DETR zunächst `python -m pip install -r requirements-rfdetr.txt` ausführen. Zuerst `manifest`, `classes`, `weed_labels` und `group_names` in den Konfigurationen setzen. Das Boxmodell darf mit Campaneta/CropAndWeed trainieren; Mask R-CNN verlangt echte per-Objekt-Masken aus eigener Annotation. `classes` zählt Hintergrund mit. Objekte erhalten Labels ab 1. Gruppenspezifische Köpfe sind durch zusätzliche Detektionslabels, `weed_labels` und `group_names` konfigurierbar. `count_unit: individual_plant` nur setzen, wenn alle entsprechenden Manifesteinträge als einzelne Pflanzen verifiziert sind. Flächenobjekte bleiben Objektzahlen.

Kalibrierung und unabhängige Evaluation:

```bash
python -m weedanalyzer.evaluation.calibrate --checkpoint outputs/unet/best.pt --manifest data/manifest.jsonl --output outputs/unet/calibrated.pt
python -m weedanalyzer.evaluation.evaluate --checkpoint outputs/unet/calibrated.pt --manifest data/manifest.jsonl --output outputs/unet/test
python -m weedanalyzer.evaluation.evaluate --checkpoint outputs/deeplabv3plus/best.pt --manifest data/manifest.jsonl --output outputs/deeplabv3plus/test
python scripts/compare_models.py outputs/unet/test/metrics.json outputs/deeplabv3plus/test/metrics.json --output outputs/model_comparison.csv
python -m weedanalyzer.evaluation.evaluate --checkpoint outputs/maskrcnn/best.pt --manifest data/objects.jsonl --task detection --output outputs/maskrcnn/test
```

Detektionskalibrierung verwendet dasselbe `calibrate`-Modul, erkennt den Checkpointtyp und passt isotone Score-Kalibrierung für IoU 0,5 an. Positive und negative Detektionen sind dafür nötig. Kalibrierte Wahrscheinlichkeiten werden separat vom ursprünglichen Ranking ausgegeben. Testmetriken dienen der Schlussbewertung; Architektur-/Schwellenwahl zunächst mit `--split val`, danach den Test einmalig auswerten. Gleiche Flächen und Rechenbedingungen für den Architekturvergleich verwenden.

## Automatische Bonitur

```bash
python bonitur.py --checkpoint outputs/unet/calibrated.pt --image data/example.png --roi data/example_roi.png --output outputs/example.json
```

Optional: `--detector outputs/maskrcnn/best.pt`, `--metadata data/example_metadata.json`, `--pixel-area data/example_pixel_area.npy`. Das Bild wird RGB gelesen, die ROI als einkanaliges PNG (>0 gültig). Masken speichern IDs 0 Boden, 1 Beikraut, 2 Kultur, 3 Stamm, 4 Hindernis, 255 unbekannt/ignoriert. Unterregionen sind über `Bonitur.assess(..., regions={name: boolean_array})` verfügbar.

Metadaten dürfen `timestamp`, `position`, `measurement_id`, `area_m2`, `area_roi_confirmed` enthalten. Eine angegebene Fläche muss exakt zur expliziten ROI passen und mit `area_roi_confirmed: true` bestätigt sein. Ohne Fläche keine Pflanzen/m²; ohne geeigneten Detektor keine Pflanzenzahl. Es gibt keine Schätzung über zusammenhängende Vegetationspixel. Eine positive Pixel-Flächenkarte in m² erlaubt perspektivgewichteten Deckungsgrad und Flächenintegration. Kameraentzeichnung und Kalibrierung müssen zur Karte passen.

JSON, Klassenmaske und Bildpanel werden ausgegeben. Konfidenz bleibt ohne Temperature Scaling `null`. Niedrige Scores können als `unbekannt` gekennzeichnet werden; das ist keine bewiesene Open-Set-Erkennung. `quality_flags` dokumentiert fehlende ROI, Perspektive, Schatten-/Unschärfeverdacht, unkalibrierte Scores und unsichere/dichte Bestände.

## Eigene Referenzdaten und Fine-Tuning

CSV-Schema: [reference_template.csv](docs/reference_template.csv). Pflicht: Bild-ID, Bildpfad, Messpunkt-ID, Standort, Fläche, Sequenz, Zeitpunkt und Behandlung. Weitere Angaben: Experten-Deckungsgrad, Pflanzenzahl/-dichte, exakt passende Fläche, Artengruppen als JSON, Boden/Licht/Stadium/Dichte. Pfade relativ zur CSV. `mask` ist eine echte indizierte Fachannotation; `roi` definiert die Messregion. `objects` verweist optional auf eine JSON-Liste mit `bbox`, `label`, echtem Instanzmaskenpfad und optional `iscrowd`. `count_unit` beschreibt die Annotationsbedeutung.

```bash
python scripts/prepare_datasets.py --dataset reference --input data/reference/references.csv --output data/reference_manifest.jsonl --rights-confirmed --split --test-sites NEUE_OBSTANLAGE
python -m weedanalyzer.training.finetune --config configs/finetuning.yaml --checkpoint outputs/unet/best.pt
python -m weedanalyzer.evaluation.evaluate --checkpoint outputs/reference_finetune/best.pt --manifest data/reference_manifest.jsonl --output outputs/reference_test
```

`--rights-confirmed` ist eine Erklärung zur Herkunft eigener Daten, keine Änderung fremder Lizenzen. Fine-Tuning benötigt echte Pixel- bzw. Objektannotationen; Fachboniturwerte allein genügen nicht für überwachtes Maskentraining. Gleiche Fläche über alle Termine und Behandlungen bleibt in derselben Partition. Wiederholungen eines Messpunkts erhalten eindeutige Bild-IDs und dieselbe `measurement_id`; jede CSV-Zeile verbindet Referenz und Aufnahme direkt. Expertenvergleich verlangt eine explizite ROI. Zeit-/Flächenzuordnung vor Import fachlich prüfen. Für Zähl-/Dichtevergleich ein geeignetes Modell mit `--detector` ergänzen.

`commercial: true` blockiert Manifeste und Ausgangsmodelle mit NC-/ungeklärter Herkunft. Externe vortrainierte Gewichte erfordern zusätzlich dokumentierte Rechte (`pretrained_weights_rights_confirmed`). Nutzungskennzeichnungen ersetzen keine rechtliche Prüfung und keine Archivierung der Originalbedingungen.

## Eigenständiges Artenmodell vortrainieren

Der echte CropAndWeed-Pilot ist in [WEED_PILOT.md](docs/WEED_PILOT.md) beschrieben. Der Artenkopf ist unabhängig
vom Deckungsgradmodell. Es können einzelne annotierte Pflanzen mit Boxen und
Artenlabels erkannt werden; genaue Instanzkonturen sind ohne zusätzliche
Instanzmasken nicht trainierbar. Die semantische Beikrautsegmentierung bleibt
eine eigene Komponente.

```bash
python scripts/prepare_cropandweed_preview.py
python scripts/run_weed_pilot.py
python -m weedanalyzer.inference.plants --checkpoint outputs/weed_pretraining/pilot_detector/best.pt --image data/DEIN_BILD.png --output outputs/plants.json
python scripts/package_source.py
```

Der Pilot lädt höchstens einen begrenzten Archivanteil und ist kein Ersatz für
den vollständigen Datensatz. Download-, Trainings- und Ergebnisordner bleiben
aus dem erzeugten Open-Source-Archiv ausgeschlossen.

## Referenzen

- Patil, M.; Borrmann, D.; Herrler, R. (2026): Generating Vineyard Occupancy Maps from Historical Multitemporal Satellite Imagery for Autonomous Vineyard Exploration. 2026 6th International Conference on Robotics, Automation, and Artificial Intelligence (RAAI), zur Veröffentlichung angenommen; Seiten und DOI noch nicht verfügbar.
- THWS/CERI: GRASS – Grasping into the Shelf, <https://robotik.thws.de/forschung/projekte/grass/> (Abruf: 24.11.2026).
- Endres, F.; Reinhart, L.; Kaupp, T.; Willert, V. (2022): Perspektiveninvariante Inferenz von Eckpunkten in Packmustern von Kartonagen. Forum Bildverarbeitung 2022, S. 201–214, <https://doi.org/10.58895/ksp/1000150865-17>.
