# Ausgeführte Verifikation – 23.11.2026

Das Projekt wurde tatsächlich ausgeführt, nicht nur statisch erstellt. Maschinenlesbare Nachweise: [verification.json](verification.json), [test_environment.json](test_environment.json).

## Erfolgreich

- 13 automatisierte Tests: Datenimport CWFID/CropAndWeed/Campaneta/eigene Referenzdaten, strikte Maskenabbildung, ROI-/flächengewichteter Deckungsgrad, leere/ungültige Regionen, JSON-null/NaN, Aufnahmengruppen und Datei-Duplikate, fehlende Instanzmasken, Boniturvertrag, Eins-zu-eins-Boxmatching und ignorierte/abwesende Klassen.
- Synthetische CPU-Pipeline mit 10 Bildern (64 × 64 Pixel): U-Net/ResNet18 zwei Epochen, Wiederaufnahme aus letztem Checkpoint für eine weitere Epoche, beste/letzte Gewichte, Optimizer-/Schedulerzustand, TensorBoard, Lernkurve und TorchScript-Export.
- Temperature Scaling auf separater synthetischer Kalibrierpartition; anschließende Auswertung der synthetischen Testpartition, einschließlich Segmentierungs-/Deckungsmetriken, ECE, Fehlerplots, Reliability-Diagramm und Bildpanels.
- Direkter Aufruf von `bonitur.py` erfolgreich: JSON, Klassenmaske und Visualisierung erzeugt. Bonitur-JSON und Maskenexport; unbekannte Pflanzenzahl und fehlende metrische Dichte bleiben `null`.
- DeepLabV3+/ResNet18: echter Vorwärtslauf mit Formprüfung. Kein vollständiger DeepLab-Trainingslauf durchgeführt.
- Mask R-CNN/ResNet50-FPN: eine echte Trainings-Epoche auf synthetischen Instanzmasken, Checkpoint und Testauswertung mit COCO-Box-/Masken-mAP sowie Detektionspanels und Objektzählfehlern. Diese minimale technische Ausführung ist kein Qualitätsnachweis.
- Original-CWFID-Stichprobe: RGB und Annotation heruntergeladen, 1296 × 966, Farben geprüft, Import und Manifestvalidierung erfolgreich.
- CropAndWeed: fünf offizielle TAR-Downloads per Range geprüft, native CSV-Zeile gelesen, originale semantische Maske und RGB-Bild mit jeweils 1920 × 1088 geprüft. Die großen Archive wurden nur gestreamt bis zur Stichprobe, nicht vollständig lokal extrahiert.
- Campaneta: beide Zenodo-API-Einträge einschließlich Dateinamen, Dateigrößen und CC-BY-4.0-Datenlizenz verifiziert. Kein vollständiger Download der ungefähr 80 GB Daten.
- Python-Syntaxprüfung des Quellcodes, der Skripte und Tests erfolgreich.

## Ausführungsumgebung

Windows-Python 3.10.20 über WSL, PyTorch 2.6.0+cpu und torchvision 0.21.0+cpu. Die direkten, in requirements.txt festgelegten Versionen wurden für die Ausführung verwendet. Vollständige tatsächlich installierte Zusatzabhängigkeiten stehen in `test-environment-lock.txt`. Abhängigkeiten wurden separat unter `.test-deps/` installiert; die bestehende Python-Umgebung wurde nicht als Paketinstallationsziel verändert. Für diesen lokalen Prüfweg:

```bash
python scripts/run_local_check.py tests
python scripts/run_local_check.py verify_all.py
```

Die Standardinstallation in README benötigt dieses lokale Hilfsverzeichnis nicht. Linux-Paketdownload scheiterte in dieser Sitzung an DNS; deshalb wurde die funktionierende Windows-Netzwerkverbindung verwendet. WSL zeigte gelegentlich einen Interop-Socketfehler vor Python-Start; Wiederholung startete die tatsächlichen Läufe erfolgreich.

Nicht fehlschlagende Hinweise: pytest meldete Plugin-Import-Rewrite-Warnungen; TorchScript meldete eine Trace-Warnung für die interne Größenprüfung. Der exportierte Trace ist deshalb ausdrücklich an die konfigurierte Eingangsgröße gebunden. Keine Zusicherung dynamischer Bildgrößen im Trace.

## Nicht durchgeführt / noch offen

Kein Training auf vollständigen öffentlichen Datensätzen, keine fachliche Obstbauvalidierung, keine Fine-Tuning-Ausführung auf eigenen Referenzdaten mangels realer Daten, keine Arten-/Problemartenvalidierung. Die Isotonie-Kalibrierung der Detektionsscores ist implementiert, aber nicht an geeigneten realen positiven/negativen Detektionen ausgeführt. Kein CUDA-/Edge-Hardwarelauf, kein Roboteranschluss und kein Feldversuch. Keine wissenschaftlichen Erfolgswerte und keine geprüfte Echtzeitfähigkeit.

Die Architekturwahl bleibt eine begründete Baselineentscheidung. U-Net und DeepLabV3+ müssen auf denselben realen, unabhängig gruppierten Daten sowie auf dem Roboterrechner verglichen werden. Synthetische technische Metriken stehen ausschließlich unter `outputs/smoke/` und dürfen nicht als Forschungsergebnis berichtet werden.

## Erweiterung: reales Vortraining

Die Folgear­beit ergänzt eigenständige Artenmodelle, generische Detektor-
Initialisierung, sichere blockweise Downloads, reale Datenvorbereitung und
A100-Konfigurationen. 18 Unit-Tests sind nach diesen Erweiterungen erfolgreich
gelaufen. Details und das Ausführungsprotokoll des echten Datenpiloten stehen
in [WEED_PILOT.md](WEED_PILOT.md). Der ursprüngliche synthetische Nachweis oben
ist davon getrennt; frühere Aussagen „kein reales Training“ beziehen sich auf
den ursprünglichen Implementierungsstand.

## Parallelisierung auf dem Linux-Rechner

25 Tests bestanden auf einem Linux-Rechner, einschließlich echter Spawn-Prozesse
für Import und Validierung, seriell/parallel identischer Masken und Splits,
strikter Fehlerweitergabe, Cache-Invalidierung und Reparatur unvollständiger
Maskendateien. Der reale Import mit 16 Worker-Prozessen wurde auf dem
vollständigen Bestand von 8.034 Bildern gestartet und im Log beobachtet.

Der lokale Windows-Prüflauf endete ebenfalls mit pytest-Exitcode 0 und 25
bestandenen Tests, meldete beim Erzeugen von Prozessen aber native
Access-Violation-Diagnosen. Er wird deshalb nicht als uneingeschränkt saubere
Windows-Parallelvalidierung gewertet. Auf dem Linux-Rechner traten diese
Diagnosen nicht auf. Die dortige erfolgreiche Testsuite und der reale
16-Prozess-Lauf sind die maßgebliche Prüfung dieses Deployments.

## RF-DETR-Umstellung, 24.11.2026

Auf dem Linux-Rechner bestanden **29 Tests**, `pip check` und ein echter CUDA-Smoke-Test
mit 16 Trainings-/8 Validierungsbildern, einer Epoche und anschließendem Reload
und gemeinsamer WeedAnalyzer-Evaluation. Neue Tests prüfen COCO-Boxkoordinaten,
Klassenmapping, Ausschluss beider Holdout-Partitionen und Entfernung des
RF-DETR-No-Object-Ausgangs. Keine Aussage über wissenschaftliche Modellgüte.
Belege: `outputs/experiments/rfdetr_20261123/`.
