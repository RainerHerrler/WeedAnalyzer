# Echter Beikraut-Pilot und Vorbereitung des großen Trainings

Dieser Versuch verwendet reale CropAndWeed-Bilder für nichtkommerzielle
Forschung. Er ersetzt weder das vollständige Vortraining noch den späteren
Feldtest auf der Zielplattform. Ergebnisse des ursprünglichen synthetischen Smoke-Tests
bleiben getrennt unter `outputs/smoke/`.

## Daten

128 Bilder aus 42 Session-Gruppen, aus einem begrenzten Präfix des offiziellen
ersten RGB-Archivs. Je Session höchstens vier Bilder. Es handelt sich ausdrücklich
nicht um eine zufällige repräsentative Stichprobe des vollständigen Bestands.
Die Original-Annotationen wurden aus dem offiziellen Annotationsarchiv übernommen.
Downloadumfang des RGB-Streams: 474.562.560 Byte; zusätzlich Annotationsarchiv
und generische Initialisierungsgewichte.

Gruppensplit: 59 Training / 16 Validierung / 19 Kalibrierung / 34 Testbilder,
entsprechend 24 / 4 / 5 / 9 Aufnahmegruppen. Sessiontrennung ist keine Garantie,
dass verschiedene Sessions nicht dieselbe reale Fläche zeigen. Flächenmetadaten
und unabhängige Obstbaudaten sind für eine Standortvalidierung notwendig.

Der Artenkopf wird nach Trainingshäufigkeit gewählt, nicht nach Testleistung
oder behaupteter agronomischer Bedeutung:

| Modell-ID | Original-ID | Originalbezeichnung | Trainingsboxen |
|---|---|---|---:|
| 1 | übrige annotierte Beikräuter | andere_beikraeuter | 58 |
| 2 | 32 | Red-root amaranth | 121 |
| 3 | 48 | Meadow-grass | 96 |
| 4 | 38 | Creeping thistle | 30 |
| 5 | 33 | White goosefoot | 29 |
| 6 | 69 | Green bristlegrass | 25 |

Deutsche Arbeitsbezeichnungen: Zurückgebogener Amarant, Rispengras,
Acker-Kratzdistel, Weißer Gänsefuß, Grüne Borstenhirse. Die originale Taxonomie
bleibt im Mapping erhalten; Sammelklassen wie Meadow-grass sind keine sichere
botanische Einzelart. Amarant fehlt in dieser kleinen Validierungs-/Testpartition;
für diese Klasse kann daraus keine belastbare Testgüte abgeleitet werden.

## Modell und Ausführung

Eigenständiger Faster R-CNN mit MobileNetV3-Large-FPN, generischer COCO-
Initialisierung und neuem Kopf mit sieben Klassen einschließlich Hintergrund.
Der generische Ausgangsdetektor besitzt keine Beikrautartenkenntnis; diese
wird durch überwachte Anpassung an die Original-Pflanzenboxen gelernt.

CPU-Pilot: eine Epoche, Batch 2, kurze Bildkante 320, lange Kante maximal 576,
AdamW 0,0003, Checkpointwahl über Validierungs-mAP. Damit wird Datenimport,
Vortrainingsinitialisierung, neue Klassenzuordnung, echter Backward-Pass,
Checkpoint und Testinferenz geprüft. Eine einzelne Epoche ist kein ausreichendes
Training für einen verwendungsfähigen Agrardetektor.

Maschinenlesbare tatsächliche Ausführung:
`outputs/weed_pretraining/pilot_verification.json`.
Gewichte und Protokolle:
`outputs/weed_pretraining/pilot_detector/`.
Testmetriken, Artenvorhersagen und lokale Bildpanels:
`outputs/weed_pretraining/pilot_detection_test/`.
Diese Dateien werden erst nach erfolgreichem Lauf erzeugt; der Bericht enthält
keine erfundenen Werte. Der Test ist eine explorative Vorprüfung. Seine Gruppen
werden beim großen A100-Lauf dem Entwicklungsbestand zugeordnet und aus dem
finalen Test ausgeschlossen.

## Was ist bereits trainierbar?

- Unabhängige Einzelpflanzen-/Artengruppendetektion mit echten Pflanzenboxen.
- Allgemeine semantische Beikrautsegmentierung über den separaten U-Net-Lauf.
- Mask R-CNN bei zusätzlichen echten individuellen Pflanzenmasken.

Die CropAndWeed-Semantikmaske unterscheidet Pflanzenklassen, aber keine
individuellen Pflanzen-IDs. Sie erlaubt deshalb nicht ohne Weiteres ein
überwachtes Mask-R-CNN-Training pro Einzelpflanze. Ein generischer SAM-artiger
Segmentierer könnte künftig Boxen zu Vorschlagsmasken verfeinern; solche Masken
wären modellgenerierte Vorschläge, keine geprüfte Ground Truth. Dafür ist in
dieser Version kein vermeintlich validierter Ersatz implementiert.

## Nächster Rechenschritt

Der vollständige Datenlauf und die höhere Auflösung gehören auf die A100.
Die tatsächlich benötigte GPU-Zeit wird nach einem kurzen Benchmark bestimmt. Fachlich priorisierte Problemarten
können vor dem großen Lauf über Original-IDs festgelegt werden; die Pilotliste
ist noch keine abschließende WeedAnalyzer-Artenliste.

## Tatsächlich gemessener Abschluss des Piloten

Am 23.11.2026 erfolgreich auf CPU ausgeführt: eine echte Transfer-Learning-
Epoche und Testinferenz auf 34 zurückgehaltenen Pilotbildern. Laufzeit für
Konfigurations-/Datenprüfung, Training und Testexport: 97.4 Sekunden
(ohne vorausgegangene Daten-/Gewichtsdownloads). 20 Vergleichspanels und
34 Vorhersagezeilen wurden erzeugt.

- COCO-Box-mAP (IoU 0,50:0,95): 0.001386 auf der Skala 0–1.
- AP50: 0.002860.
- Recall bei Score-Schwelle 0,5: 0.0.
- Keine Detektionen oberhalb 0,5; Precision deshalb undefiniert (`null`).

Das Modell ist nach dieser einen Epoche noch nicht brauchbar. Diese Werte
belegen die ausführbare Trainings-/Testpipeline und ausdrücklich keine
Pflanzenerkennungsqualität. Der nächste sinnvolle Schritt ist der vollständige
Datenlauf mit längerem A100-Training und höherer Auflösung. Keine Testschwelle
wurde nach Sichtung der Pilotwerte zur Verbesserung der Meldung angepasst.
