# Methodik, Architektur und Auswertungsplan

## Zielgrößen und Architekturentscheidung

Die semantische Aufgabe hat fünf explizite Klassen: Boden, Beikraut, Kulturpflanze, Stamm, Hindernis. Unbekannte/ausgeschlossene Annotationen erhalten 255 und tragen nicht zum Loss bei. Eine nicht annotierte Klasse wird niemals durch Boxfüllung simuliert. Crop-/Weed-Abgrenzung muss zum jeweiligen agronomischen Kontext passen; Kulturpflanzen nicht pauschal in Obstbau-Beikraut umbenennen.

[U-Net](https://smp.readthedocs.io/en/latest/models.html#unet) und [DeepLabV3+](https://smp.readthedocs.io/en/latest/models.html#deeplabv3plus) sind über segmentation-models-pytorch implementiert. Beide nutzen ResNet18 für einen kontrollierten Decodervergleich. U-Net ist die vorläufige Baseline: direkte Skip-Verbindungen für kleine Blätter und einfacher Aufbau. DeepLabV3+ untersucht Mehrskalenkontext bei größeren Vegetationsflächen. Ein Qualitäts- oder Geschwindigkeitsvorteil ist noch nicht nachgewiesen. Die endgültige Auswahl erfolgt nach Validierungs-mIoU, Beikraut-IoU, Deckungsfehler, Parameterzahl, Dateigröße und gemessener Laufzeit auf Zielhardware. Testdaten nicht zur wiederholten Modellwahl einsetzen.

[Mask R-CNN in torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.maskrcnn_resnet50_fpn.html) dient als lizenztechnisch permissive Instanzreferenz; Faster R-CNN als gleichartige Boxreferenz. Die höhere Rechenlast von ResNet50-FPN ist ein zu messendes Integrationsrisiko. Ultralytics-YOLO wäre eine mögliche spätere Edge-Alternative, benötigt jedoch eine eigene Prüfung von AGPL-/Enterprise- und Gewichtetermen. Eine YOLO-Freigabe wird hier nicht behauptet. Keine Instanzmaske für Boxdaten; keine Einzelpflanzenzahl aus flächigen Beikrautobjekten.

## Training und Reproduzierbarkeit

RGB-Tensoren [0,1], ImageNet-Normalisierung innerhalb des Segmentierers; torchvision normalisiert Detektion intern. Segmentierungs-Loss: Cross-Entropy mit Ignore-Index plus Beikraut-Dice. AdamW, StepLR, Gradientenbegrenzung, CUDA-AMP optional. Beste Modellwahl über Validierungs-Loss, Detektion derzeit über den Zählfehler annotierter Objekte bei fester Score-Schwelle. Dieser Selektor ersetzt keine mAP-Auswertung und ist bei Flächenobjekten kein Pflanzenzählfehler.

Augmentation erfolgt nur im Training nach Partitionierung: Flip, leichte projektive Verzerrung, Helligkeit, Kanalvariation, Kontrast, lokale Abdunklung und leichte Unschärfe. Masken werden mit Nearest-Neighbour interpoliert, Rand unbekannt. Bodenfarbvariation simuliert keine unabhängigen Bodentypen; dafür sind reale Standortdaten notwendig. Detektion verwendet konsistente Box-/Masken-Flips und Helligkeitsvariation. Geometrische Maßstäbe werden bei Evaluation nicht augmentiert.

Alle Originalbilder einer Fläche/Sequenz einschließlich Ausschnitte, Zeitpunkte und abgeleiteter Varianten müssen gemeinsam partitioniert werden. Der Import kann unbekannte Zusammenhänge nicht rekonstruieren. CWFID bleibt deshalb standardmäßig eine Gruppe. Campaneta-Überlappung erfordert räumliche Gruppen, nicht nur Datumstrennung. Echte standortübergreifende Tests benötigen mehrere unabhängige Obstanlagen. Feldzugehörigkeit und räumliche Puffer fachlich prüfen.

Epochengrenzen-Wiederaufnahme speichert RNG, Optimizer, Scheduler und AMP-Zustand. Versionen und Hardware beeinflussen numerische Reproduzierbarkeit; identische Seeds garantieren keine bitweise Gleichheit zwischen Plattformen. Checkpoints sind vertrauenswürdige lokale PyTorch-Dateien, da vollständiger Optimizer/RNG-Zustand mit `weights_only=False` geladen wird. Keine unbekannten Checkpoints laden.

## Bonitur und metrische Geometrie

Deckungsgrad = 100 × Beikrautanteil / gültige Messregion. Ohne Pixel-Flächenkarte ist dies ein Bildflächenanteil. Bei schräger Perspektive sind nahe Pixel nicht dieselbe Bodenfläche wie ferne Pixel. Die optionale Flächenkarte gewichtet beide Summen; sie muss aus echter Kamerakalibrierung/ebener Bodenprojektion stammen. Eine reine ROI-Flächenangabe reicht für Zähldichte, korrigiert aber keine perspektivische Deckungsverzerrung. Verdeckter Boden, aufrechte Blätter und abweichende Bodenhöhe bleiben Fehlerquellen. Eine Bodenhomographie ist bei nichtplanarem Bestand nur eine Näherung.

Stämme/Hindernisse innerhalb der ROI werden gekennzeichnet. Die Pipeline entfernt diese Vorhersagen nicht automatisch aus dem Nenner, da dies fehlerabhängig den Deckungsgrad verzerren würde. Die fachlich festgelegte gültige ROI muss den Messbezug definieren. Ohne ROI wird nur ein entsprechend markierter Vollbild-Proxy ausgegeben. Schatten-/Blurflags sind heuristische Hinweise, keine validierten Qualitätsklassifikatoren.

Pflanzen/m² = erkannte sichtbare Einzelpflanzen / exakt zugehörige metrische ROI-Fläche. Boxmittelpunkte werden als Zuordnungspunkt verwendet; bei Pflanzen am Rand muss das Boniturprotokoll diese Regel übernehmen oder echte annotierte Stammpunkte zur Zählregion verwenden. Überlappung kann trotz guter Masken Pflanzen verdecken. Keine Hochrechnung auf unsichtbare Pflanzen. Dichte Bestände bleiben gesondert markiert.

## Evaluation

Segmentierung: vollständige Confusion Matrix über bekannte Pixel, je Klasse IoU, Dice, Precision, Recall; mIoU über Klassen mit nichtleerem Nenner. Nicht beobachtbare Klassen erhalten `null`. Abdeckung: MAE, RMSE, Bias in Prozentpunkten, Referenz-vs-Vorhersage und Fehlerhistogramm. Bild-/Maskenreferenz und Fachbonitur werden separat ausgewertet; ein Pixelmaskenfehler ist kein unabhängiger Fachboniturvergleich.

Detektion: COCO-mAP über IoU 0,50:0,95, AP50/AP75 und Recall, getrennt für Boxen und Instanzmasken; Precision/Recall bei fester Score-Schwelle mit klassenweisem, gierigem Eins-zu-eins-Matching bei IoU 0,5. Zähl-MAE bezieht sich auf die annotierte Objekteinheit. Torchmetrics verwendet -1 für nicht definierte COCO-Untermetriken. Crowd-Regionen werden im COCO-AP berücksichtigt; die zusätzliche einfache Zähl-/Matchingauswertung ist nur bei individuell zählbaren, nicht als Crowd annotierten Testobjekten aussagekräftig.

Temperature Scaling wird auf einer eigenen Kalibrierpartition mit begrenzter deterministischer Pixelstichprobe angepasst. Test-ECE verwendet dokumentierte räumliche Stichproben; Segmentationmetriken alle bekannten Pixel. Detektionsscores werden separat isoton gegen Treffer bei IoU 0,5 kalibriert. Diese Wahrscheinlichkeit ist schwellen- und domänenabhängig, kein genereller Wahrheitswert. Auswertung enthält ECE und Zusammenhang zwischen Unsicherheitsanteil und tatsächlichem Pixelfehler. ECE allein ist kein Nachweis für OOD-Erkennung; niedriger Softmax-Maximalwert ist nur ein Unsicherheitsproxy. Keine epistemische Ensembleunsicherheit implementiert.

Klassen-/Artengruppenköpfe sind konfigurierbar, aber ohne eigene annotierte Beispiele nicht trainiert. `unbekannt` ist eine Score-basierte Ablehnung oder fehlende Gruppenzuordnung, keine verifizierte Erkennung aller unbekannten Arten. Relevante Problemarten sollten in einem fachlich kuratierten Gruppenmodell mit eigener Validierung und angepassten Schwellen erfasst werden.

Für WeedAnalyzer zusätzlich festzulegen: nach Obstanlage gepufferter externer Test, Messpunkte über alle Termine gemeinsam gruppieren, Wiederholungen nach Standort/Boden/Licht/Stadium/Dichte auswerten, Blindbonitur durch Fachexperten und Annotation mit Unsicherheitsintervallen. Konfidenzintervalle später durch Bootstrap über unabhängige Flächen, nicht über korrelierte Einzelpixel. Es werden keine wissenschaftlichen Erfolgswerte aus den synthetischen Tests abgeleitet.

## Aktueller Detektor ab 24.11.2026

Faster R-CNN ist als EXP-001 archiviert. Für EXP-002 ersetzt RF-DETR Small die
Boxdetektion, siehe [Konfiguration, Lizenz und Vergleichsgrenzen](RFDETR.md).
Die unabhängige semantische Segmentierung bleibt U-Net/ResNet18. RF-DETR ist hier
kein Instanzmaskenmodell: Die vorhandenen Pflanzenboxen liefern keine echte
Aufsicht für individuelle Blattkonturen. Gleiche Datenpartitionen und derselbe
maxDets=100-Bezug ermöglichen einen nachvollziehbaren Vergleich; Vortraining,
Auflösung und Optimierungsrezept sind dabei nicht identisch.
