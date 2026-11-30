# Generator für synthetische Baumstreifen-Bilder

Erzeugt Bilder eines Baumstreifens mit exakten Pixel-Labels, mit dem
quelloffenen Pflanzensimulator [Helios](https://github.com/PlantSimulationLab/Helios)
(LGPL-2.1, Python-Schnittstelle `pyhelios3d`). Es braucht keine Fotos und keine
Handannotation.

## Szene

- Eine Reihe Apfelbäume (Helios-Modell `apple`), im Streifen offener Boden.
- Links und rechts Grasnarbe aus prozedural erzeugten Halmen (Helios hat keine
  Rasenpflanze).
- Beikraut im Streifen: **junge Ackerwinde** (Modell `bindweed`, Pflanzenalter
  6 bis 18 Tage, 2 bis 12 cm hoch) und einzelne **Grasbüschel**.
- Strahlenverfolgung mit Sonnenspektrum und Himmelsmodell, Kamera aus der
  Helios-Kamerabibliothek (Nikon D700).

## Labelkarte

| Wert | Klasse |
|---|---|
| 0 | Hintergrund/Himmel |
| 1 | Boden |
| 2 | Gras (Narbe und Büschel) |
| 3 | Ackerwinde |
| 4 | Baum (Stamm, Blätter, Früchte) |

## Benutzen

```bash
pip install pyhelios3d pillow numpy      # Linux mit GPU (OptiX oder Vulkan)
python generate_scenes.py --out ../generated --count 10 --seed 3            # schräge Sicht
python generate_scenes.py --out ../generated_top --count 10 --seed 4 --view top  # Draufsicht
# Ausgabe je Szene: szene_NN.jpg, szene_NN_label.png, szene_NN.json
```

Die Zahl der Winden steigt über die Szenen von 0 auf 60, damit eine Serie
steigender Deckung entsteht. Ein Bild dauert auf einer A100 etwa 35 Sekunden.

Das Boniturmodell wird mit `bonitur.py` auf die Bilder angewendet. Mit
`python evaluate_generated.py <Ordner>` entsteht die Verwechslungsmatrix aus
wahrer und vorhergesagter Klasse.

## Erstes Ergebnis (SegFormer, ohne Nachtraining, 10 Szenen, 30.11.2026)

Das auf CropAndWeed trainierte Modell (`calibrated.pt`) wurde unverändert auf
die zehn Bilder angewendet. Zeilenprozent der Pixel je wahrer Klasse:

| wahr \ Modell | Boden | Beikraut | Kultur |
|---|---|---|---|
| Boden | 67,9 % | 27,9 % | 4,2 % |
| Gras | 25,7 % | 51,7 % | 22,5 % |
| Ackerwinde | 27,1 % | 71,9 % | 1,0 % |

- Die junge Winde wird überwiegend als Beikraut erkannt (72 %).
- Das Gras wird zur Hälfte als Beikraut gewertet, zu 23 % als Kultur. Das Modell
  trennt Gras und Winde also nur teilweise, und Gras ist keine erwünschte
  Fläche für das Modell.
- Das Modell hat nur eine Klasse Beikraut, eine Artentrennung ist nicht
  vorgesehen.
- Die Beikrautdeckung des Modells (29 bis 57 % je Bild) folgt nicht der wahren
  Windendeckung (0 bis 3,5 %), weil das Gras mitgezählt wird.
- Eine frühere Version mit blasserer Winde und dunklerem Bild ergab 2 %
  Erkennung der Winde. Das Ergebnis hängt also stark vom Aussehen der
  Simulation ab und ist nur eine Orientierung.

## Draufsicht (`--view top`, 1.12.2026)

Kamera senkrecht von oben, etwa 1 m hoch (iPhone-12-Pro-Max-Kamera aus der
Helios-Bibliothek, 3024 x 4032 Pixel), Bildausschnitt etwa einen halben Meter
breit. Die Blätter sind dadurch scharf aufgelöst. Die Schatten am Boden bleiben
treppenförmig, weil Helios sie je Bodenkachel (6 mm) berechnet.

Modell unverändert, 10 Draufsichten mit 0 bis 22 Winden je Szene (wahre
Windendeckung 0 bis 13 % der Bildfläche). Zeilenprozent je wahrer Klasse:

| wahr \ Modell | Boden | Beikraut | Kultur |
|---|---|---|---|
| Boden | 93,8 % | 5,3 % | 0,9 % |
| Gras | 36,6 % | 61,5 % | 1,9 % |
| Ackerwinde | 13,1 % | 17,6 % | 69,2 % |

- Aus der Nähe trennt das Modell breitblättrige Winde und Gras: **die Winde
  wird zu 69 % als Kultur eingestuft, das Gras zu 62 % als Beikraut.** Die
  Zuordnung ist also genau umgekehrt zu dem, was im Baumstreifen gebraucht
  wird. Das Modell hat aus CropAndWeed gelernt, dass breitblättrige Pflanzen
  Kultur und schmalblättrige Beikraut sind.
- Die Boden-Fehler sinken auf 5 %. Die Beikrautdeckung des Modells (5 bis 13 %)
  steigt nicht mit der wahren Windendeckung.
- Das gilt für diese Simulation. Ob echte junge Winden genauso eingestuft
  werden, ist ungeprüft.

## Grenzen

- Der Boden ist nur grob gekörnt, das Gras besteht aus einfachen Streifen, die
  Blätter der Winde sind Modellblätter (Sojablatt-Spektrum). Die Bilder sehen
  noch künstlich aus, vor allem der Boden.
- Das Wachstum der Winde ist nicht gegen echte Pflanzen geprüft. Ohne Stütze
  wachsen die Pflanzen anders als im Feld.
- Es sind Testbilder für die Pipeline, kein Ersatz für Felddaten. Eine
  Domänenlücke zwischen Simulation und Foto ist zu erwarten.
- Die Beispielbilder liegen nicht im Repository.
