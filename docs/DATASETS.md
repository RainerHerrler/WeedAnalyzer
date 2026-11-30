# Datensatzprüfung, 23.11.2026

Primärquellen wurden im Web und zusätzlich per Python-HTTP geprüft. Die Lizenzangaben stammen von den jeweiligen Originalseiten und sind vor einer Nutzung dort zu verifizieren. Die großen Archive wurden nicht vollständig heruntergeladen. Lokale Stichproben sind separat protokolliert. Quellenbefunde sind keine Freigabe für andere Daten oder Gewichte.

## CampanetaWeed

[Artikel](https://pmc.ncbi.nlm.nih.gov/articles/PMC12681797/), [Zenodo 1](https://zenodo.org/records/15826915), [Zenodo 2](https://zenodo.org/records/17214769). Beide Zenodo-APIs bestätigen CC BY 4.0: kommerzielle Datennutzung grundsätzlich unter Attribution und weiteren Lizenzpflichten möglich; der Artikel selbst hat CC BY-NC. Dateien: `weeds1.tar.gz` (37.90 GB), `weeds2.rar` (41.88 GB), durch API verifiziert, kein vollständiger Transfer.

Artikel-Tabelle: 399 + 552 + 1.127 = 2.078 Aufnahmen je Band, 10.390 Dateien über fünf Modalitäten, nicht 10.390 unabhängige RGB-Szenen. YOLO-Boxen; keine semantischen/Instanzmasken. Klassentabelle: Araujia sericifera, Cortaderia selloana, Rubus ulmifolius, Galium aparine, Conyza canadensis, Wildschwein-Wühlstelle. Abstract nennt dagegen sechs Arten plus Bodenklasse; Boxsummen widersprechen sich ebenfalls (271.411 versus 267.971). RGB-Sensor 20 MP, Multispektral 5 MP; tatsächliche exportierte Pixelmaße erst lokal prüfen.

Corbera/Valencia, Zitrus, Drohne: deutlicher Maßstabs-, Perspektiv- und Florenunterschied zu Unterfranken. Geeignet für Boxdetektion, nicht direkt für Deckungsgrad oder zuverlässige Individuenzählung. Import nur RGB über explizite Paarliste; Quellenklassen gegen Archiv-README prüfen. Wühlstellen nicht als Beikraut behandeln. Gleiche Fläche über Flüge und überlappende Bilder gemeinsam gruppieren; ein Flugdatum allein verhindert räumliches Leakage nicht. Keine Dichte aus publiziertem GSD für die Zielplattform ableiten.

## CropAndWeed

[Repository](https://github.com/cropandweed/cropandweed-dataset), [WACV-Paper](https://openaccess.thecvf.com/content/WACV2023/papers/Steininger_The_CropAndWeed_Dataset_A_Multi-Modal_Learning_Approach_for_Efficient_Crop_WACV_2023_paper.pdf), [Lizenz](https://raw.githubusercontent.com/cropandweed/cropandweed-dataset/main/LICENCE).

8.034 annotierte Bilder, ungefähr 112.000 Pflanzeninstanzen und 74 Arten laut Publikation. Eine originale RGB-Aufnahme und ihre semantische Maske wurden mit 1920 × 1088 Pixeln verifiziert; die Bildarchive sind nicht vollständig inventarisiert. Beim Import alle Maße prüfen, keine angenommene Einheitsauflösung. Das offizielle Setup nennt fünf TAR-Dateien auf vitro-testing.com; alle fünf lieferten HTTP 206 mit TAR-Dateikopf. Gesamtumfang der Images-Archive ungefähr 11,36 GB, Annotationen 110,6 MB.

Nur nichtkommerziell; Weiterverteilung der Daten und veränderter Daten untersagt. Auch kommerzielle Nutzung abgeleiteter Modelle ist laut Lizenz ausgeschlossen. Forschungszweig separat halten.

`labelIds` sind semantische Masken; `bboxes` sind CSV mit sieben Spalten einschließlich Stammpunkt. Keine individuellen Pixelmasken aus Boxen erzeugen. Klassen variantenabhängig; Originaldefinition enthält Boden, Arten/Wachstumsstadien, Vegetation-Fallback 255. Mitgelieferte konservative Zuordnung übernimmt CropOrWeed2-Quellenlisten, lässt ausgeschlossene Arten unbekannt. Nicht zugeordnete IDs führen zum Fehler.

Österreichische Acker-/Versuchsflächen sind klimatisch näher, aber frühe Entwicklungsstadien und Kulturreihen unterscheiden sich von Baumstreifen. Für semantische Segmentierung und Boxdetektion geeignet. Stammpunkte unterstützen spätere Individuenprüfung; Bestand wird nicht automatisch metrisch. Aufnahmegruppe aus ave/vwg und Session-ID; bekannte verwandte Sessions über Metadaten zusätzlich zusammenführen. `params` für Licht/Boden-Auswertung später in Manifest-conditions übernehmen.

## CWFID

[Primärrepository](https://github.com/cwfid/dataset), [Nutzungsbedingungen](https://raw.githubusercontent.com/cwfid/dataset/master/README.md). Git-API bestätigt 60 Bilder, 60 PNG-Annotationen und 60 Vegetationsmasken. Download über Repository/Quellarchiv möglich; Release v1.0 hat keine separaten Assets. Nur nichtkommerzielle Forschung, Publikation zitieren; keine kommerzielle Freigabe.

Eine Originalbild-Stichprobe wurde mit tatsächlichen Pixelmaßen geprüft. Farbannotation: Schwarz Boden, Rot Beikraut, Grün Kultur. Der Import prüft diese Farben streng und liest RGB mit OpenCV-Kanalumwandlung. Binäre Vegetationsmasken allein unterscheiden Kultur und Beikraut nicht. YAML-Objektmetadaten werden bewusst nicht als bestätigte Einzelpflanzeninstanzen interpretiert.

Bodennahe Karottenfeldaufnahmen statt Obstanlage; andere Pflanzenstruktur, Schatten und Holz fehlen. Geeignet als kleine Forschungsbaseline für Segmentierung, nicht als Nachweis von Obstbau-Generalisation oder Pflanzendichte. Standort und Aufnahmeverwandtschaft sind im Import nicht ausreichend aufgelöst: standardmäßig gesamte Quelle eine Gruppe. Ein zufälliger Bildsplit wäre kein unabhängiger Feldtest. Für einen Benchmark kann der offizielle Split separat untersucht werden, muss aber ausdrücklich als solcher beschrieben werden; belastbare externe Tests benötigen andere Flächen.

## Intrarow Uncut Weed Detection

[Originalartikel](https://www.mdpi.com/1424-8220/24/3/893), Abschnitt Data Availability. Kein öffentlicher Archivlink belegt: Daten auf begründete Anfrage, Einschränkungen erwähnt. Keine nachgewiesene Datenlizenz und keine kommerzielle Freigabe. Daher ausgeschlossen, kein automatischer Import oder Download.

975 Videoeinzelbilder, durch Offline-Augmentation 5.000 Bilder; keine 5.000 unabhängigen Szenen. Aufnahme 1920 × 1080, verarbeitete Ausschnitte bis 640 × 480. Labelme-Polygone/YOLO-Instanzsegmentierung: ungeschnittene Beikrautflächen, Stämme, Pfähle. Beikrautfläche ist keine Einzelpflanze. Japanischer Birnenbestand, Smartphone etwa 50 cm über Boden: relevante Perspektive, andere Anlagenstruktur. Nach erteilter Freigabe zuerst Originalsequenzen/Augmentationsursprünge rekonstruieren und gemeinsam splitten. Der publizierte zufällige Split augmentierter Bilder ist für WeedAnalyzer nicht zu übernehmen. Der allgemeine Referenzdaten-Importer kann später rechtsgeklärte, normalisierte Instanzmasken aufnehmen.

## Datenbeschaffung und Provenienz

Keine fremden Bilder im Quellpaket weitergeben. Beschaffung durch die offiziellen Repositories/Zenodo-Dateiseiten; Quellversion, Downloadzeitpunkt, Lizenzkopie und Archiv-SHA256 archivieren. `scripts/source_audit.py` wiederholt die Metadatenprüfung. `scripts/inspect_samples.py` lädt ausdrücklich nur eine kleine Forschungsstichprobe und erzeugt die Zuordnung aus geparster offizieller Klassendefinition. Niemals fremden heruntergeladenen Python-Code zur Klassenprüfung ausführen.

Manifeste speichern absolute tatsächlich vorhandene Pfade, Quelle, Nutzungsstatus, Gruppe, Partition, optionale Standort- und Messpunktinformationen. Trainingsläufe kopieren Manifest, Statistiken, Konfiguration und SHA256. Fine-Tuning übernimmt die Nutzungsrestriktionen des Ausgangsmodells; eigene Bilder heben NC-Beschränkungen nicht auf.
