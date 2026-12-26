# Änderungen

## 1.6.0

- Fehler behoben: Beim Flugzeug mit erkanntem Propeller zeigte die 3D-Ansicht seit 1.5.0 die Strömung oft nur am Rumpf. Die Luftfäden begannen dort wie bei einem Quadrocopter rund um den Propeller. Gerechnet wurde der Flügel immer, nur die Anzeige fehlte
- Fehler behoben: In Modellen mit vielen feinen Einzelteilen blieben große Flügelflächen ohne Druckverlauf und ohne Luftstrom auf der Oberfläche, weil die Kleinteile den Vorrat für die Anzeige aufbrauchten
- Der Luftstrom auf der Oberfläche läuft nur noch dort, wo man ihn von außen sieht, und nicht mehr auf Teilen im Inneren
- Lose Flächen, die in der STEP-Datei nach innen zeigen, werden umgedreht. Druck und Luftstrom erscheinen damit auf der richtigen Seite
- Leitwerk auswählen: Erkannte Leitwerke sind im 3D-Bild farbig und beschriftet. Fehlt eines, genügt ein Klick darauf. Höhen-, Seiten- und V-Leitwerk lassen sich vorgeben, falsch erkannte Teile ausschließen
- Seitenleitwerke werden genauer vermessen: Sie enden jetzt am Rumpf, und Flossen, die über und unter den Nullpunkt der Datei reichen, zählen mit ihrer ganzen Fläche. Beim Beispiel „Trainer“ sinkt die Richtungsstabilität dadurch von 0,085 auf 0,053, das Urteil bleibt gleich
- X- und Y-Leitwerke ergeben keine falschen, geknickten Seitenleitwerke mehr
- Tragflächen und Leitwerke werden schneller gefunden, das verkürzt Laden und Analyse

## 1.5.3

- Fehler behoben: STEP-Dateien aus SolidWorks ab etwa 4 MB wurden seit 1.4.0 falsch gelesen. SolidWorks setzt Leerzeichen vor die Klammern, dadurch galten alle Koordinaten als null: Flächen und ganze Körper konnten fehlen, oder das Laden nahm kein Ende
- Ungewöhnliche Schreibweisen in STEP-Dateien ergeben keine falschen Punkte mehr. Im Zweifel übernimmt der CAD-Kern die Fläche
- Gemerkte Modelle aus älteren Versionen werden nicht mehr verwendet, jede große Datei wird einmal neu eingelesen

## 1.5.2

- Fehler behoben: Quadrocopter ließen sich nicht mehr laden, wenn die STEP-Datei neben den Körpern auch einzelne lose Flächen enthält („'list' argument must have no negative elements“)
- Fehler behoben: Ein einteiliger Flügel oder ein Leitwerk mit Bohrloch in der Mitte konnte für einen Propeller gehalten werden. Das Programm nahm es dann heraus und schlug eine falsche Lage vor, die Analyse brach ab („zero-size array to reduction operation minimum …“)
- Propeller, Motoren und Lage werden auch in Dateien erkannt, die ganz oder teilweise aus losen Flächen bestehen
- Propellerscheiben direkt vor einem dicken Rumpf werden erkannt
- „Oben“ und „Unten“ stimmen beim Vorschlag öfter, vor allem mit Fahrwerk und bei V-Leitwerken nach unten
- Kleine V-Leitwerke an sehr schlanken Flugzeugen gehen nicht mehr verloren
- Verständliche Meldung, wenn das Modell in der gewählten Lage keinen Auftrieb erzeugt. Unerwartete Fehler nennen jetzt die Stelle im Programm

## 1.5.1

- Fehler behoben (nur Windows): Beim Laden großer STEP-Dateien konnten sich zwei Leseprozesse dasselbe Paket nehmen. Dann fehlten einzelne Körper, oder das Laden dauerte unnötig lange. Derselbe Fehler ließ den Windows-Build von 1.5.0 scheitern
- Enthält alle Neuerungen aus 1.5.0: Propeller, die im CAD nur Scheiben sind, V-Leitwerke nach oben und nach unten, gegenläufige Propeller beim Quadrocopter und drei neue Beispiele

## 1.5.0

- Propeller, die im CAD nur als Scheibe gezeichnet sind, werden beim Flugzeug und beim Quadrocopter erkannt oder per Klick markiert. Sie erzeugen keinen Widerstand mehr und gelten als Antrieb, auch wenn sie mit Motor oder Rumpf verschmolzen sind
- Markierte Propeller am Flugzeug wirken in der 3D-Strömung mit: Der Propellerstrahl trifft Rumpf, Flügel und Leitwerk
- V-Leitwerke werden nach oben und nach unten erkannt und mit ihrem Anteil als Höhen- und Seitenleitwerk gerechnet, auch als umgekehrtes V zwischen zwei Leitwerksträgern
- Quadrocopter: Es drehen immer zwei Propeller im Uhrzeigersinn und zwei dagegen. Pfeile zeigen die Richtung, das Muster lässt sich umkehren. Viermal derselbe Propeller im CAD wird passend gespiegelt
- Neue Prüfpunkte „V-Leitwerk“ und „Drehrichtung“, neue Kennwerte zu Neigung, Drehrichtung und Drehmoment
- Flügelfläche bei Flugzeugen mit zwei Leitwerksträgern korrigiert: Das Mittelstück zählte doppelt
- Der Vorschlag für „Vorne“ beim Quadrocopter achtet jetzt auf alle Bauteile und liegt dadurch öfter richtig
- Drei neue Beispiele: V-Leitwerk, Doppelrumpf mit V-Leitwerk nach unten, Quadrocopter mit Propellerscheiben

## 1.4.0

- Große STEP-Dateien laden um ein Vielfaches schneller. Das Programm zerlegt sie in Pakete und liest diese auf mehreren Prozessorkernen gleichzeitig
- Umgewandelte Scans und STL-Dateien (Modelle aus lauter ebenen Facetten) werden direkt übernommen und sind in Sekunden geladen
- Typ, Lage, Motoren und Tragflächen werden auch bei Baugruppen mit Tausenden Körpern zügig erkannt
- Kleinteile und sehr große Modelle bekommen ein passend gröberes Netz. Das spart Arbeitsspeicher, die Form bleibt erhalten
- Beim zweiten Öffnen derselben großen Datei entfällt das Einlesen
- Fortschrittsanzeige beim Laden, und das Fenster bleibt dabei bedienbar

## 1.3.0

- Mac-App für Apple-Chips (M1 oder neuer, ab macOS 14). GitHub Actions baut und prüft sie bei jedem Push und hängt sie an das Release
- Auf dem Mac lassen sich STEP-Dateien auch im Finder mit „Öffnen mit“ oder per Ziehen auf das Symbol öffnen
- Fehler behoben: „Vorne anklicken“, „Unten anklicken“ und „Motoren anklicken“ reagierten nicht auf den Klick ins Modell (Windows und Mac)

## 1.2.2

- Lizenzdatei ergänzt: Windkanal-MK1 steht unter der GPL 3. Der Text liegt auch in der ZIP des Releases
- Das Programm selbst ist unverändert gegenüber 1.2.0

## 1.2.1

- Jeder Push auf `main` erzeugt nach bestandenen Tests automatisch ein Release mit exe und ZIP, ein Tag von Hand ist nicht mehr nötig
- Das Programm selbst ist unverändert gegenüber 1.2.0 (Motorbezeichnung statt Schub, ganzer Start, Startart, Videoaufnahme)

## 1.2.0

- Motorbezeichnung genügt: Aus z. B. „2205 2300kV“, Akku und Propeller berechnet das Programm Schub, Drehzahl und Strom. Der Schub in kg lässt sich weiterhin direkt eingeben
- Quadrocopter: ganzer Start als Simulation, vom Hochlaufen der Motoren über Abheben und Steigen bis zum schnellen Vorwärtsflug, mit Boden, Kräften und laufenden Werten im Bild
- Flugzeug: Abhebegeschwindigkeit, Rollstrecke auf Asphalt und Rasen und die Startart (Startbahn, Handstart, Katapult) mit den nötigen Geschwindigkeiten
- Video der Animation als MP4 oder MOV, bis 2560 × 1440 oder im Hochformat, auf Wunsch mit Kamerafahrt
- Neue Prüfpunkte, Kacheln, Diagramme und Kennwerte zum Start, Warnung bei überlastetem Motor
- Neue freiwillige Angaben: Blattzahl des Propellers und Fahrwerk
- Propellerbeiwerte an veröffentlichte Motormessungen angepasst. Die Höchstgeschwindigkeit von Quadrocoptern fällt dadurch etwas niedriger aus als in 1.1.0

## 1.1.0

- Quadrocopter als zweiter Flugobjekt-Typ, wird automatisch erkannt. Motoren und Propeller werden im CAD-Modell gefunden, sonst per Klick gesetzt
- Schub in kg eingeben, beim Quadrocopter zusammen oder je Motor
- Höchstgeschwindigkeit im Horizontalflug für beide Typen, mit Unsicherheitsbereich und Diagramm „nötiger und verfügbarer Schub“
- Aerodynamik animiert auf dem Modell: zeitlich veränderlicher Druck, Luftstrom auf der Oberfläche, Kraftpfeile, drehende Propeller
- 3D-Simulation wahlweise im Reiseflug, bei Höchstgeschwindigkeit oder im Schweben. Das Modell wird in seiner Fluglage zum Wind gezeigt
- Propellermaße, Anzahl der Motoren und größte Neigung als freiwillige Angaben
- Zwei neue Beispielmodelle: Quadro-230 und Quadro-Sorgenkind

## 1.0.0

Erste Version.

- STEP-Dateien laden (Dialog oder Drag & Drop), Lage automatisch erkennen, vorne und unten im 3D-Bild festlegen
- Flügel, Leitwerke, Rumpf und Anbauteile werden selbst erkannt
- Beiwerte, Neutralpunkt, Schwerpunktbereich, Trimmung, Seitenstabilität, Abriss, Flugleistungen und Nutzlast
- Räumliche Strömungssimulation mit Animation: Partikel, Stromlinien, Wirbel, Schnittebene, Druck, Ablösung
- Bewertung der Flugtauglichkeit, Schwachstellen mit Ort und Abhilfe
- Bericht als PDF, Werte als CSV, Bild als PNG
- Drei Beispielmodelle
