# Windkanal-MK1

Lokales Programm für Windows und Mac (Apple-Chip) für die Strömungsanalyse von Flugzeugmodellen und Quadrocoptern aus STEP-Dateien.
Modell laden, vorne und unten festlegen, Gewicht und Motorbezeichnung eingeben, Analyse starten. Der Rest läuft selbstständig.
Das Programm arbeitet ohne Browser und ohne Internet.

**Version 1.6.0**

![Druck, Oberflächenströmung und Partikel am Beispiel Quadrocopter](docs/quadrocopter.png)

![Ganzer Start: Quadrocopter hebt vom Boden ab](docs/start.png)

![Druck, Kräfte und Partikel am Beispiel Trainer](docs/stroemung.png)

## Installation

Beide Fassungen liegen rechts unter *Releases*.

**Windows 10 und 11 (64 Bit):** `Windkanal-MK1.exe` starten, eine Installation ist nicht nötig.

**Mac mit Apple-Chip (M1 oder neuer, ab macOS 14):** Die Datei mit `macOS-AppleSilicon` im Namen entpacken und `Windkanal-MK1.app` in den Ordner
*Programme* ziehen. Die App hat keine kostenpflichtige Apple-Signatur, deshalb blockiert macOS den ersten Start. So gibst du sie einmalig frei:

1. App doppelklicken und die Meldung mit *Fertig* schließen.
2. *Systemeinstellungen → Datenschutz & Sicherheit* öffnen, nach unten scrollen und bei Windkanal-MK1 auf *Dennoch öffnen* klicken.
3. Mit Passwort oder Touch ID bestätigen.

Auf Macs mit Intel-Prozessor läuft die App nicht.

## Ergebnis der Analyse

- **Flugtauglichkeit:** Urteil mit einzelnen Prüfpunkten. Beim Flugzeug z. B. Auftrieb, Stabilität, Trimmung und Abreißverhalten,
  beim Quadrocopter Schubreserve, Schwerpunkt, Drehrichtung, Propellerabstand und Freiraum am Propeller
- **Höchstgeschwindigkeit** im Horizontalflug für beide Typen, mit Unsicherheitsbereich
- **Nutzlast:** empfohlen und höchstens, dazu das passende Gesamtgewicht
- **Flugleistungen:** Reisegeschwindigkeit, Steigen, beim Flugzeug Mindestgeschwindigkeit und Gleitzahl, beim Quadrocopter
  Schwebeleistung, Neigung und Windgrenze
- **Start beim Flugzeug:** Abhebegeschwindigkeit, Rollstrecke auf Asphalt und kurzem Rasen und die Startart: von der Startbahn aus eigener
  Kraft, aus der Hand oder nur mit Katapult, jeweils mit der nötigen Geschwindigkeit
- **Start beim Quadrocopter:** der ganze Ablauf vom Hochlaufen der Motoren über Abheben und Steigen bis zum schnellen Vorwärtsflug, mit
  Zeit, Strecke, Höhe, Neigung und Schub
- **Aerodynamische Schwachstellen:** nach Schwere sortiert, mit Abhilfe. Ein Klick zeigt die Stelle im 3D-Bild
- **Animation auf dem Modell:** Druck, der sich mit der Strömung ändert, Luftstrom direkt auf der Oberfläche, Kraftpfeile und
  drehende Propeller
- **Animation um das Modell:** Partikel, Stromlinien, Wirbel und Schnittebene
- **Ausgabe:** Video als MP4 oder MOV, Bericht als PDF, Werte als CSV, Ansicht als PNG

![Schwebeflug: Abwind der vier Propeller](docs/schweben.png)

![Strömungsabriss und Wirbel am Beispiel Sorgenkind](docs/abriss.png)

![Diagramme](docs/diagramme.png)

## Bedienung

1. **STEP-Datei** (`.stp`, `.step`) ins Fenster ziehen oder über das Feld öffnen. Zum Ausprobieren gibt es acht Beispielmodelle.
   Ob es ein Flugzeug oder ein Quadrocopter ist, erkennt das Programm selbst. Umschalten geht mit den beiden Knöpfen darunter.
2. **Vorne und unten** prüfen. Das Programm schlägt die Lage vor. Stimmt sie nicht: „Vorne anklicken“ und dann auf die Nase
   klicken, ebenso „Unten anklicken“, oder die Achse in der Liste wählen.
3. **Gewicht** flugfertig ohne Nutzlast und die **Motorbezeichnung** eintragen, z. B. `2205 2300kV`. Der berechnete Schub steht sofort
   darunter. Die Zellenzahl des Akkus lässt sich daneben wählen oder mitschreiben (`2205 2300kV 4S`). Wer den Schub kennt, schaltet auf
   **Schub in kg** um, beim Quadrocopter zusammen oder je Motor. Ohne beides rechnet das Programm mit dem halben Gewicht (Flugzeug) oder
   dem doppelten (Quadrocopter) als Schub und sagt das dazu.
   Propellermaße, Blattzahl, Fahrwerk, Schwerpunkt, größte Neigung, Höhe und Temperatur sind freiwillig. Die Propellermaße machen die
   Höchstgeschwindigkeit deutlich genauer.
4. **Analyse starten.** Urteil und Kennwerte stehen nach rund zehn Sekunden da, danach rechnet die 3D-Simulation und zeigt
   die Strömung schon währenddessen an.

Unter „Flugzustand“ steht, was die 3D-Simulation zeigt: Reiseflug, Höchstgeschwindigkeit, beim Quadrocopter auch das Schweben und
beim Flugzeug ein eigener Anstellwinkel, z. B. um den Strömungsabriss zu sehen. **Ganzer Start** simuliert beim Quadrocopter den Ablauf vom
Boden bis zum Schnellflug und rechnet etwa drei- bis viermal so lange wie ein einzelner Flugzustand.

**Große STEP-Dateien** liest das Programm auf mehreren Prozessorkernen gleichzeitig. Eine Testbaugruppe mit 144 MB und 4800 Körpern
war auf einem Rechner mit nur zwei Kernen nach etwa 40 Sekunden geladen, mehr Kerne verkürzen das. Modelle aus lauter ebenen Facetten
(umgewandelte Scans und STL-Dateien) dauern nur wenige Sekunden. Das Netz großer Modelle fällt etwas gröber aus, damit es in den Arbeitsspeicher passt.
Beim zweiten Öffnen derselben Datei entfällt das Einlesen. Die gemerkten Netze belegen höchstens 1,5 GB und liegen unter Windows in
`%LOCALAPPDATA%\Windkanal-MK1\gelesen`, auf dem Mac in `~/Library/Application Support/Windkanal-MK1/gelesen`. Der Ordner darf gelöscht werden.

**Video:** „Video …“ über dem 3D-Bild speichert die Animation mit dem eingestellten Blick und den eingeschalteten Darstellungen.
Länge, Größe bis 2560 × 1440, Hochformat, Kamerafahrt und eingeblendete Werte sind wählbar. Das Video entsteht Bild für Bild und läuft
deshalb immer flüssig, auch auf langsamen Rechnern. MP4 und MOV enthalten H.264 und laufen mit den üblichen Abspielprogrammen.

**Fahrwerk:** Räder sucht das Programm im CAD-Modell. Sind keine gezeichnet, gilt das Flugzeug als Modell ohne Fahrwerk. Unter „Weitere
Angaben“ lässt sich das ändern.

**Propeller als Scheibe:** Viele CAD-Modelle enthalten statt des Propellers nur eine runde Scheibe. Das Programm sucht solche Scheiben und
gezeichnete Propeller selbst, beim Flugzeug wie beim Quadrocopter, auch wenn sie mit Motor oder Rumpf zu einem Körper verschmolzen sind. Wird
eine nicht gefunden: „Propeller oder Scheibe anklicken“ und dann im 3D-Bild darauf klicken. Gleich große Scheiben werden mitmarkiert, ein zweiter
Klick hebt die Markierung auf. Markierte Teile erzeugen keinen Widerstand und wiegen beim Schwerpunkt nicht mit. Sie gelten als Antrieb: Der
Durchmesser kommt aus dem CAD, und in der 3D-Strömung ist der Propellerstrahl zu sehen.

![Quadrocopter, dessen Propeller im CAD nur Scheiben sind](docs/propellerscheiben.png)

**Leitwerk:** Das Programm sucht es selbst, färbt es im 3D-Bild ein und beschriftet es. Fehlt eines: unter „Leitwerk“ die Art wählen oder auf
„automatisch“ lassen, „Leitwerk anklicken“ drücken und im 3D-Bild mitten auf die Fläche klicken. Eine Hälfte genügt, die andere kommt von selbst dazu.
Ein zweiter Klick hebt die Markierung auf. Mit „kein Leitwerk“ lässt sich ein Teil herausnehmen, das fälschlich erkannt wurde. Das geht auch bei sehr
kleinen oder flachen Flossen und bei Leitwerken, die mit dem Rumpf ein Körper sind. Die Analyse rechnet danach mit den markierten Flächen.

![Leitwerk von Hand markiert](docs/leitwerk.png)

**V-Leitwerk:** Das Programm erkennt es nach oben und nach unten, auch zwischen zwei Leitwerksträgern. Neigung, Fläche und Wirkung als Höhen- und
Seitenleitwerk stehen bei den Prüfpunkten und Kennwerten. Als V-Leitwerk gilt eine Neigung zwischen etwa 15° und 75°.

![Flugzeug mit V-Leitwerk und Propellerscheibe](docs/v-leitwerk.png)

**Quadrocopter:** Motoren und Propeller sucht das Programm im CAD-Modell. Sind Propeller gezeichnet, misst es Durchmesser und Steigung.
Fehlen sie, nimmt es einen passenden Durchmesser an. Findet es die Motoren nicht, helfen vier Klicks mit „Motoren anklicken“.
Zwei Propeller drehen immer im Uhrzeigersinn und zwei dagegen, die Pfeile am Propellerkreis zeigen es. Unter „Drehrichtung“ lässt sich das Muster
umkehren. Ist im CAD viermal derselbe Propeller eingesetzt, wird er zweimal gespiegelt, und das Programm weist darauf hin.
Welche Seite vorne ist, lässt sich am Modell meist nicht erkennen und sollte immer geprüft werden.

| Genauigkeit | Zellen | Arbeitsspeicher |
|---|---|---|
| Schnell | 1 Mio. | rund 1 GB |
| Normal | 3 Mio. | rund 1,5 GB |
| Fein | 8 Mio. | rund 3 GB |
| Sehr fein | 20 Mio. | rund 6 GB |

Die Rechenzeit hängt von den Prozessorkernen ab. Eine Grafikkarte wird nur für die Darstellung benutzt.
Beim ersten Start übersetzt das Programm seinen Rechenkern, das dauert einmalig etwa eine Minute länger.

## Was das Modell mitbringen muss

- Die Längsachse muss parallel zu einer Achse der STEP-Datei liegen.
- Volumenkörper sind am besten. Hohle Teile, Ruderspalte und mehrere Körper sind in Ordnung.
- Linke und rechte Hälfte müssen beide vorhanden sein.
- Quadrocopter brauchen vier Motoren in X- oder Plus-Anordnung mit senkrechten Achsen. Sechs oder acht Motoren gehen nicht.

## So wird gerechnet

| Schritt | Verfahren |
|---|---|
| Geometrie | Schnitte durch das Modell ergeben Tiefe, Profil, Einstellwinkel und V-Form von Flügel und Leitwerken |
| Profile | Polaren aus NeuralFoil, einem mit XFOIL trainierten Netz, passend zur Reynoldszahl |
| Beiwerte | Wirbelgitterverfahren mit eingekoppelten Profilpolaren, Rumpf nach Hoerner und Multhopp |
| Motor | Drehzahl, Strom und Schub aus Statorgröße, kV-Wert, Akkuspannung (3,7 V je Zelle unter Last) und Propeller, angepasst an 41 Messungen der Motorhersteller |
| Propeller | Schub über der Geschwindigkeit aus Durchmesser, Steigung und Blattzahl nach mittleren Messdaten von Modellpropellern |
| Quadrocopter | Strahltheorie für das Schweben, Gleichgewicht aus Schub, Gewicht und Widerstand für jede Geschwindigkeit |
| Start Flugzeug | Abheben bei 1,2-facher Mindestgeschwindigkeit, Rollen mit Schub, Luftwiderstand und Rollreibung, Wurf als Flugbahn |
| Start Quadrocopter | Flugbahn mit trägen Motoren, begrenzter Nickgeschwindigkeit, gehaltener Höhe und Bodeneffekt nach Cheeseman und Bennett |
| 3D-Strömung | Lattice-Boltzmann-Verfahren (D3Q19) mit Wirbelmodell um das ganze Modell, Propeller als Wirkscheiben mit Schub und Drall |

Alle Zahlen im Urteil stammen aus den Schritten über der 3D-Strömung. Die 3D-Simulation liefert das Strömungsbild und eine Gegenprobe,
beim Flugzeug für den Auftrieb, beim Quadrocopter für den Widerstand des Rahmens. Beide Werte stehen im Reiter „Kennwerte“
nebeneinander. Den Widerstand schlanker Flugzeuge überschätzt die Simulation wegen der Zellgröße deutlich, dort wird er nicht verwendet.
Die gezeichneten Propeller drehen sich in der Anzeige stark verlangsamt.

Beim ganzen Start fährt die 3D-Simulation die berechnete Flugbahn ab, mit Boden, wechselnder Neigung und wachsender Anströmung. Die Bahn
dauert Sekunden, die Luft durchquert das Rechengebiet in Hundertstelsekunden. Die Bahn wird deshalb gerafft gerechnet: Wirbel, die in Wirklichkeit
sekundenlang nachwirken, klingen in der Simulation früher ab. Zeit, Höhe und Tempo im Bild sind die der Flugbahn.

## Grenzen

Geprüft wird die Aerodynamik des gezeichneten Modells. **Nicht** enthalten sind Festigkeit, Flattern, Ruderwirkung im Detail
und Bauqualität. Den Propellerstrahl am Flugzeug zeigt nur die 3D-Simulation, die Kennwerte gelten ohne ihn. Verfahren dieser Art treffen den Auftrieb in der Regel auf etwa 10 bis 20 %, Abriss und
Gesamtwiderstand auch schlechter. Die Höchstgeschwindigkeit hängt stark vom Propeller ab und ist deshalb als Bereich angegeben.
Schub aus der Motorbezeichnung trifft die Herstellermessungen im Mittel, einzelne Werte weichen um 15 % ab, selten um bis zu 50 %. Wer gemessene
Werte hat, sollte sie als Schub eingeben. Rollstrecke und Wurf gelten bei Windstille. Beim Quadrocopter fehlen außerdem Akkulaufzeit, Motortemperatur, Schwingungen und die Einstellung des Flugreglers. Das Ergebnis ersetzt keine vorsichtige Flugerprobung und ist keine Zulassung für bemannte Luftfahrzeuge.

Die Nutzlast des Flugzeugs richtet sich nach der Flächenbelastung, dazu nach Geschwindigkeit und Schub, wenn diese angegeben sind.
Beim Quadrocopter ist sie bis zum Schub-Gewicht-Verhältnis 2 : 1 empfohlen und bei 1,5 : 1 zu Ende. Ob der Flügel sie trägt, muss getrennt geprüft werden. Das Biegemoment an der Flügelwurzel steht dafür bei den Kennwerten.

## exe und Mac-App bauen

**GitHub Actions:** Inhalt dieses Ordners in ein Repository kopieren, auch den versteckten Ordner `.github`. Jeder Push auf `main`
baut die exe und die Mac-App, prüft beide und legt danach automatisch ein Release damit an. Es steht auf der Startseite des Repositorys rechts
unter *Releases*. Ein Tag muss nicht von Hand gesetzt werden.

Die Versionsnummer kommt aus `windkanal/__init__.py`, der Text aus dem Abschnitt derselben Nummer in `CHANGELOG.md`. Eine neue Nummer ergibt
ein neues Release. Bleibt die Nummer gleich, ersetzt der nächste Push die Dateien im vorhandenen Release. Schlägt der
Windows-Teil fehl, entsteht keins. Scheitert nur der Mac-Teil, erscheint das Release ohne Mac-App, und der Lauf ist unter *Actions* rot markiert.

**Ohne Internet:** siehe `Offline-Build-Kit/ANLEITUNG.md`.

**Direkt aus dem Quellcode** (Python 3.11 oder 3.12):

```
pip install -r requirements.txt
python run.py
```

Vor dem Bau laufen Tests gegen bekannte Werte (NACA-Profile, elliptischer Flügel, Rechteckflügel, Strahltheorie, Motormessungen) und
Prüfungen zu V-Leitwerk, Propellerscheiben und Drehrichtungen. Exe und App rechnen danach mit `--selbsttest` ein Flugzeug, einen Quadrocopter und einen Start komplett durch und schreiben zwei Probevideos.

## Ordner

| Ordner | Inhalt |
|---|---|
| `windkanal/kern` | Einlesen, Geometrie, Beiwerte, Simulation, Bewertung |
| `windkanal/ui` | Fenster, 3D-Ansicht, Diagramme |
| `windkanal/daten` | Gewichte für die Profilpolaren |
| `beispiele` | acht STEP-Modelle |
| `tests`, `tools` | Prüfungen, Erzeugung von Symbol und Beispielen |
| `Offline-Build-Kit` | Bauen ohne Internet |

## Lizenz

Copyright © 2026 Scorch1262

Windkanal-MK1 ist freie Software unter der GNU General Public License, Version 3 (GPL 3). Du darfst das Programm nutzen, ändern und weitergeben.
Wer es weitergibt, auch in geänderter Form, muss den Quellcode unter derselben Lizenz mit anbieten. Es gibt keine Gewährleistung. Der vollständige
Text steht in `LICENSE`, die verwendeten Bausteine mit ihren Lizenzen in `LIZENZEN.md`.
