# Windkanal-MK1

Lokales Windows-Programm für die Strömungsanalyse von Tragflächen-Flugzeugmodellen aus STEP-Dateien.
Modell laden, vorne und unten festlegen, Gewicht eingeben, Analyse starten. Der Rest läuft selbstständig.
Das Programm arbeitet ohne Browser und ohne Internet.

**Version 1.0.0**

![Druck und Partikel am Beispiel Trainer](docs/stroemung.png)

## Ergebnis der Analyse

- **Flugtauglichkeit:** Urteil mit neun Prüfpunkten, z. B. Auftrieb, Stabilität, Trimmung, Abreißverhalten und Widerstand
- **Nutzlast:** empfohlen und höchstens, dazu das passende Gesamtgewicht
- **Flugleistungen:** Mindest- und Reisegeschwindigkeit, Gleitzahl, Sinken, Schubbedarf
- **Schwerpunkt:** empfohlene Lage und erlaubter Bereich, gemessen ab der Nase
- **Aerodynamische Schwachstellen:** nach Schwere sortiert, mit Abhilfe. Ein Klick zeigt die Stelle im 3D-Bild
- **Animation:** Partikel, Stromlinien, Wirbel und Schnittebene, dazu Druck, Ablösung und Abriss-Auslastung auf der Oberfläche
- **Ausgabe:** Bericht als PDF, Werte als CSV, Ansicht als PNG

![Strömungsabriss und Wirbel am Beispiel Sorgenkind](docs/abriss.png)

![Diagramme](docs/diagramme.png)

## Bedienung

1. **STEP-Datei** (`.stp`, `.step`) ins Fenster ziehen oder über das Feld öffnen. Zum Ausprobieren gibt es drei Beispielmodelle.
2. **Vorne und unten** prüfen. Das Programm schlägt die Lage vor. Stimmt sie nicht: „Vorne anklicken“ und dann auf die Nase
   klicken, ebenso „Unten anklicken“, oder die Achse in der Liste wählen.
3. **Gewicht** flugfertig ohne Nutzlast eintragen. Geschwindigkeit, Schwerpunkt, Schub, Höhe und Temperatur sind freiwillig.
4. **Analyse starten.** Urteil und Kennwerte stehen nach rund zehn Sekunden da, danach rechnet die 3D-Simulation und zeigt
   die Strömung schon währenddessen an.

Mit dem Feld „Anstellwinkel“ lässt sich die 3D-Simulation auch bei großen Winkeln rechnen, um den Strömungsabriss zu sehen.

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

## So wird gerechnet

| Schritt | Verfahren |
|---|---|
| Geometrie | Schnitte durch das Modell ergeben Tiefe, Profil, Einstellwinkel und V-Form von Flügel und Leitwerken |
| Profile | Polaren aus NeuralFoil, einem mit XFOIL trainierten Netz, passend zur Reynoldszahl |
| Beiwerte | Wirbelgitterverfahren mit eingekoppelten Profilpolaren, Rumpf nach Hoerner und Multhopp |
| 3D-Strömung | Lattice-Boltzmann-Verfahren (D3Q19) mit Wirbelmodell um das ganze Flugzeug |

Alle Zahlen im Urteil stammen aus den ersten drei Schritten. Die 3D-Simulation liefert das Strömungsbild und eine Gegenprobe
für den Auftrieb. Beide Werte stehen im Reiter „Kennwerte“ nebeneinander. Den Widerstand überschätzt die Simulation wegen
der Zellgröße deutlich, er wird deshalb nicht verwendet.

## Grenzen

Geprüft wird die Aerodynamik des gezeichneten Modells. **Nicht** enthalten sind Festigkeit, Flattern, Ruderwirkung im Detail,
Propellerstrahl und Bauqualität. Verfahren dieser Art treffen den Auftrieb in der Regel auf etwa 10 bis 20 %, Abriss und
Gesamtwiderstand auch schlechter. Das Ergebnis ersetzt keine vorsichtige Flugerprobung und ist keine Zulassung für bemannte Luftfahrzeuge.

Die Nutzlast richtet sich nach der Flächenbelastung, dazu nach Geschwindigkeit und Schub, wenn diese angegeben sind.
Ob der Flügel sie trägt, muss getrennt geprüft werden. Das Biegemoment an der Flügelwurzel steht dafür bei den Kennwerten.

## exe bauen

**GitHub Actions:** Inhalt dieses Ordners in ein Repository kopieren, auch den versteckten Ordner `.github`. Jeder Push auf `main`
baut die exe, sie liegt danach unter *Actions* beim Lauf als Artefakt. Ein Tag wie `v1.0.0` erzeugt zusätzlich ein Release.

**Ohne Internet:** siehe `Offline-Build-Kit/ANLEITUNG.md`.

**Direkt aus dem Quellcode** (Python 3.11 oder 3.12):

```
pip install -r requirements.txt
python run.py
```

Vor dem Bau laufen Tests gegen bekannte Werte (NACA-Profile, elliptischer Flügel, Rechteckflügel). Die fertige exe rechnet
danach mit `--selbsttest` das Beispielmodell komplett durch.

## Ordner

| Ordner | Inhalt |
|---|---|
| `windkanal/kern` | Einlesen, Geometrie, Beiwerte, Simulation, Bewertung |
| `windkanal/ui` | Fenster, 3D-Ansicht, Diagramme |
| `windkanal/daten` | Gewichte für die Profilpolaren |
| `beispiele` | drei STEP-Modelle |
| `tests`, `tools` | Prüfungen, Erzeugung von Symbol und Beispielen |
| `Offline-Build-Kit` | Bauen ohne Internet |

Verwendete Bausteine und Lizenzen stehen in `LIZENZEN.md`.
