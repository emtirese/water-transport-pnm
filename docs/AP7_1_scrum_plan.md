# Scrum Plan: AP 7.1 – Entwicklung des Basismodells für das repräsentative GDL-Volumen

## Feature

**AP 7.1 Entwicklung des Basismodells für das repräsentative GDL-Volumen**

Ziel ist ein nachvollziehbares OpenPNM-basiertes Porennetzwerkmodell eines
repräsentativen kathodenseitigen GDL-Volumens unter einem
Kanal–Steg–Kanal-Segment. Das Modell verwendet vorgegebene Betriebspunkte.
Stromdichte definiert den Wasserquellterm und Überspannung kann einen
vorgegebenen Wärmequellterm definieren; eine interne Strom-Spannungs-Lösung ist
nicht Bestandteil dieses Features.

## Scrum-Rahmen

- Sprint-Länge: 2 Wochen
- Task-Größe: 4–6 Stunden
- Inkrement: am Ende jeder Phase ausführbarer Python-Runner, Notebook-Front-End,
  Konfigurations-Snapshot und maschinenlesbare Ergebniszusammenfassung
- Definition of Done: Code läuft aus dem Terminal, Notebook ruft nur gemeinsame
  Pipeline-Funktionen auf, relevante Eingaben/Ausgaben sind als JSON/CSV
  gespeichert, Smoke-Test ist dokumentiert.

## PHASE 1 – Reduziertes 2D-Groove-Screening

**Sprint-Ziel:** Ein stabiles quasi-2D-Modell der obersten GDL-Schicht liefert
vergleichbare Durchbruch- und hydraulische Kennwerte für einen flachen Steg und
Groove-Layouts.

| Task | Inhalt | Aufwand |
|---|---|---:|
| TASK 1.1 | Konfigurationsschema für Kanal–Steg–Kanal-Domäne, Mesh-Auflösung und z-Fenster prüfen und validieren. | 4–6 h |
| TASK 1.2 | Strukturierte Top-GDL-Netzwerkgeometrie mit eindeutigem Kanal-, Steg-, Einlass- und Auslass-Label erzeugen. | 4–6 h |
| TASK 1.3 | Flachen-Stegs-Fall als unabhängigen konventionellen Referenzfall implementieren und Smoke-Test ausführen. | 4–6 h |
| TASK 1.4 | Kapillare Invasion für Quelle unter dem Steg bis zum Kanal-Auslass integrieren; Durchbruchskriterien speichern. | 4–6 h |
| TASK 1.5 | Verbundenen invasiven Durchbruchpfad bestimmen und hydraulische Leitfähigkeit bzw. Volumenstrom-Proxy berechnen. | 4–6 h |
| TASK 1.6 | XY-Start- und Endzustandsplots sowie CSV/JSON-Zusammenfassung für den Referenzfall erzeugen. | 4–6 h |

**Phase-DoD:** Flacher Steg und mindestens ein Groove-Fall laufen reproduzierbar;
`breakthrough_pressure_pa`, `breakthrough_sequence`,
`liquid_flow_rate_m3_per_s` und Sättigungskennwerte werden gespeichert.

## PHASE 2 – 2D-Parametrische Groove-Bewertung

**Sprint-Ziel:** Groove-Winkel, Layout und flächenbezogene Groove-Dichte können
bei gleicher Vergleichsbasis automatisiert ausgewertet werden.

| Task | Inhalt | Aufwand |
|---|---|---:|
| TASK 2.1 | Groove-Footprints für `centerline_symmetric` und `continuous_across_rib` mit optionaler Spiegelung konfigurieren. | 4–6 h |
| TASK 2.2 | Tatsächliche Groove-Flächenfraktion auf der oberen Stegfläche berechnen; Zielwert, Toleranz und Warnungen implementieren. | 4–6 h |
| TASK 2.3 | Deterministischen Batch-Runner für Winkel × Phi_g × Layout erstellen; Runtime-Konfigurationen und Pfade prüfen. | 4–6 h |
| TASK 2.4 | Angle- und Dichte-Zusammenfassungen als CSV/JSON mit gemeinsamen Metrikfeldern erzeugen. | 4–6 h |
| TASK 2.5 | Vergleichsplots für Sättigung, Durchbruchdruck, Durchbruchsequenz und hydraulischen Volumenstrom erzeugen. | 4–6 h |
| TASK 2.6 | Optionales Post-Breakthrough-Screening als getrennten Output-Pfad mit Verlaufstabellen implementieren und dokumentieren. | 4–6 h |

**Phase-DoD:** Alle Designs sind über gespeicherte CSV-Dateien vergleichbar;
Winkelvergleiche verwenden dieselbe tatsächliche Phi_g, und der flache Steg wird
als separater Baseline-Vergleich behandelt.

## PHASE 3 – 2.5D-Groove-Grenzfläche

**Sprint-Ziel:** Die vereinfachte Drainage-Zuweisung wird optional durch eine
explizite, aber dünne Groove-Grenzflächendarstellung ergänzt, ohne schon ein
vollständiges 3D-GDL-Volumen vorauszusetzen.

| Task | Inhalt | Aufwand |
|---|---|---:|
| TASK 3.1 | Datenmodell für Groove-Interface-Poren/Throats, geometrische Höhenlage und Anschlussregeln spezifizieren. | 4–6 h |
| TASK 3.2 | Optionalen Groove-Interface-Netzwerkgenerator implementieren; bestehendes 2D-Modell bleibt als Modus erhalten. | 4–6 h |
| TASK 3.3 | Kapillare Eintrittsdrücke und hydraulische Leitwerte der Groove-Interface-Elemente aus Konfigurationswerten ableiten. | 4–6 h |
| TASK 3.4 | GDL–Groove–Kanal-Konnektivität und Randbedingungen testen; keine überlappenden OpenPNM-BCs zulassen. | 4–6 h |
| TASK 3.5 | VTK-Export für Netzwerk, Groove-Elemente, Invasionssequenzen und Geometrie-Labels ergänzen. | 4–6 h |
| TASK 3.6 | Regressionstest: reduzierter 2D-Modus liefert bei deaktiviertem Interface weiterhin unveränderte Ergebnisse. | 4–6 h |

**Phase-DoD:** Die Groove-Geometrie kann als eigene Grenzflächenschicht
ausgewertet und in ParaView geprüft werden; der bisherige reduzierte Modus bleibt
vollständig nutzbar.

## PHASE 4 – Repräsentatives 3D-GDL-Basismodell

**Sprint-Ziel:** Ein 3D-GDL-Modell unter dem Kanal–Steg–Kanal-Segment nutzt
externe Betriebspunkte und löst Wasser-/Dampf-/Spezies-Transport mit klaren,
speicherbaren Randbedingungen.

| Task | Inhalt | Aufwand |
|---|---|---:|
| TASK 4.1 | 3D-Netzwerk- und Geometrieadapter für strukturierte Surrogatgeometrie und spätere XRM-basierte Netzwerke definieren. | 4–6 h |
| TASK 4.2 | Betriebspunkt-Eingabeschicht für manuelle Eingabe, Sweep, Notebook-Override und optionale CSV-Eingabe regressionstesten. | 4–6 h |
| TASK 4.3 | Randbedingungsmodul für Druck, Temperatur, Feuchte, Wasserproduktionsfluss und Wärmefluss prüfen und versionieren. | 4–6 h |
| TASK 4.4 | OpenPNM-Dampfdiffusionslösung mit Kanal-RH-Randbedingung, CL-seitigem Wasserquellterm und Massenbilanz integrieren. | 4–6 h |
| TASK 4.5 | Flüssigwasserbelegung mit Dampf-/Kondensationsinformationen koppeln; alten Belegungsmodus als Fallback erhalten. | 4–6 h |
| TASK 4.6 | O2-Transport mit flüssigkeitsabhängiger Leitwertreduktion ausführen und effektive Diffusivität speichern. | 4–6 h |

**Phase-DoD:** Für jeden Betriebspunkt existieren `operating_point_input.json`,
`derived_boundary_conditions.json`, Ergebniszusammenfassungen und 3D-kompatible
Ausgabe. Die Notebook-Oberfläche enthält keine duplizierte Kernphysik.

## PHASE 5 – Verifikation, Vergleichbarkeit und Übergabe

**Sprint-Ziel:** Das Basismodell ist reproduzierbar, auditierbar und für
Vergleiche mit XRM-Visualisierung sowie einphasigen Referenzrechnungen vorbereitet.

| Task | Inhalt | Aufwand |
|---|---|---:|
| TASK 5.1 | Einheitliche Case- und Parameter-Audits für alle Eingabemodi und Modellschalter erzeugen. | 4–6 h |
| TASK 5.2 | Vergleichbare Kennwerte für Flüssigwassersättigung, Unter-Steg-/Unter-Kanal-Verteilung und effektive Diffusivität definieren. | 4–6 h |
| TASK 5.3 | Import-/Export-Schnittstelle für XRM-abstrahierte Geometrie und Visualisierungsfelder vorbereiten. | 4–6 h |
| TASK 5.4 | Einphasige Referenzfälle für Permeabilität/Diffusivität und strukturierte Regressionstests aufsetzen. | 4–6 h |
| TASK 5.5 | Validierungs- und Vergleichsrunner mit konsistenten Output-Ordnern, Plot-Manifests und Fehlerprotokollen stabilisieren. | 4–6 h |
| TASK 5.6 | Technische Modellgrenzen, Konfigurationsreferenz und reproduzierbare Ausführungsbefehle dokumentieren. | 4–6 h |

**Phase-DoD:** Ein Dritter kann definierte Betriebspunkte und Modelloptionen aus
Konfigurationen reproduzierbar ausführen und die resultierenden Eingaben,
Randbedingungen, Kennwerte und Visualisierungen nachvollziehen.

## Priorisierte Reihenfolge

1. PHASE 1 und PHASE 2 liefern das aktuelle qualitative Design-Screening.
2. PHASE 3 verbessert die Abbildung der Groove-Grenzfläche bei moderatem
   Zusatzaufwand.
3. PHASE 4 bildet das eigentliche AP-7.1-Basismodell des repräsentativen
   GDL-Volumens.
4. PHASE 5 stellt Reproduzierbarkeit und die Vorbereitung von XRM-/GeoDict-
   Vergleichen sicher.
