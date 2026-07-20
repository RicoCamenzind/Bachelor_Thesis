# 27.03
Ausreisse bei den Umfragen:

| sid    | Titel                                      | ResponsrRate | # Invites | # Submits |
| ------ | ------------------------------------------ | ------------ | --------- | --------- |
| 242579 | SRG Wahlbarometer - März 2023 (SRG)        | 0.946759     | 3193      | 3023      |
| 226620 | So wohnt und kocht die Schweiz (IKEA)      | 0.937500     | 16        | 15        |
| 345564 | Schweizer Landwirtschaftspolitik (2020)    | 0.863884     | 551       | 476       |
| 632496 | Liebe, Streit und Konflikte in Beziehungen | 0.859694     | 1176      | 1011      |
| 623950 | Zürcher Gesundheitswesen                   | 0.842424     | 825       | 695       |
| 888367 | Regulierung von Tabakwerbung               | 0.832990     | 970       | 808       |

- [X] performance score integrate into model
	- [X] use different score metrics
- combination of both scores -> improvement?
- different package for RandomForest -> look at xgboost
- [X] cuda optimization for RF


# 10.04
- Performance Metrik nur geringe Verbesserung, jedoch deutlichen Einfluss (0.19% der Varianz erklärt)
- 'log' war um 0.01 - 0.02 besser als die anderen Funktionen auf den Baseparametern
- CUDA funktioniert nicht auf Mac, zudem benötigt das Training nur rund 5min, dementsprechend nicht notwendig
- Increased max depth -> Attribute der Person werden etwas wichtiger (7 - 9% anstelle von 3 - 7%)
- Testwerte ändern sich nicht signifikant auch beim verändern von tiefe, Fenster Grössen, stride Grösse, min samples leaf, anzahl Bäumen etc...
- Decision threshold könnte noch untersucht werden, da dieser momentan bei 0.5 liegt
- Briar Score ist momentan schlechter Indikator, da die ausgegebenen werte keine Wahrscheinlichkeiten sondern nur Rankings sind

- [x] RF nur mit performance als baseline um effektives Modell zu vergleichen
- [x] Decision threshold zu erst "von hand" zwischen 0.01 und 1 variieren und falls einfluss, automatisiert testen
	- [x] decision threshold zwischen 0 und 1 evaluieren um beste AOC - ROC zu finden
		- [x] Aus Training set X% (Personen/ Umfragen, beides okey) auslassen um dann decision threshold zu evaluieren um dann auf Test zu verifizieren
- [x] findings festhalten (inkl. parameter) sowie zusammenfassen
- [x] Metriken visualisieren
- [x] (random signifikanz test ("hitchhiker sky to the significance testing") -> Slides anfragen an Simone)
- [x] Related work zu time-series/ windows (Gerold DSI -> Timeseries prediction)

---
# 8.5
## Geleistete Arbeiten/ Erkenntnisse
- Decision threshold variieren bringt keine (wirkliche) Verbesserung
	- einzige leichte Verbesserung bei 0.6 von f1 score von 0.01 wobei alle anderen Metriken gleich bleiben
- Performance Score alleine ist schlechter als mit anderen Parametern, jedoch trotzdem noch erstaunlich gut
- Random Signifikanz Test bestätigt, dass die Resultate kein Zufall sind (mean von 0 über alle 25 Folds)
- ---
## Zukünftige ToDo's 
- [ ] Quellen finden
	- [ ] Metriken
	- [ ] Bisherige Arbeiten
	- [ ] "Forschungslücke"
	- [ ] Benutzte Ansätze
- [ ] Arbeit beginnen zu schreiben

- BA Departement? Infk? 
	- -> IFI (inkl Deckblatt)
- BA Fakultät? WWF? 
	- -> WWF
- Supervisor? Simon oder Lena?
	- -> Referent Lena, Betreuer Simon
- Anzahl Quellen?
	- -> Rechtfertigung bzgl Sampling für Umfragen (mehr aus Anwendersicht und nicht nur technisch)
	- Bias durch Sampling (verstärkt durch verbesserte modellierung der Teilnehmer/ vorhersage wer teilnimmt an Umfragen -> Willig Umfragen teilzunehmen muss nicht abbildung von Gesamtbevölkerung heissen)
	- Mögliche Future work: CL relativ wenig, da zu wenig Daten zur kategorisierung der Umfragen (Umfrage Texte/ Fragen evtl verwenden)
	- ~15 gutes Mindestmass
	- Andere Ansätze? Wieso genau dieser Ansatz?

- [ ] Grafiken erstellen
	- [ ] Datenzusammensetzung
		- [ ] Vergleich mit Bevölkerungsdaten?
	- [ ] Clustering
	- [ ] Hyperparameter
		- [ ] Resultate
	- [ ] Metriken

# 22.05
- [x] Baseline = Performance metrik as is
- [ ] Features are already meaningful thus lead to a "explainable" AI, helps understand what the AI/ Model takes into account
- [ ] Better title, e.g something like Timeseries approach using sliding windows
- [ ] Validate research gap using AI research feature if this actually exists to this extent
- [ ] Make sure to point out that the text-based-attributes were not consistent/ not enough information content/ too sparse
- [ ] include Text data for the clustering that they were not useful enough
- [x] Use score as baseline directly
	- [x] Normalized?
- [ ] make randomforest with 10, 500 and 1000 trees and use ranking metric to measure robustness
- [ ] Also include the performance metric in a randomforest run and also include those scores in the analysis for the attributes
- [ ] include motivation
- [ ] include why it did not work
- [ ] keep it general, not Sotomo but e.g. "panel invitations"
- [ ] Have actual textual data for each survey making it possible to cluster surveys/ describe the surveys properly, this might be interesting approach

# 05.06
- [ ] Verbesserung relativ zu "Fehlerrate" anschauen (80% -> 85% bzw. 20% -> 15%)