# Lippen-Tastatur

Lautlos sprechen statt tippen: Die Frontkamera liest eingelernte Sätze und Befehle von den Lippen und macht Text daraus. Der Text wird kopiert und kann in jeden Chat eingefügt werden.

Läuft komplett im Browser (Handy und PC). Kein Bild und keine Aufnahme verlässt das Gerät. Die Gesichtserkennung ist MediaPipe Face Landmarker (Google, Apache 2.0) und wird beim ersten Start einmalig geladen.

## Benutzen
1. Seite öffnen, «Kamera starten», Kamera erlauben.
2. Reiter «Einlernen»: «Satz-Training starten». Den Trainingstext Wort für Wort lautlos sprechen und nach jedem Wort die Lippen 3 s geschlossen halten. Die App lernt jedes Wort einzeln (3 Durchgänge).
3. «Gelerntes herunterladen» tippen und die Datei aufbewahren. Beim nächsten Mal oder auf einem anderen Gerät mit «Gelerntes laden» zurückholen.
4. Reiter «Sprechen»: «Zuhören starten», Wörter lautlos sprechen, nach jedem Wort 3 s Lippen zu. Jedes Wort erscheint nach der Pause, der Text wird kopiert.
5. Falsch erkannt? Den richtigen Vorschlag antippen, die App lernt dazu.
6. Am Handy im Browser-Menü «Zum Startbildschirm hinzufügen», dann läuft sie wie eine App, auch offline.

## Grenzen
Erkannt werden nur eingelernte Wörter und Sätze, kein freier Text. Eingelernte Wörter lassen sich frei kombinieren. Freies Lippenlesen auf Deutsch gibt es heute nicht zuverlässig.

## Entwicklung
- `lip.js`: Lippenmerkmale und Erkennung (Dynamic Time Warping), ohne Oberfläche
- `app.js`, `index.html`, `style.css`: Oberfläche
- `startliste.js`: Startliste
- Tests: `node test/lip.test.mjs`, `node test/segment.test.mjs`
- Quelle und Projektnotizen: Werkstatt-Repo, `projekte/lippen-tastatur/`
