# Lippen-Tastatur

Lautlos sprechen statt tippen: Die Frontkamera liest eingelernte Sätze und Befehle von den Lippen und macht Text daraus. Der Text wird kopiert und kann in jeden Chat eingefügt werden.

Läuft komplett im Browser (Handy und PC). Kein Bild und keine Aufnahme verlässt das Gerät. Die Gesichtserkennung ist MediaPipe Face Landmarker (Google, Apache 2.0) und wird beim ersten Start einmalig geladen.

## Benutzen
1. Seite öffnen, «Kamera starten», Kamera erlauben.
2. Reiter «Einlernen»: «Alle offenen einlernen», jeden Satz 5× lautlos sprechen (Knopf halten, am PC Leertaste).
3. Reiter «Sprechen»: Knopf halten, Satz lautlos sprechen, loslassen. Der Text wird eingefügt und kopiert.
4. Falsch erkannt? Den richtigen Vorschlag antippen, die App lernt dazu.
5. Am Handy im Browser-Menü «Zum Startbildschirm hinzufügen», dann läuft sie wie eine App, auch offline.

## Grenzen
Erkannt werden nur eingelernte Sätze, kein freier Text. Freies Lippenlesen auf Deutsch gibt es heute nicht zuverlässig.

## Entwicklung
- `lip.js`: Lippenmerkmale und Erkennung (Dynamic Time Warping), ohne Oberfläche
- `app.js`, `index.html`, `style.css`: Oberfläche
- `startliste.js`: Startliste
- Test: `node test/lip.test.mjs`
- Quelle und Projektnotizen: Werkstatt-Repo, `projekte/lippen-tastatur/`
