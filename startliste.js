// Start list: say = what you mouth, text = what gets inserted, action = editing command.
export const STARTLISTE = [
  { say: 'Ja', text: 'Ja.' },
  { say: 'Nein', text: 'Nein.' },
  { say: 'Okay, mach so', text: 'Okay, mach so.' },
  { say: 'Stopp', text: 'Stopp, warte kurz.' },
  { say: 'Weiter', text: 'Weiter.' },
  { say: 'Danke', text: 'Danke!' },
  { say: 'Status', text: '/status' },
  { say: 'Sichern', text: '/sichern' },
  { say: 'Übergabe', text: '/uebergabe' },
  { say: 'Weiter mit Planwerk', text: '/weiter planwerk' },
  { say: 'Erklär genauer', text: 'Erklär mir das bitte genauer.' },
  { say: 'Kurz zusammenfassen', text: 'Fass das bitte kurz zusammen.' },
  { say: 'Nächster Schritt', text: 'Was ist der nächste Schritt?' },
  { say: 'So umsetzen', text: 'Ja, so umsetzen und pushen.' },
  { say: 'Bitte anders', text: 'Nein, bitte anders:' },
  { say: 'Nochmals prüfen', text: 'Prüf das bitte nochmals.' },
  { say: 'Bin gleich zurück', text: 'Bin gleich zurück.' },
  { say: 'Bin in einer Sitzung', text: 'Bin gerade in einer Sitzung, ich melde mich später.' },
  { say: 'Ruf mich an', text: 'Kannst du mich kurz anrufen?' },
  { say: 'Neue Zeile', action: 'newline' },
  { say: 'Löschen', action: 'undo' },
  { say: 'Kopieren', action: 'copy' }
];

export const ACTIONS = { newline: 'Befehl: neue Zeile', undo: 'Befehl: letztes löschen', copy: 'Befehl: kopieren' };
