"""Deterministic German ticket templates per intent.

Each intent has a list of (template, slot-fills) that combine into realistic short
tickets. No randomness at import time; the generator seeds selection.
"""

from __future__ import annotations

# {slot} placeholders filled from SLOTS below. Kept varied so the classifier task
# is non-trivial (paraphrases, no single keyword suffices).
TEMPLATES: dict[str, tuple[str, ...]] = {
    "rechnung": (
        "Auf meiner {doc} vom {monat} wurde ein falscher Betrag berechnet.",
        "Ich habe eine {doc} erhalten, obwohl ich bereits bezahlt habe.",
        "Warum wurde mir diesen Monat {geld} Euro zu viel abgebucht?",
        "Können Sie mir bitte eine Kopie meiner {doc} zusenden?",
        "Die Mehrwertsteuer auf der letzten {doc} scheint nicht zu stimmen.",
        "Meine Zahlung wurde doppelt abgebucht, ich bitte um Rückerstattung.",
    ),
    "technisches_problem": (
        "Die {app} stürzt beim Öffnen sofort ab und zeigt einen Fehler.",
        "Seit dem letzten Update funktioniert der {feature} nicht mehr.",
        "Ich bekomme ständig eine Fehlermeldung beim Speichern.",
        "Die Seite lädt bei mir nur eine weisse Ansicht, nichts passiert.",
        "Der {feature} reagiert extrem langsam und friert dann ein.",
        "Nach dem Login sehe ich nur einen Ladebalken, der nie fertig wird.",
    ),
    "kuendigung": (
        "Ich möchte meinen Vertrag zum {monat} kündigen.",
        "Bitte bestätigen Sie mir die Kündigung meines Abos.",
        "Wie kann ich mein Abonnement fristgerecht beenden?",
        "Ich will nicht mehr verlängern, bitte den Vertrag auflösen.",
        "Meine Kündigung habe ich geschickt, aber keine Bestätigung erhalten.",
        "Zum Ende der Laufzeit möchte ich das Abo nicht fortführen.",
    ),
    "lieferung": (
        "Mein Paket sollte am {monat} da sein, ist aber nie angekommen.",
        "Die Sendungsverfolgung zeigt seit Tagen keinen Fortschritt.",
        "Ich habe die falsche Ware geliefert bekommen.",
        "Wann wird meine Bestellung {geld} endlich verschickt?",
        "Das Paket kam beschädigt bei mir an.",
        "Können Sie den Lieferstatus meiner Bestellung prüfen?",
    ),
    "konto_zugang": (
        "Ich kann mich nicht mehr in mein Konto einloggen.",
        "Das Zurücksetzen meines Passworts funktioniert nicht.",
        "Mein Account wurde offenbar gesperrt, warum?",
        "Ich erhalte den Bestätigungscode für den Login nicht.",
        "Wie kann ich die E-Mail-Adresse meines Kontos ändern?",
        "Die Zwei-Faktor-Authentifizierung lässt mich nicht mehr rein.",
    ),
    "produkt_frage": (
        "Unterstützt die {app} auch den Export nach PDF?",
        "Gibt es den {feature} auch im günstigeren Tarif?",
        "Ist das Produkt mit meinem älteren Gerät kompatibel?",
        "Welche Unterschiede gibt es zwischen den Abo-Stufen?",
        "Kann ich den {feature} vor dem Kauf kostenlos testen?",
        "Wie viele Nutzer kann ich in einem Team-Konto anlegen?",
    ),
}

SLOTS: dict[str, tuple[str, ...]] = {
    "doc": ("Rechnung", "Abrechnung", "Faktura", "Monatsrechnung"),
    "monat": ("Januar", "März", "Juni", "September", "Dezember"),
    "geld": ("12", "29", "49", "99", "150"),
    "app": ("App", "Software", "Anwendung", "Web-App"),
    "feature": ("Export", "Kalender", "Sync", "Filter", "Editor"),
}
