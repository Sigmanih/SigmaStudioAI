"""L'OCR del lettore: quali pagine si riconoscono, quando si chiama la visione, quando la si scarta.

Tesseract vero solo nella prova che lo richiede (saltata se non installato); il modello
di visione e' sempre finto: nessuna prova tocca la GPU.
"""
import io

import pytest

fitz = pytest.importorskip("fitz")

from core.modules.sigma_knowledge.lettore import estrazione as E  # noqa: E402
from core.modules.sigma_knowledge.lettore import ocr  # noqa: E402

pytestmark = pytest.mark.moduli

FRASE = ("La fotosintesi trasforma la luce del sole in energia chimica che la pianta "
         "conserva negli zuccheri prodotti dalle foglie verdi durante il giorno. ")


def _pdf_scansionato(percorso, pagine_testo=0, pagine_immagine=2):
    """Un PDF con alcune pagine di testo vero e altre fatte solo di un'immagine del testo."""
    sorgente = fitz.open()
    for i in range(pagine_immagine):
        p = sorgente.new_page()
        p.insert_textbox(fitz.Rect(50, 50, 545, 790), f"Pagina scansionata {i + 1}. " + FRASE * 6, fontsize=12)
    doc = fitz.open()
    for i in range(pagine_testo):
        p = doc.new_page()
        p.insert_textbox(fitz.Rect(50, 50, 545, 790), f"Pagina con testo {i + 1}. " + FRASE * 6, fontsize=12)
    for p in sorgente:
        pix = p.get_pixmap(dpi=200, colorspace=fitz.csGRAY)
        nuova = doc.new_page(width=p.rect.width, height=p.rect.height)
        nuova.insert_image(nuova.rect, pixmap=pix)
    doc.save(str(percorso))
    return percorso


def _tsv(parole):
    """TSV di Tesseract con una parola per riga: (blocco, paragrafo, riga, confidenza, testo)."""
    righe = ["level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"]
    for i, (b, par, riga, conf, testo) in enumerate(parole):
        righe.append(f"5\t1\t{b}\t{par}\t{riga}\t{i}\t0\t0\t10\t10\t{conf}\t{testo}")
    return "\n".join(righe)


def test_il_tsv_diventa_righe_e_paragrafi_con_la_confidenza():
    r = ocr._testo_da_tsv(_tsv([(1, 1, 1, 96, "Prima"), (1, 1, 1, 94, "riga"), (1, 1, 2, 40, "seconda"),
                                (1, 2, 1, 90, "Nuovo"), (1, 2, 1, -1, "")]))
    assert r["testo"] == "Prima riga\nseconda\n\nNuovo"
    assert r["incerte"] == 0.25
    assert r["sicure"] == ["Prima", "riga", "Nuovo"]
    assert 70 < r["confidenza"] < 80


def test_le_pagine_difficili_sono_incerte_o_piene_di_simboli():
    buona = {"testo": FRASE, "confidenza": 92.0, "incerte": 0.02}
    assert ocr.motivo_difficile(buona) is None
    assert ocr.motivo_difficile(dict(buona, confidenza=70.0)).startswith("confidenza")
    assert "incerte" in ocr.motivo_difficile(dict(buona, incerte=0.3))
    assert ocr.motivo_difficile(dict(buona, testo="x = a + b ^ 2 = {c} < d " * 5)) == "formule"
    assert ocr.motivo_difficile({"testo": "", "confidenza": 0.0, "incerte": 1.0}) is None


def test_l_accordo_scopre_una_trascrizione_inventata():
    sicure = FRASE.split() * 2
    assert ocr.accordo(FRASE, sicure) == 1.0
    assert ocr.accordo("Il ciclo di Krebs avviene nei mitocondri delle cellule animali.", sicure) < 0.2
    # Troppe poche parole sicure (una pagina di formule): nessun giudizio, si tiene la visione.
    assert ocr.accordo("qualunque", ["Teorema", "dimostrazione"]) is None


def test_solo_le_pagine_scansionate_vanno_all_ocr(tmp_path, monkeypatch):
    percorso = _pdf_scansionato(tmp_path / "misto.pdf", pagine_testo=2, pagine_immagine=1)
    monkeypatch.setattr(ocr, "disponibile", lambda: True)
    monkeypatch.setattr(ocr, "vista_utilizzabile", lambda: False)
    chiamate = []

    def finto(png):
        chiamate.append(len(png))
        return {"testo": "Testo riconosciuto. " + FRASE, "confidenza": 91.0, "incerte": 0.01, "sicure": []}
    monkeypatch.setattr(ocr, "riconosci_immagine", finto)
    libro = E.estrai(percorso)
    assert len(chiamate) == 1
    assert libro["pagine"][2]["fonte"] == "tesseract" and "riconosciuto" in libro["pagine"][2]["testo"]
    assert "fonte" not in libro["pagine"][0]
    assert libro["ocr"] == {"pagine": 1, "visione": 0, "incerte": 0, "secondi": libro["ocr"]["secondi"]}


def test_senza_tesseract_la_scansione_si_rifiuta_dicendo_cosa_installare(tmp_path, monkeypatch):
    percorso = _pdf_scansionato(tmp_path / "scansione.pdf")
    monkeypatch.setattr(ocr, "disponibile", lambda: False)
    with pytest.raises(ValueError, match="Tesseract"):
        E.estrai(percorso)


def test_la_cache_evita_di_rifare_l_ocr(tmp_path, monkeypatch):
    percorso = _pdf_scansionato(tmp_path / "scansione.pdf")
    monkeypatch.setattr(ocr, "disponibile", lambda: True)
    monkeypatch.setattr(ocr, "vista_utilizzabile", lambda: False)
    monkeypatch.setattr(ocr, "riconosci_immagine",
                        lambda png: {"testo": FRASE * 3, "confidenza": 95.0, "incerte": 0.0, "sicure": []})
    cache = tmp_path / "ocr.jsonl"
    avanzamenti = []
    E.estrai(percorso, cache, lambda fatte, tot, vista: avanzamenti.append((fatte, tot)))
    assert avanzamenti[-1] == (2, 2)

    def vietato(png):
        raise AssertionError("pagina gia' riconosciuta")
    monkeypatch.setattr(ocr, "riconosci_immagine", vietato)
    assert E.estrai(percorso, cache)["ocr"]["pagine"] == 2


@pytest.mark.parametrize("trascrizione, fonte", [
    (FRASE * 3, "visione"),
    ("Il ciclo di Krebs avviene nei mitocondri. " * 6, "tesseract"),
])
def test_la_visione_si_tiene_solo_se_concorda_con_le_parole_sicure(tmp_path, monkeypatch, trascrizione, fonte):
    percorso = _pdf_scansionato(tmp_path / "scansione.pdf", pagine_immagine=1)
    monkeypatch.setattr(ocr, "disponibile", lambda: True)
    monkeypatch.setattr(ocr, "vista_utilizzabile", lambda: True)
    monkeypatch.setattr(ocr, "riconosci_immagine", lambda png: {
        "testo": FRASE * 3, "confidenza": 65.0, "incerte": 0.3, "sicure": FRASE.split() * 3})
    viste = []

    def vista_finta(jpeg):
        viste.append(jpeg[:3])
        return trascrizione
    monkeypatch.setattr(ocr, "trascrivi_con_vista", vista_finta)
    libro = E.estrai(percorso)
    assert viste == [b"\xff\xd8\xff"]  # la pagina va alla visione in JPEG
    assert libro["pagine"][0]["fonte"] == fonte
    assert libro["ocr"]["visione"] == (1 if fonte == "visione" else 0)


def test_tesseract_vero_legge_una_pagina_scansionata(tmp_path, monkeypatch):
    if not ocr.disponibile():
        pytest.skip("Tesseract non installato")
    monkeypatch.setenv("SIGMA_OCR_VISTA", "mai")
    libro = E.estrai(_pdf_scansionato(tmp_path / "scansione.pdf"))
    testo = libro["pagine"][1]["testo"].lower()
    assert "fotosintesi" in testo and "zuccheri" in testo
    assert libro["pagine"][1]["confidenza"] > 80
