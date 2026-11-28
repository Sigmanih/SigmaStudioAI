"""Il lettore di libri: capitoli dall'indice, blocchi, citazioni verificate, mappa, domande, rotte.

Il modello e' un generatore finto: si prova tutto il percorso senza GPU.
"""
import json
import re
import shutil

import pytest

fitz = pytest.importorskip("fitz")

from core.modules.sigma_knowledge.lettore import appunti as A  # noqa: E402
from core.modules.sigma_knowledge.lettore import estrazione as E  # noqa: E402
from core.modules.sigma_knowledge.lettore import lavori as L  # noqa: E402
from core.modules.sigma_knowledge.lettore import sintesi as S  # noqa: E402

pytestmark = pytest.mark.moduli

FRASE = "La fotosintesi trasforma la luce in energia chimica nelle piante verdi."


@pytest.fixture
def pdf(tmp_path):
    doc = fitz.open()
    for c in range(3):
        for p in range(4):
            pagina = doc.new_page()
            pagina.insert_textbox(fitz.Rect(40, 40, 560, 800), f"Capitolo {c + 1}, pagina {p + 1}. " + FRASE * 20,
                                  fontsize=10)
    doc.set_toc([[1, "Introduzione", 1], [1, "La luce", 5], [1, "Le piante", 9]])
    percorso = tmp_path / "prova.pdf"
    doc.save(str(percorso))
    return percorso


def finto(prompt, massimo):
    if prompt.startswith("Stai leggendo"):
        n = int(re.search(r"\[p\. (\d+)\]", prompt).group(1))
        return "Ecco gli appunti:\n```json\n" + json.dumps({
            "punti": [{"testo": "La fotosintesi produce energia", "pagina": n}],
            "concetti": [{"nome": "Fotosintesi", "definizione": "luce in energia chimica", "pagina": n},
                         {"nome": "Piante verdi", "definizione": "organismi", "pagina": n}],
            "relazioni": [{"da": "Fotosintesi", "a": "Piante verdi", "tipo": "avviene in"}],
            "citazioni": [{"testo": "La fotosintesi trasforma la luce in energia chimica", "pagina": n},
                          {"testo": "Una frase inventata che nel libro non esiste affatto", "pagina": n}],
            "domande": ["Quanto e' efficiente?"],
        }) + "\n```"
    return "riassunto di prova (p. 1)"


def test_i_capitoli_vengono_dall_indice(pdf):
    libro = E.estrai(pdf)
    assert [(c["titolo"], c["da"], c["a"]) for c in libro["capitoli"]] == [
        ("Introduzione", 1, 4), ("La luce", 5, 8), ("Le piante", 9, 12)]
    assert [b["pagine"] for b in E.blocchi(libro)] == [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]


def test_senza_indice_le_parti_sono_grandi_quanto_un_blocco(tmp_path):
    testo = tmp_path / "libro.txt"
    testo.write_text(("Paragrafo di prova con abbastanza parole. " * 30 + "\n\n") * 200, encoding="utf-8")
    libro = E.estrai(testo)
    assert len(libro["capitoli"]) < len(libro["pagine"]) / 3


def test_un_pdf_senza_testo_ne_immagini_si_rifiuta(tmp_path):
    doc = fitz.open()
    doc.new_page()
    vuoto = tmp_path / "vuoto.pdf"
    doc.save(str(vuoto))
    with pytest.raises(ValueError, match="testo leggibile"):
        E.estrai(vuoto)


def test_le_citazioni_inventate_si_scartano(pdf):
    libro = E.estrai(pdf)
    a = A.appunti_del_blocco(E.blocchi(libro)[0], libro, finto)
    assert [c["testo"] for c in a["citazioni"]] == ["La fotosintesi trasforma la luce in energia chimica"]
    assert a["citazioni_scartate"] == 1


def test_una_pagina_fuori_dal_blocco_si_toglie_ma_il_punto_resta():
    verificati = A.verifica({"punti": [{"testo": "idea", "pagina": 99}]}, {1: "testo"}, [1, 2])
    assert verificati["punti"] == [{"testo": "idea", "pagina": None}]


def test_json_con_virgole_finali():
    assert A.estrai_json('{"punti": [1, 2,],}') == {"punti": [1, 2]}


def test_la_lettura_intera_e_riprendibile(pdf, tmp_path, monkeypatch):
    monkeypatch.setattr(L, "cartella_radice", lambda: tmp_path / "works")
    (tmp_path / "works").mkdir()
    libro_id = "abcdefabcdef"
    cartella = tmp_path / "works" / libro_id
    cartella.mkdir()
    shutil.copy(pdf, cartella / "originale.pdf")
    (cartella / "stato.json").write_text(json.dumps({"id": libro_id, "nome_file": "Fotosintesi.pdf"}),
                                         encoding="utf-8")
    chiamate = []

    def contato(prompt, massimo):
        chiamate.append(prompt[:20])
        return finto(prompt, massimo)

    ris = L.esegui_lettura(libro_id, contato)
    assert ris["titolo"] == "Fotosintesi"
    assert ris["citazioni_scartate"] == 3
    assert "mindmap" in ris["mappa"]["mermaid"] and ris["mappa"]["archi"]
    assert (cartella / "appunti.md").read_text(encoding="utf-8").startswith("# Fotosintesi")
    # Rilancio: gli appunti dei blocchi gia' letti non si rigenerano.
    letture = sum(1 for c in chiamate if c.startswith("Stai leggendo"))
    L.esegui_lettura(libro_id, contato)
    assert sum(1 for c in chiamate if c.startswith("Stai leggendo")) == letture


def test_la_risposta_usa_le_pagine_pertinenti(pdf):
    libro = E.estrai(pdf)
    libro["pagine"][6]["testo"] += " Il cloroplasto contiene la clorofilla."
    fonti = S.passaggi_per("dove si trova la clorofilla nel cloroplasto?", libro)
    assert fonti[0]["pagina"] == 7


def test_le_rotte_rifiutano_percorsi_fuori_dai_file_utente(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from core.modules.sigma_knowledge.lettore.rotte import router
    app = FastAPI()
    app.include_router(router, prefix="/api/lettore")
    client = TestClient(app)
    esterno = tmp_path / "fuori.pdf"
    esterno.write_bytes(b"%PDF")
    r = client.post("/api/lettore/libri", json={"nome_file": "fuori.pdf", "percorso": str(esterno)})
    assert r.status_code == 400
    assert client.get("/api/lettore/libri/../../etc").status_code in (400, 404)
    assert client.post("/api/lettore/libri", json={"nome_file": "x.exe", "dati": "AAAA"}).status_code == 400
