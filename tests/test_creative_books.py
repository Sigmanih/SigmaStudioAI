"""Il testo non si perde e le revisioni seguono davvero la versione letta."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pytest

from core.modules.sigma_creative_lab.books import store as B, tools


@pytest.fixture
def library(monkeypatch, tmp_path):
    monkeypatch.setattr(B, "books_dir", lambda: tmp_path / "books")
    return tmp_path


def brief():
    return {"canon": ["Sigma si collega soltanto a Luca"], "style": "Terza persona vicina a Luca",
            "scope": "Un libro in due capitoli", "characters": {"Luca": "Ha poco denaro e dorme poco"},
            "narrative": "Alternare tensione e conseguenze; umorismo nei caratteri"}


def planned(count=2):
    return [{"number": i, "title": f"Titolo {i}", "objective": "Far avanzare una relazione"}
            for i in range(1, count + 1)]


def create(count=2):
    book = B.create("SIGMA")["book_id"]
    B.set_brief(book, brief(), planned(count), 0)
    return book


def save(book, number=1, text="Luca osservò la biglia.", sha="", revision=1, summary="Luca osserva il risultato."):
    return B.save_chapter(book, number, f"Titolo {number}", text, summary, sha, revision,
                          "Prima stesura o correzione motivata")


def approve(book, number=1, revision=1):
    chapter = B.get(book, number)
    for pass_name in B.PASSES:
        B.review(book, number, chapter["sha256"], revision, pass_name, "pass",
                 "Lettura del testo e dei riferimenti di continuità completata nel banco di prova.", [])


def approve_whole(book):
    from core.modules.sigma_creative_lab.books import editorial as E
    numbers = [item['number'] for item in B.get(book)['chapters']]
    for pass_name in E.FULL_PASSES:
        E.review_whole(book, E.whole_status(book)['snapshot'], pass_name, 'pass',
                       'Lettura complessiva nel banco di prova con capitoli verificati.', [], numbers)


def test_importazione_paginazione_e_originale(library):
    source = "# SIGMA\n\n## Parte I\n\n### Capitolo 1 — Uno\n\n" + "Una frase.\n\n" * 4000
    original = library / "originale.md"
    original.write_text(source, encoding="utf-8")
    book = B.create("SIGMA", original.read_text(encoding="utf-8"))
    assert book["source_sha256"] == B.digest(source)
    assert original.read_text(encoding="utf-8") == source
    first = B.get(book["book_id"], 1, limit=1000)
    assert first["has_more"] and first["next_offset"] == 1000
    text = first["text"]
    while first["has_more"]:
        first = B.get(book["book_id"], 1, first["next_offset"], 1000)
        text += first["text"]
    assert text == ("Una frase.\n\n" * 4000).strip()
    assert B.versions(book["book_id"], 1)["versions"][0]["reason"] == "Importazione originale"
    assert B.next_work(book["book_id"])["action"] == "plan"


def test_ciclo_riprendibile_e_export_non_sovrascrive(library):
    book = create()
    assert B.next_work(book)["action"] == "draft"
    save(book)
    assert B.next_work(book)["pass_name"] == "continuity"
    approve(book)
    assert B.next_work(book)["chapter"] == 2
    save(book, 2)
    draft = B.export(book)
    assert not draft["editorial_passes_complete"]
    approve(book, 2)
    assert B.next_work(book)["action"] == "review_book"
    approve_whole(book)
    assert B.next_work(book)["action"] == "complete"
    exported = B.export(book)
    assert exported["editorial_passes_complete"]
    assert exported["path"] != draft["path"] and Path(draft["path"]).is_file()
    assert "### Capitolo 2 — Titolo 2" in Path(exported["path"]).read_text(encoding="utf-8")


def test_hash_obsoleto_e_storico(library):
    book = create()
    first = save(book)
    second = save(book, text="Luca raccolse la biglia.", sha=first["sha256"])
    with pytest.raises(ValueError, match="Testo modificato"):
        save(book, text="Una correzione da un'altra lettura.", sha=first["sha256"])
    old = B.versions(book, 1, first["version"])
    assert old["text"] == "Luca osservò la biglia."
    assert B.get(book, 1)["sha256"] == second["sha256"]
    with pytest.raises(ValueError, match="Bibbia modificata"):
        save(book, sha=second["sha256"], revision=0)


def test_preview_html_non_esegue_il_testo_del_libro(library):
    book = create(1)
    save(book, text='*Sigma.*\n\n***\n\n<script>alert(1)</script>\n\n«Un dialogo.»')
    exported = B.export(book, "html")
    text = Path(exported["path"]).read_text(encoding="utf-8")
    assert '<html lang="it">' in text and '<a href="#cap-1">' in text
    assert '<em>Sigma.</em>' in text and 'Cambio di scena' in text
    assert '<script>' not in text and '&lt;script&gt;' in text
    assert not exported["editorial_passes_complete"] and exported["format"] == "html"


def test_export_pdf_conserva_testo_e_versioni(library):
    import hashlib
    fitz = pytest.importorskip("fitz")
    book = create(2)
    save(book, text='«Sigma è qui.»\n\n*Un pensiero.*\n\n**Una scelta.**\n\n<testo letterale>')
    save(book, 2, text='Il secondo capitolo non deve iniziare nella pagina precedente.')
    before = B.get(book, 1)
    result = B.export(book, 'pdf')
    content = Path(result['path']).read_bytes()
    assert content.startswith(b'%PDF-')
    assert result['sha256'] == hashlib.sha256(content).hexdigest()
    with fitz.open(stream=content, filetype='pdf') as document:
        assert len(document) == 3
        assert document.metadata['title'] == 'SIGMA'
        assert document[0].get_text().strip() == 'SIGMA'
        assert 'Sigma è qui.' in document[1].get_text()
        assert '<testo letterale>' in document[1].get_text()
        assert 'CAPITOLO 2' not in document[1].get_text()
        assert 'CAPITOLO 2' in document[2].get_text()
    assert B.get(book, 1)['sha256'] == before['sha256']
    assert B.export(book, 'pdf')['path'] != result['path']


def test_formattazione_salvata_sicura_in_html_e_pdf(library):
    from core.modules.sigma_creative_lab.books.formatting import inline_html, prose_html
    assert inline_html('***Una scelta***') == '<strong><em>Una scelta</em></strong>'
    assert inline_html('**Un *pensiero* forte**') == '<strong>Un <em>pensiero</em> forte</strong>'
    assert inline_html('**Un *pensiero***') == '<strong>Un <em>pensiero</em></strong>'
    assert inline_html('*Un **pensiero** forte*') == '<em>Un <strong>pensiero</strong> forte</em>'
    assert '<u>sottolineato</u>' in inline_html('<u>sottolineato</u>')
    assert '<s>barrato</s>' in inline_html('~~barrato~~')
    malicious = '<p align="center" onclick="alert(1)"><script>1</script></p>'
    safe = prose_html(malicious)
    assert '<script>' not in safe and '&lt;script&gt;' in safe
    assert '<p align="center" onclick=' not in safe
    book = create(1)
    text = '<p align="center">**Centro** e *corsivo*</p>\n\n<p align="right"><u>Destra</u></p>\n\n> Citazione\n\n~~Passato~~'
    save(book, text=text)
    assert B.get(book, 1)['text'] == text
    output = Path(B.export(book, 'html')['path']).read_text(encoding='utf-8')
    assert '<p class="align-center"><strong>Centro</strong> e <em>corsivo</em></p>' in output
    assert '<p class="align-right"><u>Destra</u></p>' in output
    assert 'class="align-left quotation"' in output
    assert '<s>Passato</s>' in output
    fitz = pytest.importorskip('fitz')
    with fitz.open(B.export(book, 'pdf')['path']) as document:
        spans = [span for block in document[1].get_text('dict')['blocks'] if 'lines' in block
                 for line in block['lines'] for span in line['spans']]
        center = next(span for span in spans if span['text'] == 'Centro')
        right = next(span for span in spans if span['text'] == 'Destra')
        assert center['bbox'][0] > 170
        assert right['bbox'][0] > 450
        assert any('Bold' in span['font'] for span in spans)
        assert any('Italic' in span['font'] for span in spans)


def test_parti_conservate_senza_finire_nel_capitolo(library):
    source = '# SIGMA\n\n## Parte I — Prima\n\n### Capitolo 1 — Uno\n\nUn inizio.\n\n## Parte II — Dopo\n\n### Capitolo 2 — Due\n\nUna conseguenza.'
    book = B.create('SIGMA', source)['book_id']
    assert B.get(book, 1)['text'] == 'Un inizio.'
    assert B.get(book, 2)['part_title'] == 'Parte II — Dopo'
    exported = Path(B.export(book)['path']).read_text(encoding='utf-8')
    assert '## Parte I — Prima' in exported and '## Parte II — Dopo' in exported


def test_modifica_a_monte_invalida_le_revisioni(library):
    book = create()
    first = save(book)
    save(book, 2)
    approve(book, 1)
    approve(book, 2)
    approve_whole(book)
    assert B.next_work(book)["action"] == "complete"
    save(book, text="Luca cambiò decisione.", sha=first["sha256"])
    assert B.get(book, 2)["reviews"] == {}
    assert B.next_work(book)["chapter"] == 1


def test_bibbia_nuova_invalida_approvazioni(library):
    book = create(1)
    saved = save(book)
    approve(book)
    B.set_brief(book, {**brief(), "style": "Descrizioni più concrete"}, planned(1), 1)
    assert B.get(book, 1)["reviews"] == {}
    with pytest.raises(ValueError, match="obsoleta"):
        B.review(book, 1, saved["sha256"], 1, "style", "pass", "Revisione del vecchio contesto", [])


def test_revisioni_con_citazioni_reali(library):
    book = create(1)
    saved = save(book)
    finding = {"quote": "La voce impossibile.", "issue": "Referente ambiguo", "suggestion": "Chiarire il soggetto"}
    with pytest.raises(ValueError, match="Citazione assente"):
        B.review(book, 1, saved["sha256"], 1, "clarity", "revise", "La frase non è chiara", [finding])
    finding["quote"] = "Luca osservò la biglia."
    B.review(book, 1, saved["sha256"], 1, "continuity", "pass", "Continuità verificata", [])
    B.review(book, 1, saved["sha256"], 1, "clarity", "revise", "La motivazione manca", [finding])
    task = B.next_work(book)
    assert task["action"] == "revise" and task["review"]["findings"] == [finding]
    with pytest.raises(ValueError, match="Risolvere i problemi"):
        B.review(book, 1, saved["sha256"], 1, "style", "pass", "Non basta un voto", [finding])


def test_salvataggi_concorrenti_non_perdono_testo(library):
    book = create()
    saved = save(book)
    def update(text):
        try:
            return save(book, text=text, sha=saved["sha256"])
        except ValueError:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(update, ("Prima riscrittura.", "Seconda riscrittura.")))
    assert sum(result is not None for result in results) == 1
    assert len(B.versions(book, 1)["versions"]) == 2


def test_limiti_percorsi_e_indici_paginati(library):
    with pytest.raises(ValueError):
        B.get("../config")
    with pytest.raises(ValueError):
        B.create("Titolo\n### Capitolo 2 — Iniezione")
    with pytest.raises(ValueError, match="consecutivi"):
        B.create("SIGMA", "### Capitolo 2 — Due\nTesto.")
    book = create(45)
    index = B.get(book)
    assert len(index["outline"]) == 40 and index["next_offset"] == 40
    assert len(B.get(book, offset=40)["outline"]) == 5
    with pytest.raises(ValueError, match="saltare"):
        save(book, 2)
    with pytest.raises(ValueError):
        B.get(book, chapter=True)


def test_hash_include_riepilogo_e_titolo(library):
    book = create()
    saved = save(book)
    revised = save(book, sha=saved["sha256"], summary="Riepilogo corretto: Luca cerca di distinguere una percezione.")
    assert revised["sha256"] != saved["sha256"]
    with pytest.raises(ValueError):
        save(book, sha=saved["sha256"])


def test_provider_mcp_e_route_usano_gli_stessi_esecutori(library):
    from core.harness import tool_providers
    snapshot = tool_providers.snapshot()
    try:
        names = tools.register()
        assert set(names) == set(tools.EXECUTORS)
        from core.harness.roles import DEV_ROLES
        assert "book_author" in DEV_ROLES and "book_editor" in DEV_ROLES
        assert "book_review" not in DEV_ROLES["book_author"].tools
        assert "book_save_chapter" not in DEV_ROLES["book_editor"].tools
    finally:
        tool_providers.restore(snapshot)
    from core.modules.sigma_creative_lab.mcp_server import CreativeMCPServer
    server = CreativeMCPServer()
    result = server.call_tool("book_create", {"title": "SIGMA"})
    created = json.loads(result["content"][0]["text"])
    assert created["success"]
    resource = server.read_resource("creative://books/workflow")
    assert not resource.get("isError") and "Ciclo riprendibile" in resource["contents"][0]["text"]
    from core.modules.sigma_creative_lab.books import routes
    class Handler:
        path = "/api/creative/books/get?book_id=" + created["book_id"]
        def send_json_response(self, value, status=200):
            self.result, self.status = value, status
    handler = Handler()
    routes.handle_book_get(handler)
    assert handler.status == 200 and handler.result["title"] == "SIGMA"
    handler.path += "&chapter=no"
    routes.handle_book_get(handler)
    assert handler.status == 400
