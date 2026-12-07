"""La proposta di Sigma rispetta il punto scelto e non salva il libro."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from core.modules.sigma_creative_lab.books import paragraphs as P, store as B


@pytest.fixture
def insertion(monkeypatch, tmp_path):
    monkeypatch.setattr(B, "books_dir", lambda: tmp_path / "books")
    book_id = B.create("La prova", "### Capitolo 1 — Il cortile\n\nLuca chiuse la porta.\n\nLa strada era vuota.")["book_id"]
    current = B.get(book_id, 1)
    return {"book_id": book_id, "chapter": 1, "description": "Aggiungi una reazione trattenuta di Luca",
            "before": "Luca chiuse la porta.", "after": "\n\nLa strada era vuota.",
            "expected_sha256": current["sha256"], "expected_revision": 0}


def test_proposta_non_modifica_testo_o_storico(monkeypatch, insertion):
    captured = []
    def generate(messages, model):
        captured.append(messages)
        return "Rimase con le dita sulla maniglia, aspettando un rumore che non arrivò."
    monkeypatch.setattr(P, "_generate", generate)
    before = B.get(insertion["book_id"], 1)
    versions = B.versions(insertion["book_id"], 1)
    result = P.propose(**insertion)
    assert result["saved"] is False
    assert "maniglia" in result["text"]
    assert B.get(insertion["book_id"], 1) == before
    assert B.versions(insertion["book_id"], 1) == versions
    assert insertion["description"] in captured[0][1]["content"]
    assert insertion["before"] in captured[0][1]["content"]
    assert "La strada era vuota." in captured[0][1]["content"]


def test_contesto_di_canone_e_piano_con_budget(monkeypatch, insertion):
    B.set_brief(insertion["book_id"], {"canon": ["Luca non ha la chiave"], "style": "Terza persona, passato",
        "scope": "Un capitolo", "characters": {"Luca": "Controlla ogni gesto"}, "narrative": "Tensione trattenuta"},
        [{"number": 1, "title": "Il cortile", "objective": "Far uscire Luca"}], 0)
    insertion["expected_revision"] = 1
    insertion["before"] = "x" * 6000
    insertion["after"] = "y" * 4000
    def generate(messages, model):
        prompt = messages[1]["content"]
        assert "Luca non ha la chiave" in prompt and "Far uscire Luca" in prompt
        assert len(prompt) < 21000
        context = json.loads(prompt.split("CONTESTO NARRATIVO\n")[1].split("\nRICHIESTA DELL'AUTORE")[0])
        assert len(context["testo_prima_del_punto"]) == 3500
        assert len(context["testo_dopo_il_punto"]) == 2000
        return "Un passo soltanto, poi un altro."
    monkeypatch.setattr(P, "_generate", generate)
    assert P.propose(**insertion)["text"].startswith("Un passo")


def test_hash_obsoleto_non_avvia_inferenza(monkeypatch, insertion):
    insertion["expected_sha256"] = "0" * 64
    def forbidden(*args):
        pytest.fail("Una versione superata non deve avviare inferenza")
    monkeypatch.setattr(P, "_generate", forbidden)
    with pytest.raises(ValueError, match="libro è cambiato"):
        P.propose(**insertion)


def test_revisione_di_un_paragrafo_non_salva_ne_duplica_il_testo(monkeypatch, insertion):
    def generate(messages, model):
        assert "sostituirà" in messages[0]["content"]
        assert "passaggio_da_rivedere" in messages[1]["content"]
        assert "Luca chiuse la porta." in messages[1]["content"]
        return "Luca accostò la porta senza fare rumore."
    monkeypatch.setattr(P, "_generate", generate)
    before = B.get(insertion["book_id"], 1)
    result = P.propose(**insertion, operation="rewrite", selected_text="Luca chiuse la porta.")
    assert result["saved"] is False and "accostò" in result["text"]
    assert B.get(insertion["book_id"], 1) == before


def test_revisione_richiede_il_passaggio_originale(monkeypatch, insertion):
    with pytest.raises(ValueError, match="Passaggio da rivedere"):
        P.propose(**insertion, operation="rewrite", selected_text="")


def test_rifiuta_proposta_se_cambia_il_libro(monkeypatch, insertion):
    def concurrent_change(messages, model):
        B.save_chapter(insertion["book_id"], 1, "Il cortile", "Luca tornò indietro.", "Luca rientra.",
                       insertion["expected_sha256"], 0, "Modifica concorrente")
        return "Si fermò."
    monkeypatch.setattr(P, "_generate", concurrent_change)
    with pytest.raises(ValueError, match="durante la generazione"):
        P.propose(**insertion)
    assert B.get(insertion["book_id"], 1)["text"] == "Luca tornò indietro."


@pytest.mark.parametrize("output", ["", "x" * 6001, "```markdown\nUn paragrafo.\n```", "### Capitolo 2 — Altro\n\nUn paragrafo."])
def test_rifiuta_risposte_non_utilizzabili(monkeypatch, insertion, output):
    monkeypatch.setattr(P, "_generate", lambda *_: output)
    with pytest.raises((ValueError, RuntimeError)):
        P.propose(**insertion)


def test_errore_di_inferenza_non_modifica_il_libro(monkeypatch, insertion):
    def failed(*args):
        raise RuntimeError("Motore non disponibile")
    monkeypatch.setattr(P, "_generate", failed)
    before = B.get(insertion["book_id"], 1)
    with pytest.raises(RuntimeError, match="Motore non disponibile"):
        P.propose(**insertion)
    assert B.get(insertion["book_id"], 1) == before


def test_rifiuta_proposta_se_cambia_un_capitolo_precedente(monkeypatch, insertion):
    book_id = B.create("Due capitoli", "### Capitolo 1 — Prima\n\nLuca esce.\n\n### Capitolo 2 — Dopo\n\nLuca aspetta.")["book_id"]
    B.set_brief(book_id, {"canon": ["Luca cammina"], "style": "Italiano", "scope": "Due capitoli",
        "characters": {"Luca": "Solo"}, "narrative": "Attesa"},
        [{"number": 1, "title": "Prima", "objective": "Far uscire Luca"}, {"number": 2, "title": "Dopo", "objective": "Mostrare l’attesa"}], 0)
    def upstream_change(*args):
        previous = B.get(book_id, 1)
        B.save_chapter(book_id, 1, "Prima", "Luca rientra.", "Luca torna a casa.", previous["sha256"], 1, "Cambio di continuità")
        return "Il silenzio durò a lungo."
    monkeypatch.setattr(P, "_generate", upstream_change)
    insertion.update(book_id=book_id, chapter=2, expected_revision=1, expected_sha256=B.get(book_id, 2)["sha256"])
    with pytest.raises(ValueError, match="contesto narrativo è cambiato"):
        P.propose(**insertion)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node non installato")
def test_formattazione_selezione_e_allineamento_senza_perdita_di_testo():
    module = Path(__file__).resolve().parents[1] / "sigma_studio/src/modules/sigma_creative_lab/Books/bookFormatting.js"
    script = "import assert from 'node:assert/strict'; import {formatSelection as f, paragraphFormat, inlineTokens} from " + json.dumps(module.as_uri()) + ";\n" + r"""
const source = 'Una 🌿 frase.';
const word = source.indexOf('frase');
const bold = f(source, word, word + 5, 'bold');
assert.equal(bold.text, 'Una 🌿 **frase**.');
assert.equal(f(bold.text, bold.start, bold.end, 'bold').text, source);
const both = f(bold.text, bold.start, bold.end, 'italic');
assert.equal(both.text, 'Una 🌿 ***frase***.');
assert.equal(f(both.text, both.start, both.end, 'italic').text, bold.text);
assert.equal(f('***insieme***', 0, 13, 'bold').text, '*insieme*');
const empty = f('', 0, 0, 'italic');
assert.equal(empty.text.slice(empty.start, empty.end), 'testo');
const two = 'Uno.\n\nDue.\n\nTre.';
const center = f(two, 6, 10, 'center');
assert.equal(center.text, 'Uno.\n\n<p align="center">Due.</p>\n\nTre.');
assert.equal(f(center.text, 7, 7, 'right').text, 'Uno.\n\n<p align="right">Due.</p>\n\nTre.');
assert.equal(f(center.text, 7, 7, 'left').text, two);
assert.equal(f(two, 0, 6, 'right').text, '<p align="right">Uno.</p>\n\nDue.\n\nTre.');
assert.equal(f(two, 0, two.length, 'justify').text, '<p align="justify">Uno.</p>\n\n<p align="justify">Due.</p>\n\n<p align="justify">Tre.</p>');
const quote = f('Una frase.', 0, 0, 'quote');
assert.equal(f(quote.text, 0, 0, 'quote').text, 'Una frase.');
assert.deepEqual(paragraphFormat('<p align="right">> Voce.</p>'), {text:'Voce.', alignment:'right', quote:true});
assert.equal(paragraphFormat('<p onclick="x">Voce.</p>').text, '<p onclick="x">Voce.</p>');
assert.equal(inlineTokens('***insieme***')[1].tag, 'strong');
assert.equal(inlineTokens('***insieme***')[1].children.find(token => typeof token !== 'string').tag, 'em');
assert.equal(inlineTokens('**un *pensiero***')[1].tag, 'strong');
const scene = f('Prima. Dopo.', 7, 7, 'scene');
assert.equal(scene.text, 'Prima.\n\n***\n\nDopo.');
"""
    result = subprocess.run([shutil.which("node"), "--input-type=module", "-e", script], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(shutil.which("node") is None, reason="Node non installato")
def test_inserimento_preserva_unicode_separatori_e_testo_circostante():
    module = Path(__file__).resolve().parents[1] / "sigma_studio/src/modules/sigma_creative_lab/Books/paragraphInsertion.js"
    script = "import assert from 'node:assert/strict'; import {insertAtBoundary, removeParagraph} from " + json.dumps(module.as_uri()) + ";\n" + r"""
assert.equal(insertAtBoundary('Prima.\n\nDopo.', 0, 'Nuovo.'), 'Nuovo.\n\nPrima.\n\nDopo.');
assert.equal(insertAtBoundary('Prima.\n\nDopo.', 6, 'Nuovo.'), 'Prima.\n\nNuovo.\n\nDopo.');
assert.equal(insertAtBoundary('Prima.', 6, 'Nuovo.'), 'Prima.\n\nNuovo.');
assert.equal(insertAtBoundary('A\n\n\nB', 1, 'X'), 'A\n\nX\n\n\nB');
const text = 'Una 🌿.\n\nDopo.';
assert.equal(insertAtBoundary(text, text.indexOf('\n'), 'Nuovo.'), 'Una 🌿.\n\nNuovo.\n\nDopo.');
assert.throws(() => insertAtBoundary('Testo', -1, 'X'));
assert.throws(() => insertAtBoundary('Testo', 5, '   '));
const three = 'Uno.\n\nDue.\n\nTre.';
assert.equal(removeParagraph(three, three.indexOf('Due.'), three.indexOf('Due.') + 4), 'Uno.\n\nTre.');
assert.equal(removeParagraph(three, 0, 4), 'Due.\n\nTre.');
assert.equal(removeParagraph(three, three.indexOf('Tre.'), three.length), 'Uno.\n\nDue.');
assert.throws(() => removeParagraph(three, 3, 1));
"""
    result = subprocess.run([shutil.which("node"), "--input-type=module", "-e", script], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
