"""Dossier, consultazione, revisioni complessive e ciclo senza inferenza reale."""
import json
import threading
import time

import pytest

from tests.test_creative_books import library, create, save, approve, approve_whole
from core.modules.sigma_creative_lab.books import store as B, editorial as E, jobs, tools


def card(book, kind, key, data, status="confirmed"):
    old = E.dossier(book, kind, key)["records"]
    return E.save_card(book, kind, data, B.get(book)["revision"], old[0]["sha256"] if old else "",
                       "Aggiornamento editoriale verificato", key, status)


def character(book):
    return card(book, "characters", "luca", {"name": "Luca", "desire": "Capire il collegamento",
        "voice": "Concreta e autoironica", "states": [
            {"chapter": 0, "knowledge": ["Conosce il circuito"]},
            {"chapter": 1, "knowledge": ["Ha sentito il nome Sigma"]},
            {"chapter": 2, "knowledge": ["Un evento futuro"]}]})


def test_stati_evolutivi_non_anticipano_conoscenze(library):
    book = create()
    character(book)
    at_one = E.dossier(book, "characters", "luca", as_of_chapter=1)["records"][0]
    assert at_one["current_state"]["knowledge"] == ["Conosce il circuito", "Ha sentito il nome Sigma"]
    assert at_one["omitted_future_states"] == 1
    context = B.context(book, 1)["editorial"]
    assert context["records"][0]["current_state"]["knowledge"] == ["Conosce il circuito"]
    assert "Un evento futuro" not in json.dumps(context)


def test_stato_fine_capitolo_prevale_sulle_scene(library):
    book = create()
    character(book)
    old = E.dossier(book, "characters", "luca")["records"][0]
    card(book, "characters", "luca", {**old["data"], "states": [
        {"chapter": 1, "scene_order": 2, "knowledge": ["Durante la scena"]},
        {"chapter": 1, "scene_order": 0, "knowledge": ["Alla fine del capitolo"]}]})
    assert E.dossier(book, "characters", "luca", as_of_chapter=1)["records"][0]["current_state"]["knowledge"] == ["Durante la scena", "Alla fine del capitolo"]
    assert E.dossier(book, "characters", "luca", as_of_chapter=1, scene_order=2)["records"][0]["current_state"]["knowledge"] == ["Durante la scena"]


def test_conoscenza_superata_non_resta_nello_stato_corrente(library):
    book = create()
    card(book, 'characters', 'luca', {'name':'Luca','desire':'Capire','voice':'Concreta','states':[
        {'chapter':0,'knowledge':['Il supporto è stabile'],'goal':'Provare'},
        {'chapter':1,'knowledge':['Il supporto oscilla'],'forgotten':['Il supporto è stabile']}]})
    current = E.dossier(book, 'characters', 'luca', as_of_chapter=1)['records'][0]['current_state']
    assert current['knowledge'] == ['Il supporto oscilla'] and current['goal'] == 'Provare'


def test_preparare_scene_future_non_riapre_il_passato(library):
    book = create()
    save(book)
    approve(book)
    card(book, "characters", "futuro", {"name": "Futuro", "desire": "Entrare nella storia", "voice": "Pacata", "introduced_chapter": 2})
    assert B.get(book)["chapters"][0]["reviewed"]
    assert B.next_work(book)["action"] == "prepare_chapter"
    card(book, "scenes", "futura", {"title": "Incontro", "chapter": 2, "order": 1, "pov": "futuro", "location": "Cortile",
         "goal": "Parlare", "obstacle": "Diffidenza", "turn": "Una risposta", "consequence": "Una nuova domanda", "emotional_function": "Curiosità"})
    assert B.get(book)["chapters"][0]["reviewed"] and B.next_work(book)["action"] == "draft"


def test_schede_versionate_e_conflitti(library):
    book = create()
    saved = character(book)
    original = E.dossier(book, "characters", "luca")["records"][0]
    card(book, "characters", "luca", {**original["data"], "voice": "Più sicura dopo l'esperienza"})
    with pytest.raises(ValueError, match="Scheda modificata"):
        E.save_card(book, "characters", original["data"], B.get(book)["revision"], original["sha256"], "Vecchia lettura", "luca")
    versions = E.card_versions(book, "characters", "luca")["versions"]
    assert len(versions) == 2
    assert E.card_versions(book, "characters", "luca", saved["version"])["record"]["data"]["voice"] == "Concreta e autoironica"


def test_cronologia_cause_circolari_e_scene_duplicate(library):
    book = create()
    character(book)
    first = {"title": "Una causa", "chapter": 1, "time_label": "Mattina", "location": "Stanza", "start_day": 2, "characters": ["luca"]}
    card(book, "timeline", "uno", first)
    card(book, "timeline", "due", {**first, "title": "Effetto", "start_day": 1, "causes": ["uno"]})
    card(book, "timeline", "uno", {**first, "causes": ["due"]})
    scene = {"title": "Prova", "chapter": 1, "order": 1, "pov": "luca", "location": "Stanza",
             "goal": "Capire", "obstacle": "Rumore", "turn": "Una voce", "consequence": "Una domanda",
             "emotional_function": "Meraviglia"}
    card(book, "scenes", "prima", scene)
    card(book, "scenes", "seconda", scene)
    audit = E.audit(book)
    messages = [item["message"] for item in audit["issues"]]
    assert any("circolare" in message for message in messages)
    assert any("stesso ordine" in message for message in messages)
    assert any("dopo l'effetto" in message for message in messages)
    ordered = E.dossier(book, 'timeline', ordering='chronological')['records']
    assert [row['data']['start_day'] for row in ordered] == [1,2]


def test_promesse_e_citazioni_restano_collegate_al_testo(library):
    book = create()
    saved = save(book)
    character(book)
    data = {"title": "Il lancio", "chapter": 1, "setup": "La biglia", "state": "open", "payoff_chapter": 1}
    card(book, "promises", "lancio", data)
    assert E.audit(book)["errors"] == 1
    with pytest.raises(ValueError, match="citazione"):
        card(book, "promises", "lancio", {**data, "state": "resolved"})
    card(book, "promises", "lancio", {**data, "state": "resolved", "evidence": [
        {"chapter": 1, "quote": "Luca osservò la biglia."}]})
    assert E.audit(book)["errors"] == 0
    save(book, text="Luca uscì dalla stanza.", sha=saved["sha256"], revision=B.get(book)["revision"])
    assert E.audit(book)["errors"] == 1


def test_ricerca_letterale_confronto_e_ripristino(library):
    book = create(1)
    old = save(book)
    save(book, text="Luca raccolse la biglia.\n\nPoi uscì.", sha=old["sha256"])
    result = E.search(book, "BIGLIA", scope="manuscript")
    assert result["results"][0]["quote"] == "biglia" and not result["partial"]
    assert E.search(book, ".*", scope="manuscript")["results"] == []
    comparison = E.diff(book, 1, old["version"])
    assert any(row["kind"] == "replace" for row in comparison["changes"])
    current = B.get(book, 1)
    restored = E.restore(book, 1, old["version"], current["sha256"], 1)
    assert B.get(book, 1)["text"] == "Luca osservò la biglia."
    assert restored["version"] > old["version"] and len(B.versions(book, 1)["versions"]) == 3


def test_revisione_intero_libro_legata_a_snapshot(library):
    book = create(1)
    saved = save(book)
    approve(book)
    snapshot = E.whole_status(book)["snapshot"]
    with pytest.raises(ValueError, match="tutti i capitoli"):
        E.review_whole(book, snapshot, "structure", "pass", "Revisione incompleta", [], [])
    approve_whole(book)
    assert B.next_work(book)["action"] == "complete"
    save(book, text="Luca riprovò.", sha=saved["sha256"])
    assert not E.whole_status(book)["complete"]
    with pytest.raises(ValueError, match="cambiato"):
        E.review_whole(book, snapshot, "structure", "pass", "Vecchia versione", [], [1])


def test_ciclo_riprendibile_rifiuta_completamento_senza_modifiche(library):
    book = create(1)
    job = {"id": "test", "scope": book, "args": {"max_steps": 2, "max_seconds": 30}, "cancel_event": threading.Event()}
    with pytest.raises(ValueError, match="avanzamento verificabile"):
        jobs._cycle(lambda *args: None, job)
    calls = []
    def runner(book_id, task, cancel, model, session):
        calls.append(task["action"])
        if task["action"] == "draft":
            save(book_id)
        else:
            chapter = B.get(book_id, 1)
            B.review(book_id, 1, chapter["sha256"], 1, task["pass_name"], "pass", "Lettura nel banco di prova", [])
    result = jobs._cycle(runner, job)
    assert calls == ["draft", "review"] and result["steps_completed"] == 2
    assert not result["book_complete"] and B.next_work(book)["pass_name"] == "clarity"


def test_harness_reale_riceve_ruolo_modello_e_cancellazione(library, monkeypatch):
    from core.harness.roles import RoleEngine
    seen = []
    def generate(self, role, prompt, **kwargs):
        seen.append((role, prompt, kwargs))
        yield {"type": "status", "text": "Test senza inferenza"}
    monkeypatch.setattr(RoleEngine, "generate_with_role", generate)
    book = create(1)
    jobs._run_harness(book, {"action": "draft", "role": "book_author", "chapter": 1}, lambda: False, "modello-scelto", "sessione")
    assert seen[0][0] == "book_author" and seen[0][2]["model_name"] == "modello-scelto"
    assert seen[0][2]["workspace_root"] == str(B._folder(book))


def test_harness_si_ferma_dopo_un_salvataggio_verificato(library, monkeypatch):
    from core.harness.roles import RoleEngine
    from core.harness import tool_providers
    snapshot = tool_providers.snapshot()
    book = create(1)
    closed = []
    def generate(self, role, prompt, **kwargs):
        try:
            result = tool_providers.dispatch('book_save_chapter', {
                'book_id': book, 'chapter': 1, 'title': 'Titolo 1', 'text': 'Una scena concreta.',
                'summary': 'Un evento nella stanza.', 'expected_sha256': '', 'expected_revision': 1,
                'reason': 'Stesura nel banco di prova'})
            assert result['success']
            yield {'type': 'tool_result', 'result': result}
            raise AssertionError('Non deve richiedere un complete_goal da sviluppatore dopo la scrittura editoriale')
        finally:
            closed.append(True)
    monkeypatch.setattr(RoleEngine, 'generate_with_role', generate)
    try:
        tools.register()
        jobs._run_harness(book, {'action':'draft','role':'book_author','chapter':1}, lambda: False, '', 'test')
        assert closed and B.next_work(book)['action'] == 'review'
    finally:
        tool_providers.restore(snapshot)


def test_arresto_cooperativo_conserva_lavoro_salvato(library):
    from core.job_worker import JobCancelled
    book = create(1)
    cancelled = threading.Event()
    job = {'id':'stop','scope':book,'args':{'max_steps':2,'max_seconds':30},'cancel_event':cancelled}
    def runner(book_id, *args):
        save(book_id)
        cancelled.set()
    with pytest.raises(JobCancelled):
        jobs._cycle(runner, job)
    assert B.get(book,1)['text'] == 'Luca osservò la biglia.'
    assert B.next_work(book)['action'] == 'review'


def test_ciclo_completo_attraversa_ruoli_tool_e_revisioni_finali(library, monkeypatch):
    import re
    from core.harness import tool_providers
    from core.harness.roles import RoleEngine
    snapshot = tool_providers.snapshot()
    book = create(1)
    calls = []
    def generate(self, role, prompt, **kwargs):
        task = json.loads(re.search(r'\n(\{.*\})\nRileggi', prompt).group(1))
        calls.append((role, task['action'], task.get('pass_name')))
        if task['action'] == 'draft':
            name, args = 'book_save_chapter', {'book_id': book, 'chapter': 1, 'title': 'Titolo 1',
                'text': 'Luca scelse di aspettare.', 'summary': 'Luca rimanda la prova per ascoltare.',
                'expected_sha256': '', 'expected_revision': 1, 'reason': 'Stesura nel banco completo'}
        elif task['action'] == 'review':
            name, args = 'book_review', {'book_id':book,'chapter':1,'expected_sha256':B.get(book,1)['sha256'],
                'expected_revision':1,'pass_name':task['pass_name'],'verdict':'pass',
                'reason':'Lettura del testo nel banco di prova','findings':[]}
        else:
            name, args = 'book_review_whole', {'book_id':book,'expected_snapshot':E.whole_status(book)['snapshot'],
                'pass_name':task['pass_name'],'verdict':'pass','reason':'Lettura integrale nel banco di prova',
                'findings':[],'read_chapters':[1]}
        result = tool_providers.dispatch(name, args)
        assert result['success'], result
        yield {'type':'tool_result','result':result}
    monkeypatch.setattr(RoleEngine, 'generate_with_role', generate)
    job = {'id':'full','scope':book,'args':{'max_steps':2,'max_seconds':30},'cancel_event':threading.Event()}
    try:
        tools.register()
        assert not jobs._cycle(None, job)['book_complete']
        job['args']['max_steps'] = 16
        result = jobs._cycle(None, job)
        assert result['book_complete'] and B.next_work(book)['action'] == 'complete'
        assert len(calls) == 10 and calls[2] == ('book_editor','review','clarity')
        assert E.whole_status(book)['complete']
    finally:
        tool_providers.restore(snapshot)


def test_worker_durevole_salva_esito_e_limite(library, monkeypatch):
    from core.harness import tool_providers
    snapshot = tool_providers.snapshot()
    def runner(book_id, *args):
        save(book_id)
    monkeypatch.setattr(jobs, "_run_harness", runner)
    book = create(1)
    try:
        submitted = jobs.submit(book, max_steps=1, max_seconds=30)["job"]
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            status = jobs.status(book, submitted["id"])["jobs"][0]
            if status["status"] in ("done", "error"):
                break
            time.sleep(.02)
        assert status["status"] == "done" and not status["result"]["book_complete"]
        assert B.next_work(book)["action"] == "review"
        assert jobs.status(B.create("Altro")["book_id"], submitted["id"])["jobs"] == []
    finally:
        jobs.close_worker()
        tool_providers.restore(snapshot)
