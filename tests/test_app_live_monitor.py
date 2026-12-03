"""Testes do Monitor ao Vivo (Etapa 13): o gerador ao vivo
(`src/synthetic/live_generator.py`), a camada `app/live_monitor.py` (sem
Streamlit) e a página `app/views/live_monitor.py` (com o `AppTest`).

Os pontos que importam:

- cada transação gerada traz o rótulo real e segue a lógica do cenário;
- o motor não vê o rótulo: o veredito é o mesmo de `score_new_transaction`
  para os mesmos dados brutos;
- o veredito binário ("Fraudulenta" = não aprovada) e a matriz de confusão
  batem com as transações; nada é gravado no banco.
"""

import dataclasses
import random
import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine, func, inspect, select
from sqlalchemy.orm import Session
from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parent.parent / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import investigation as inv  # noqa: E402
import live_monitor as lm  # noqa: E402
import risk_analysis as ra  # noqa: E402
from src.risk.new_transaction import score_new_transaction  # noqa: E402
from src.synthetic.generator import CONTACTLESS_LIMIT_BRL, MAX_PLAUSIBLE_SPEED_KMH  # noqa: E402
from src.synthetic.geo_reference import distance_km  # noqa: E402
from src.synthetic.live_generator import generate_live_transaction  # noqa: E402
from src.synthetic.models import AnalystDecision, Channel, Customer, FraudScenario, Transaction  # noqa: E402
from tests.apptest_helpers import close_dialog, dataframe, dialog_title, select_row  # noqa: E402

APP = str(APP_DIR / "app.py")


@pytest.fixture(scope="module")
def db(synthetic_db_file):
    engine = create_engine(f"sqlite:///{synthetic_db_file}")
    yield engine
    engine.dispose()


@pytest.fixture(scope="module")
def risk_engine(synthetic_db_file):
    return ra.run_analysis(synthetic_db_file).engine


def _stream(db, risk_engine, n: int, fraud_rate: float, seed: int = 7) -> list[lm.LiveEvent]:
    rng = random.Random(seed)
    with Session(db) as s:
        ids = lm.customer_ids(s)
        return [lm.next_event(s, risk_engine, rng, i + 1, fraud_rate, ids) for i in range(n)]


def _generated(db, n: int, fraud_rate: float, seed: int = 11):
    rng = random.Random(seed)
    with Session(db) as s:
        ids = lm.customer_ids(s)
        out = []
        for _ in range(n):
            tx = generate_live_transaction(s, rng, rng.choice(ids), fraud_rate)
            last = s.scalars(
                select(Transaction).where(Transaction.customer_id == tx.customer_id).order_by(Transaction.timestamp.desc())
            ).first()
            out.append((tx, last, s.get(Customer, tx.customer_id)))
        return out


# ----------------------------------------------------------------------
# gerador ao vivo
# ----------------------------------------------------------------------


def test_fraud_rate_controls_the_label(db):
    assert all(not tx.is_fraud and tx.fraud_scenario is None for tx, _, _ in _generated(db, 30, 0.0))
    assert all(tx.is_fraud and tx.fraud_scenario for tx, _, _ in _generated(db, 30, 1.0))


def test_every_transaction_comes_after_the_customer_history(db):
    for tx, last, _ in _generated(db, 60, 0.5):
        assert last is None or tx.timestamp > last.timestamp


def test_normal_purchases_are_not_impossible_travel(db):
    for tx, last, _ in _generated(db, 60, 0.0):
        hours = (tx.timestamp - last.timestamp).total_seconds() / 3600
        assert distance_km(last.lat, last.lon, tx.lat, tx.lon) / hours <= MAX_PLAUSIBLE_SPEED_KMH


def test_scenarios_follow_their_logic(db):
    for tx, last, customer in _generated(db, 120, 1.0):
        if tx.fraud_scenario == FraudScenario.VIAGEM_IMPOSSIVEL.value:
            hours = max((tx.timestamp - last.timestamp).total_seconds() / 3600, 1 / 60)
            assert distance_km(last.lat, last.lon, tx.lat, tx.lon) / hours > MAX_PLAUSIBLE_SPEED_KMH
        elif tx.fraud_scenario == FraudScenario.VALOR_ATIPICO.value:
            assert tx.amount >= 5.9 * customer.avg_amount_baseline
        elif tx.fraud_scenario == FraudScenario.DISPOSITIVO_NOVO.value:
            assert tx.device_id is None and tx.channel == Channel.ONLINE.value


def test_channel_and_payment_are_consistent(db):
    for tx, _, _ in _generated(db, 80, 0.5):
        if tx.channel == Channel.ONLINE.value:
            assert tx.payment_method is None
        elif tx.payment_method == "aproximacao":
            assert tx.amount <= CONTACTLESS_LIMIT_BRL


# ----------------------------------------------------------------------
# camada do monitor
# ----------------------------------------------------------------------


def test_verdict_is_the_same_as_score_new_transaction(db, risk_engine):
    """O motor recebe só os dados brutos: mesma entrada, mesmo resultado."""
    events = _stream(db, risk_engine, 25, 0.5)
    rng = random.Random(7)
    with Session(db) as s:
        ids = lm.customer_ids(s)
        for e in events:
            tx = generate_live_transaction(s, rng, rng.choice(ids), 0.5)
            expected = score_new_transaction(
                s,
                risk_engine,
                customer_id=tx.customer_id,
                amount=tx.amount,
                lat=tx.lat,
                lon=tx.lon,
                timestamp=tx.timestamp,
                device_id=tx.device_id,
                city=tx.city,
                channel=tx.channel,
                payment_method=tx.payment_method,
            )
            assert e.assessment == expected
            assert e.is_fraud == tx.is_fraud


def test_binary_verdict_and_correctness(db, risk_engine):
    for e in _stream(db, risk_engine, 30, 0.5):
        assert e.verdict == (lm.VERDICT_FRAUD if e.assessment.action != "aprovar" else lm.VERDICT_LEGIT)
        assert e.label == (lm.LABEL_FRAUD if e.is_fraud else lm.LABEL_LEGIT)
        assert e.correct == ((e.verdict == lm.VERDICT_FRAUD) == e.is_fraud)


def test_summary_matches_the_events(db, risk_engine):
    events = _stream(db, risk_engine, 40, 0.4)
    s = lm.summarize(events)
    assert s["tp"] + s["fp"] + s["fn"] + s["tn"] == 40
    assert s["approved"] + s["review"] + s["blocked"] == 40
    assert s["frauds"] == sum(e.is_fraud for e in events)
    assert s["flagged"] == s["review"] + s["blocked"]
    assert s["accuracy"] == pytest.approx(sum(e.correct for e in events) / 40)
    assert s["amount_held"] == pytest.approx(sum(e.amount for e in events if e.flagged))
    assert lm.summarize([])["accuracy"] is None


def test_frame_is_newest_first_and_has_verdict_and_label(db, risk_engine):
    frame = lm.events_frame(_stream(db, risk_engine, 5, 0.5))
    assert frame["#"].tolist() == [5, 4, 3, 2, 1]
    assert {"Veredito", "Rótulo real", "Acerto", "Canal"} <= set(frame.columns)


def test_reason_key_drops_numbers():
    assert lm._reason_key("Valor 3,2x acima da média do cliente") == "Valor acima da média do cliente"
    assert lm._reason_key("Viagem impossível: 1.234 km/h entre duas compras") == "Viagem impossível"
    assert lm._reason_key("Compra online, canal raro para o cliente (5% das compras anteriores)") == (
        "Compra online, canal raro para o cliente"
    )


def test_decision_time_is_measured(db, risk_engine):
    assert all(e.decision_ms > 0 for e in _stream(db, risk_engine, 5, 0.5))


def test_presentation_seed_repeats_the_same_stream(db, risk_engine):
    def picks():
        return [(e.customer_id, e.scenario, e.amount, e.timestamp) for e in _stream(db, risk_engine, 15, 0.4, lm.PRESENTATION_SEED)]

    assert picks() == picks()


def test_stream_writes_nothing_to_the_database(db, risk_engine):
    with Session(db) as s:
        before = s.scalar(select(func.count()).select_from(Transaction))
    _stream(db, risk_engine, 10, 0.5)
    with Session(db) as s:
        assert s.scalar(select(func.count()).select_from(Transaction)) == before


# ----------------------------------------------------------------------
# página
# ----------------------------------------------------------------------


@pytest.fixture
def page(synthetic_db_file, monkeypatch):
    monkeypatch.setenv(ra.DB_ENV_VAR, str(synthetic_db_file))
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.sidebar.radio(key="nav_product").set_value("Monitor ao Vivo").run()
    return at


def _burst(at: AppTest) -> AppTest:
    return next(b for b in at.button if b.label == "Gerar 10 agora").click().run()


def test_page_opens_empty_and_stopped(page):
    assert not page.exception
    assert page.toggle(key="live_running").value is False
    assert "live_events" not in page.session_state


def test_burst_shows_verdict_next_to_the_real_label(page):
    _burst(page)
    assert not page.exception
    assert len(page.session_state["live_events"]) == 10
    assert any(s.value == "Última transação" for s in page.subheader)
    html = " ".join(m.value for m in page.markdown)
    assert "Veredito do Sentinel" in html and "Rótulo real" in html


def test_clear_button_empties_the_stream(page):
    _burst(page)
    next(b for b in page.button if b.label == "Limpar fluxo").click().run()
    assert not page.exception
    assert "live_events" not in page.session_state


def test_presentation_mode_restarts_the_same_sequence(page):
    page.toggle(key="live_presentation").set_value(True).run()
    first = [(e.customer_id, e.scenario) for e in _burst(page).session_state["live_events"]]
    next(b for b in page.button if b.label == "Limpar fluxo").click().run()
    assert [(e.customer_id, e.scenario) for e in _burst(page).session_state["live_events"]] == first


def test_fraudulent_verdicts_raise_an_alert(page):
    page.slider(key="live_fraud_rate").set_value(100).run()
    _burst(page)
    flagged = [e for e in page.session_state["live_events"] if e.flagged]
    toasts = [t.value for t in page.toast]
    assert len(toasts) == min(len(flagged), 3)
    assert all("fraudulenta" in t for t in toasts)
    # curto: com 3 linhas o Streamlit mostra um "view more" que não acrescenta nada
    assert all(len(t) <= 80 for t in toasts)


# ----------------------------------------------------------------------
# texto "por que o motor acertou/errou" (função pura)
# ----------------------------------------------------------------------


def _with_outcome(event, is_fraud: bool, action: str, risk_score: int, scenario: str, reasons=None):
    """Um evento real com o rótulo e o veredito forçados (para os 4 casos)."""
    level = {"aprovar": "baixo", "revisar": "médio", "bloquear": "alto"}[action]
    assessment = dataclasses.replace(
        event.assessment,
        action=action,
        level=level,
        risk_score=risk_score,
        reasons=event.assessment.reasons if reasons is None else reasons,
    )
    return dataclasses.replace(event, is_fraud=is_fraud, scenario=scenario, assessment=assessment)


@pytest.fixture(scope="module")
def sample_event(db, risk_engine):
    return _stream(db, risk_engine, 1, 0.0)[0]


def _cases(event):
    geo = FraudScenario.ANOMALIA_GEOGRAFICA.value
    far = ["Localização incomum: 900 km da residência"]
    return {
        "falso_positivo": _with_outcome(event, False, "revisar", 55, lm.NORMAL, far),
        "falso_negativo": _with_outcome(event, True, "aprovar", 29, geo, ["Dispositivo não confiável"]),
        "acerto_fraude": _with_outcome(event, True, "bloquear", 93, geo, ["Viagem impossível: 5.000 km/h entre duas compras"]),
        "acerto_legitima": _with_outcome(event, False, "aprovar", 3, lm.NORMAL, []),
    }


def test_explanation_of_each_outcome_uses_only_the_event(sample_event):
    cases = _cases(sample_event)
    title, text = inv.explain_outcome(cases["falso_positivo"])
    assert "falso positivo" in title and "compra legítima" in text and "fraudulenta" in text
    assert "Risk Score 55" in text and "Localização incomum: 900 km da residência" in text

    title, text = inv.explain_outcome(cases["falso_negativo"])
    assert "fraude aprovada" in title and "anomalia geográfica" in text
    assert "Risk Score 29" in text and "insuficientes" in text and "Dispositivo não confiável" in text

    silent = _with_outcome(sample_event, True, "aprovar", 4, FraudScenario.HORARIO_ATIPICO.value, [])
    assert "Nenhum sinal disparou" in inv.explain_outcome(silent)[1]

    title, text = inv.explain_outcome(cases["acerto_fraude"])
    assert title == "Por que o motor acertou" and "sinalizada" in text and "Viagem impossível" in text
    title, text = inv.explain_outcome(cases["acerto_legitima"])
    assert title == "Por que o motor acertou" and "legítima aprovada" in text and "Risk Score 3" in text


def test_window_content_helpers(db, sample_event):
    labels = [k for k, _ in inv.event_facts(sample_event)]
    assert labels == [
        "Cliente", "Valor", "Cidade da compra", "Residência", "Data e horário", "Dispositivo", "Canal e pagamento",
        "Tempo de decisão",
    ]  # fmt: skip
    assert len(inv.event_features(sample_event)) >= 6
    home = inv.customer_home(db.url.database, sample_event.customer_id)
    with Session(db) as s:
        customer = s.get(Customer, sample_event.customer_id)
        assert home == (customer.home_lat, customer.home_lon)
    row = inv.event_map_row(sample_event, home)
    assert (row["tx_lat"], row["tx_lon"], row["city"]) == (sample_event.lat, sample_event.lon, sample_event.city)


# ----------------------------------------------------------------------
# janela da transação ao vivo (AppTest)
# ----------------------------------------------------------------------


def _title(seq: int) -> str:
    return f"Transação ao vivo #{seq}"


def _events(at: AppTest) -> list:
    return at.session_state["live_events"] if "live_events" in at.session_state else []


def _html(at: AppTest) -> str:
    return " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)


def _db_counts(db) -> tuple[int, int]:
    """(transações, decisões do analista) no banco."""
    with Session(db) as s:
        decisions = 0
        if inspect(db).has_table(AnalystDecision.__tablename__):
            decisions = s.scalar(select(func.count()).select_from(AnalystDecision))
        return s.scalar(select(func.count()).select_from(Transaction)), decisions


def _row_seqs(at: AppTest) -> list[int]:
    """Números (#) das linhas do feed, na ordem em que aparecem."""
    prefix = "live_row_"
    return [int(str(b.key).removeprefix(prefix)) for b in at.button if str(b.key).startswith(prefix)]


def _open_row(at: AppTest, i: int) -> int:
    """Clica em "Analisar" na i-ésima linha do feed; devolve o # da transação."""
    seq = _row_seqs(at)[i]
    at.button(key=f"live_row_{seq}").click().run()
    return seq


def test_analyze_on_a_feed_row_opens_that_event_and_pauses_the_stream(page):
    _burst(page)
    page.toggle(key="live_running").set_value(True).run()
    before = [e.seq for e in _events(page)]

    shown_seq = _open_row(page, 3)

    assert not page.exception
    assert page.session_state["live_dialog_event"].seq == shown_seq
    assert dialog_title(page) == _title(shown_seq)
    assert [e.seq for e in _events(page)] == before  # abrir não gera nem perde
    page.run()
    page.run()  # reexecuções com a janela aberta: o fluxo está parado
    assert [e.seq for e in _events(page)] == before
    assert dialog_title(page) == _title(shown_seq)
    assert page.toggle(key="live_running").value is True  # o botão não foi mexido


def test_closing_the_window_resumes_the_stream_without_losing_or_doubling(page):
    _burst(page)
    page.toggle(key="live_running").set_value(True).run()
    _open_row(page, 0)
    during = [e.seq for e in _events(page)]
    feed_key = dataframe(page, "live_feed").key

    close_dialog(page)

    after = [e.seq for e in _events(page)]
    assert dialog_title(page) is None and "live_dialog_event" not in page.session_state
    assert page.toggle(key="live_running").value is True
    assert after == during + [during[-1] + 1]  # retoma com UMA transação nova, em sequência
    assert dataframe(page, "live_feed").key != feed_key  # o feed volta sem linha marcada
    page.run()
    assert dialog_title(page) is None
    assert [e.seq for e in _events(page)] == after + [after[-1] + 1]


def test_a_stopped_stream_stays_stopped_after_closing(page):
    _burst(page)
    _open_row(page, 2)
    close_dialog(page)
    assert page.toggle(key="live_running").value is False
    assert len(_events(page)) == 10


def test_feed_rows_show_the_latest_events_newest_first_with_verdict_and_label(page):
    _burst(page)
    events = _events(page)
    assert _row_seqs(page) == [e.seq for e in events[::-1][:8]]
    rows = [m.value for m in page.markdown if 'class="sx-row"' in m.value]
    assert len(rows) == 8
    for e, html in zip(events[::-1], rows):
        assert f"#{e.seq} · " in html
        # veredito e rótulo real com texto, e o acerto com ícone E palavra
        assert ("Fraudulenta" if e.flagged else "Legítima") in html
        assert ("real: fraude" if e.is_fraud else "real: legítima") in html
        assert ("✓ acertou" if e.correct else "✗ errou") in html


def test_selecting_a_row_of_the_full_table_still_opens_that_event(page):
    _burst(page)
    assert any(x.label == "Ver tabela completa" for x in page.expander)
    table = dataframe(page, "live_feed").value
    assert len(table) == 10 and "Acerto" in table.columns and "Cenário" in table.columns
    shown_seq = int(table["#"].iloc[3])
    select_row(page, "live_feed", 3)
    assert dialog_title(page) == _title(shown_seq)


def test_analyze_button_opens_the_latest_transaction(page):
    _burst(page)
    latest = _events(page)[-1]
    page.button(key="live_analyze").click().run()
    assert not page.exception
    assert dialog_title(page) == _title(latest.seq)
    assert page.session_state["live_dialog_event"] == latest


def test_clearing_the_stream_forgets_the_open_event(page):
    _burst(page)
    _open_row(page, 0)
    close_dialog(page)
    next(b for b in page.button if b.label == "Limpar fluxo").click().run()
    assert "live_dialog_event" not in page.session_state and dialog_title(page) is None


def test_the_window_is_read_only_and_writes_nothing(page, db):
    before = _db_counts(db)
    _burst(page)
    _open_row(page, 1)
    assert "Somente análise" in _html(page)
    assert not {"tx_approve", "tx_block", "tx_undo"} & {b.key for b in page.button}
    assert not [b for b in page.button if "Aprovar" in b.label or "Bloquear" in b.label]
    close_dialog(page)
    assert _db_counts(db) == before


def test_window_has_the_score_reasons_record_map_and_features(page):
    _burst(page)
    _open_row(page, 0)
    event = page.session_state["live_dialog_event"]
    text = _html(page)
    for expected in (
        "Risk Score final", "Score do ML", "Score das regras", "Veredito × rótulo real", "Motivos do motor",
        "Ficha da transação", "Tempo de decisão", "Principais características", "Cenário real",
        event.customer_name, event.city, event.home_city, event.scenario_label,
    ):  # fmt: skip
        assert expected in text, expected
    for reason in event.assessment.reasons:
        assert reason in text


@pytest.mark.parametrize(
    "case, verdict, label, mark",
    [
        ("falso_positivo", "Fraudulenta", "Legítima", "✗ errou"),
        ("falso_negativo", "Legítima", "Fraude", "✗ errou"),
        ("acerto_fraude", "Fraudulenta", "Fraude", "✓ acertou"),
        ("acerto_legitima", "Legítima", "Legítima", "✓ acertou"),
    ],
)
def test_window_shows_verdict_label_and_hit_for_each_case(page, sample_event, case, verdict, label, mark):
    event = _cases(sample_event)[case]
    page.session_state["live_events"] = [event]
    page.session_state["live_dialog_event"] = event
    page.run()
    assert not page.exception
    assert dialog_title(page) == _title(event.seq)
    window = next(m.value for m in page.markdown if "Veredito × rótulo real" in m.value and "Veredito do Sentinel" in m.value)
    assert f">{verdict}</div>" in window and f">{label}</div>" in window and mark in window
    title, text = inv.explain_outcome(event)
    assert title in _html(page) and text in _html(page)
