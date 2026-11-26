"""Componentes da investigação de UMA transação, compartilhados pela Central de
Transações (janela com a decisão do analista) e pelo Monitor ao Vivo (janela
só de análise).

Só apresentação, mais duas camadas finas: onde o cliente mora (consulta de
leitura no banco, para o mapa) e o texto "por que o motor acertou/errou",
montado apenas com os dados do evento — sem inventar causa. Nenhuma lógica de
risco: score, nível, ação e motivos vêm prontos do motor.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from theme import ACCENT, HIGH_TINT, LEVEL_COLORS, RISK_HIGH, TEXT_SECONDARY
from ui import (
    ACTION_LABEL,
    CHART_CONFIG,
    esc,
    facts_grid,
    fmt_brl,
    fmt_int,
    fmt_km,
    fmt_pct,
    level_badge,
    location_map,
    panel,
    reasons_list,
)

from src.risk.engine import ACTION_DESCRIPTION, DISPLAY_BANDS
from src.synthetic.models import Customer

# Abaixo disso na escala exibida, a transação é aprovada (faixas 30/70).
APPROVE_UP_TO = DISPLAY_BANDS.review_threshold


# ----------------------------------------------------------------------
# componentes visuais
# ----------------------------------------------------------------------


def score_card(assessment, config) -> str:
    """Risk Score grande na cor do nível, nível, ação e os dois scores com seus pesos."""
    a = assessment
    color = LEVEL_COLORS[a.level]
    return (
        '<div class="metric-card sx-inv">'
        '<div class="sx-inv-top"><div><div class="label">Risk Score final</div>'
        f'<div class="value sx-big" style="color: {color};">{a.risk_score}</div></div>'
        f'<div class="sx-inv-action">{level_badge(a.level)}'
        f'<div class="a">{ACTION_LABEL[a.action]}</div>'
        f'<div class="d">{esc(ACTION_DESCRIPTION[a.action])}</div></div></div>'
        '<div class="sx-inv-split">'
        f'<div><div class="label">Score do ML</div><div class="v">{a.ml_score:.0f}</div><div class="sub">peso {fmt_pct(config.ml_weight, 0)}</div></div>'
        f'<div><div class="label">Score das regras</div><div class="v">{a.behavior_score:.0f}</div><div class="sub">peso {fmt_pct(config.behavior_weight, 0)}</div></div>'
        "</div></div>"
    )


def reasons_panel(assessment, title: str = "Motivos do score") -> str:
    return panel(title, reasons_list(assessment.reasons, LEVEL_COLORS[assessment.level]))


def facts_panel(title: str, pairs: list[tuple[str, str]]) -> str:
    """Ficha chave/valor. Os valores já chegam como HTML escapado."""
    return panel(title, facts_grid(pairs))


def render_map(row, key: str) -> None:
    """Cartão com o mapa residência × compra (`row` com as chaves de `location_map`)."""
    with st.container(key=f"sx-panel-{key}"):
        st.markdown('<div class="sx-panel-title">Residência e local da compra</div>', unsafe_allow_html=True)
        st.plotly_chart(location_map(row), key=key, theme=None, config=CHART_CONFIG)


# ----------------------------------------------------------------------
# transação do fluxo ao vivo (LiveEvent)
# ----------------------------------------------------------------------


def verdict_html(event) -> str:
    """Veredito do motor ao lado do rótulo real, com o selo de acerto/erro."""
    color = RISK_HIGH if event.flagged else ACCENT
    label_color = RISK_HIGH if event.is_fraud else ACCENT
    mark = (
        f'<span style="color:{ACCENT};font-weight:700">✓ acertou</span>'
        if event.correct
        else f'<span style="background:{HIGH_TINT};color:{RISK_HIGH};font-weight:700;padding:2px 8px;border-radius:999px">✗ errou</span>'
    )
    scenario = (
        "" if not event.is_fraud else f'<div style="color:{TEXT_SECONDARY};font-size:13px">{esc(event.scenario_label)}</div>'
    )
    return (
        '<div style="display:flex;gap:24px;flex-wrap:wrap;align-items:flex-start">'
        f'<div><div style="color:{TEXT_SECONDARY};font-size:13px">Veredito do Sentinel</div>'
        f'<div style="font-size:30px;font-weight:700;color:{color}">{event.verdict}</div></div>'
        f'<div><div style="color:{TEXT_SECONDARY};font-size:13px">Rótulo real</div>'
        f'<div style="font-size:30px;font-weight:700;color:{label_color}">{event.label}</div>{scenario}</div>'
        "</div>"
        f'<div style="margin-top:8px">{mark}</div>'
    )


def explain_outcome(event) -> tuple[str, str]:
    """(título, texto) de "por que o motor acertou/errou", só com o que o
    evento traz: veredito, rótulo, cenário, score e os motivos que o motor
    listou. Não atribui causa além disso.
    """
    a = event.assessment
    signals = "; ".join(a.reasons)
    scenario = event.scenario_label.lower()
    if event.flagged and not event.is_fraud:
        fired = f"Sinais que dispararam: {signals}." if a.reasons else "Nenhum motivo foi listado."
        return (
            "Por que o motor errou (falso positivo)",
            f"O motor chamou de fraudulenta uma compra legítima (Risk Score {a.risk_score}, acima de "
            f"{APPROVE_UP_TO}). {fired}",
        )
    if not event.flagged and event.is_fraud:
        present = f"Sinais presentes, mas insuficientes: {signals}." if a.reasons else "Nenhum sinal disparou."
        return (
            "Por que o motor errou (fraude aprovada)",
            f"Fraude de {scenario} aprovada: Risk Score {a.risk_score}, na faixa de aprovação (até "
            f"{APPROVE_UP_TO}). {present}",
        )
    if event.flagged:
        first = f" Principal motivo: {a.reasons[0]}." if a.reasons else ""
        return ("Por que o motor acertou", f"Fraude de {scenario} sinalizada com Risk Score {a.risk_score}.{first}")
    return (
        "Por que o motor acertou",
        f"Compra legítima aprovada com Risk Score {a.risk_score}, na faixa de aprovação (até {APPROVE_UP_TO}).",
    )


def event_facts(event) -> list[tuple[str, str]]:
    """Ficha da transação do fluxo (valores já escapados)."""
    return [
        ("Cliente", f"{esc(event.customer_name)} (#{event.customer_id})"),
        ("Valor", fmt_brl(event.amount)),
        ("Cidade da compra", esc(event.city)),
        ("Residência", esc(event.home_city)),
        ("Data e horário", f"{event.timestamp:%d/%m/%Y} às {event.timestamp:%H:%M}"),
        ("Dispositivo", esc(event.device_label)),
        ("Canal e pagamento", esc(event.channel_label)),
        ("Tempo de decisão", f"{event.decision_ms:.1f} ms".replace(".", ",")),
    ]


def event_features(event) -> list[tuple[str, str]]:
    """As principais características que o motor calculou para a transação."""
    f = event.features
    ratio = f"{f['amount_deviation'] + 1:.1f}".replace(".", ",")
    hours = f["unusual_hour"] * 12
    hour_text = "dentro da janela habitual" if hours == 0 else f"{hours:.1f} h fora da janela habitual".replace(".", ",")
    return [
        ("Distância da residência", fmt_km(f["distance_from_home_km"])),
        (
            "Velocidade desde a última compra",
            f"{fmt_int(f['implied_speed_kmh'])} km/h" + (" · IMPOSSÍVEL" if f["is_impossible_travel"] else ""),
        ),
        ("Valor em relação ao habitual", f"{ratio}x"),
        ("Horário", hour_text),
        ("Dispositivo novo", "sim" if f["new_device"] else "não"),
        ("Dispositivo confiável", "não" if f["device_untrusted"] else "sim"),
        ("Cidade", "nunca visitada" if f["new_city"] else "já conhecida"),
        ("Canal", f"{fmt_pct(1 - f['channel_rarity'], 0)} das compras anteriores neste canal"),
    ]


def customer_home(db_path: str | Path, customer_id: int) -> tuple[float, float]:
    """Latitude e longitude da residência do cliente (só leitura): o evento do
    fluxo traz a cidade natal, mas não as coordenadas, e o mapa precisa delas.
    """
    sa_engine = create_engine(f"sqlite:///{db_path}")
    try:
        with Session(sa_engine) as session:
            customer = session.get(Customer, customer_id)
            return customer.home_lat, customer.home_lon
    finally:
        sa_engine.dispose()


def event_map_row(event, home: tuple[float, float]) -> dict:
    """Linha que `render_map` espera, a partir do evento e da residência."""
    return {
        "home_lat": home[0],
        "home_lon": home[1],
        "home_city": event.home_city,
        "tx_lat": event.lat,
        "tx_lon": event.lon,
        "city": event.city,
    }
