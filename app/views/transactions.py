"""Página 'Central de Transações' — a tela principal da camada operacional.

A página abre VAZIA. Só depois do clique em "Executar análise de risco" o
sistema lê o banco sintético, calcula as features, aplica ML e regras,
combina no Risk Score e classifica — com cada etapa e seu tempo visíveis.
Nada é pré-calculado nem cacheado ao abrir a página (de propósito: é uma
decisão da equipe que o resultado seja produzido na hora, na frente de
quem avalia).

O resultado fica em `st.session_state`, então filtros e seleção de linha
reexecutam apenas o script (barato), nunca a análise.

O motor RECOMENDA; o analista DECIDE: a janela de investigação tem os
botões Aprovar / Bloquear, e a "Fila do analista" reúne o que o motor não
aprovou e ainda espera decisão. As decisões ficam gravadas no banco, numa
tabela própria (`app/decisions.py`) — a análise em si continua sem gravar
nada, e decidir não a reexecuta.

A investigação abre numa janela (`st.dialog`) na hora, de qualquer ponto de
entrada: os casos mais suspeitos, a fila, uma linha de tabela ou o ID. O ID
aberto fica em `st.session_state` e sai de lá quando a janela é fechada
(`on_dismiss`). As tabelas abrem a janela pelo CALLBACK da seleção, não pelo
estado dela: uma linha que continua marcada não reabre nada.

Toda a lógica vive em `app/risk_analysis.py` (que usa `src/risk/`) e em
`app/decisions.py`; aqui só há orquestração e exibição (componentes visuais
em `app/ui.py`).
"""

import functools

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from decisions import (
    DECISION_APPROVED,
    DECISION_BLOCKED,
    QUEUE_STATUSES,
    STATUS_ANALYST_APPROVED,
    STATUS_ANALYST_BLOCKED,
    STATUS_PENDING_REVIEW,
    STATUS_PREVENTIVE_BLOCK,
    STATUSES,
    load_decisions,
    next_in_queue,
    record_decision,
    review_queue,
    status_counts,
    undo_decision,
    with_status,
)
from investigation import facts_panel, reasons_panel, render_map, score_card
from risk_analysis import (
    ACTIONS,
    LEVELS,
    SPLIT_TEST,
    SPLIT_TRAIN,
    SPLIT_VALIDATION,
    STEP_LABELS,
    AnalysisResult,
    DatabaseNotFound,
    apply_filters,
    daily_levels,
    database_problem,
    efficiency,
    explain_ml,
    investigate,
    model_weights,
    resolve_db_path,
    run_analysis,
    summarize,
    top_suspects,
)
from simulator import CHANNEL_OPTIONS, fmt_hour
from theme import LEVEL_COLORS, SURFACE, SURFACE_RAISED, TEXT, apply_plotly_theme
from ui import (
    CHART_CONFIG,
    ACTION_LABEL,
    PROTOTYPE_NOTICE,
    bar_rows,
    card,
    chips_html,
    confusion_matrix_html,
    empty_state,
    esc,
    facts_grid,
    fmt_brl,
    fmt_int,
    fmt_km,
    fmt_pct,
    fmt_seconds,
    html_table,
    lean_columns,
    metrics_caveat,
    panel,
    row_html,
    simulation_notice,
    style_levels,
)

from src.risk.engine import ACTION_BY_LEVEL

RESULT_KEY = "risk_analysis"
RUN_FLAG = "tx_run_requested"
DECISION_MSG_KEY = "tx_decision_msg"
DIALOG_KEY = "tx_dialog_id"  # transação aberta na janela de investigação
NONCE_KEY = "tx_table_nonce"  # muda ao fechar a janela: as tabelas voltam sem linha marcada
LOOKUP_ERROR_KEY = "tx_lookup_error"
QUEUE_TOAST_KEY = "tx_queue_filtered"  # "Ver fila completa" pediu o aviso de quantas ficaram
QUEUE_PREVIEW = 10
SIMULATION_NOTICE = PROTOTYPE_NOTICE

SCENARIO_LABEL = {
    "anomalia_geografica": "Anomalia geográfica",
    "combinacao_de_sinais": "Combinação de sinais",
    "dispositivo_novo": "Dispositivo novo",
    "horario_atipico": "Horário atípico",
    "valor_atipico": "Valor atípico",
    "viagem_impossivel": "Viagem impossível",
}

# Chips do estado vazio: rótulo curto; a dica (title) é o nome completo da etapa.
PIPELINE_CHIPS = list(
    zip(
        ["Carregar transações", "Features comportamentais", "Modelo de ML", "Regras", "Risk Score", "Níveis"],
        STEP_LABELS,
    )
)


# ----------------------------------------------------------------------
# execução da análise (ao vivo, com etapas e tempos)
# ----------------------------------------------------------------------


def _step_line(label: str, seconds: float) -> str:
    return f":material/check_circle: {label} — {fmt_seconds(seconds)}"


def _run_with_status() -> AnalysisResult | None:
    """Roda a análise dentro de um `st.status`, mostrando cada etapa e o
    tempo que ela levou. Guarda o resultado em `st.session_state`.
    """
    with st.status("Executando análise de risco...", expanded=True) as status:

        def on_progress(label: str, seconds: float | None) -> None:
            if seconds is None:
                status.update(label=f"{label}...")
            else:
                st.write(_step_line(label, seconds))

        try:
            result = run_analysis(resolve_db_path(), progress=on_progress)
        except DatabaseNotFound:
            status.update(label="Banco sintético não encontrado", state="error")
            st.write("Gere o banco com `python scripts/generate_mock_data.py` e tente novamente.")
            return None
        except Exception as exc:  # noqa: BLE001 — a página mostra o erro em vez de quebrar
            status.update(label="A análise falhou", state="error")
            st.write(f"{type(exc).__name__}: {exc}")
            return None
        # fica ABERTO logo após rodar, para as etapas e tempos ficarem à vista;
        # nas reexecuções seguintes (filtros, seleção) vira um registro recolhido
        status.update(label=f"Análise concluída em {fmt_seconds(result.total_seconds)}", state="complete", expanded=True)

    st.session_state[RESULT_KEY] = result
    return result


def _render_step_log(result: AnalysisResult) -> None:
    """Registro (recolhido) da última execução, nas reexecuções do script."""
    with st.status(f"Análise concluída em {fmt_seconds(result.total_seconds)}", state="complete", expanded=False):
        for step in result.steps:
            st.write(_step_line(step.label, step.seconds))


def _request_run() -> None:
    """Callback do botão: a análise só roda no clique (o flag vale uma execução)."""
    st.session_state[RUN_FLAG] = True
    st.session_state.pop(DIALOG_KEY, None)


def _clear_result() -> None:
    st.session_state.pop(RESULT_KEY, None)
    st.session_state.pop(DIALOG_KEY, None)


# ----------------------------------------------------------------------
# abrir e fechar a investigação
# ----------------------------------------------------------------------


def _open_investigation(transaction_id: int | None) -> None:
    """Ponto de entrada único: todo botão, linha ou busca passa por aqui."""
    if transaction_id is not None:
        st.session_state[DIALOG_KEY] = int(transaction_id)


def _close_dialog() -> None:
    """A janela foi fechada (X, clique fora ou Esc). Esquece o ID — nenhum
    rerun seguinte reabre — e troca a chave das tabelas, para a mesma linha
    poder ser clicada de novo.
    """
    st.session_state.pop(DIALOG_KEY, None)
    st.session_state[NONCE_KEY] = st.session_state.get(NONCE_KEY, 0) + 1


def _table_key(name: str) -> str:
    return f"{name}_{st.session_state.get(NONCE_KEY, 0)}"


def _pick_row(key: str, ids: list[int]) -> None:
    """Callback da seleção de linha. `ids` são os da tabela como foi desenhada
    (o que a pessoa estava vendo quando clicou).
    """
    rows = st.session_state[key].selection.rows
    if rows and rows[0] < len(ids):
        _open_investigation(ids[rows[0]])


# ----------------------------------------------------------------------
# estado vazio
# ----------------------------------------------------------------------


def _render_empty_state() -> None:
    with st.container(key="tx-empty"):
        st.markdown(
            empty_state(
                "empty",
                "Nenhuma análise executada",
                "Ao clicar, o Sentinel carrega as transações do banco, calcula as features de cada cliente, aplica "
                "o modelo de ML e as regras e classifica cada transação por nível de risco. Os resultados só "
                "aparecem depois da execução.",
            ),
            unsafe_allow_html=True,
        )
        st.button("Executar análise de risco", type="primary", key="tx_run", on_click=_request_run)
        st.markdown(chips_html(PIPELINE_CHIPS), unsafe_allow_html=True)


# ----------------------------------------------------------------------
# resumo
# ----------------------------------------------------------------------


def _render_summary(result: AnalysisResult) -> None:
    summary = summarize(result.frame)
    by_level, by_action = summary["por_nivel"], summary["por_acao"]

    st.subheader("Resumo da análise")
    flagged = by_action.loc[["revisar", "bloquear"]]
    cards = [
        card("Transações analisadas", fmt_int(summary["total"]), "todos os clientes", size="sm"),
        card(
            "Sinalizadas",
            fmt_int(flagged["quantidade"].sum()),
            f"{fmt_pct(flagged['percentual'].sum())} das transações (revisar + bloquear)",
            size="sm",
        ),
    ]
    # Nível e ação andam juntos (baixo → aprovar, ...): um cartão por par.
    for level in LEVELS:
        row = by_level.loc[level]
        action = ACTION_LABEL[ACTION_BY_LEVEL[level]]
        cards.append(
            card(f"Nível {level} · {action}", fmt_int(row["quantidade"]), f"{fmt_pct(row['percentual'])} das transações", LEVEL_COLORS[level], size="sm")
        )
    for col, html in zip(st.columns(5, gap="small"), cards):
        col.markdown(html, unsafe_allow_html=True)

    cfg = result.engine.config
    st.caption(
        f"Configuração desta execução: regras {fmt_pct(result.rules_weight, 0)} / ML {fmt_pct(result.ml_weight, 0)} "
        f"(peso escolhido na validação). Faixas calibradas na validação, no score interno: revisar acima de "
        f"{cfg.bands.review_threshold}, bloquear acima de {cfg.bands.block_threshold} — exibidas como 30 e 70. "
        f"Clientes: {result.customers_by_split[SPLIT_TRAIN]} de treino, "
        f"{result.customers_by_split[SPLIT_VALIDATION]} de validação, {result.customers_by_split[SPLIT_TEST]} de teste."
    )
    metrics_caveat()


# ----------------------------------------------------------------------
# painel: o que aconteceu no período, onde está o risco e os piores casos
# ----------------------------------------------------------------------

DASHBOARD_SUSPECTS = 5
QUEUE_EMPTY = "Fila vazia: todas as transações sinalizadas já têm decisão do analista."


def _daily_chart(result: AnalysisResult) -> go.Figure:
    """Transações por dia, empilhadas por nível de risco."""
    daily = daily_levels(result.frame)
    fig = go.Figure()
    for level in LEVELS:
        fig.add_trace(
            go.Bar(
                x=daily.index,
                y=daily[level],
                name=f"risco {level}",
                marker=dict(color=LEVEL_COLORS[level]),
                hovertemplate="%{x|%d/%m}: %{y} transações<extra>risco " + level + "</extra>",
            )
        )
    apply_plotly_theme(fig)
    fig.update_layout(
        barmode="stack",
        bargap=0.25,
        height=300,
        margin=dict(t=40, b=8, l=8, r=8),  # o topo guarda o lugar da legenda
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),  # acima, longe das datas
        yaxis=dict(automargin=True, title=None),
    )
    fig.update_xaxes(tickformat="%d/%m")
    return fig


def _risk_map(result: AnalysisResult) -> go.Figure:
    """Onde aconteceram as transações de risco alto (tamanho = valor)."""
    high = result.frame[result.frame["level"] == "alto"]
    max_amount = max(float(high["amount"].max()) if len(high) else 1.0, 1.0)
    fig = go.Figure(
        go.Scattergeo(
            lat=high["tx_lat"],
            lon=high["tx_lon"],
            mode="markers",
            marker=dict(
                size=8 + 20 * (high["amount"] / max_amount) ** 0.5,
                color=LEVEL_COLORS["alto"],
                opacity=0.75,
                line=dict(width=1, color=TEXT),
            ),
            customdata=high[["transaction_id", "customer", "city", "amount", "risk_score"]].values,
            hovertemplate="#%{customdata[0]} · %{customdata[1]}<br>%{customdata[2]} · R$ %{customdata[3]:,.2f}"
            "<br>Risk Score %{customdata[4]}<extra></extra>",
        )
    )
    fig.update_geos(
        lataxis_range=[-40, 55],
        lonaxis_range=[-95, 15],
        showland=True,
        landcolor=SURFACE_RAISED,
        showocean=True,
        oceancolor="#0A0A0B",
        showcountries=True,
        countrycolor=SURFACE,
        coastlinecolor=SURFACE,
        showlakes=False,
        showframe=False,
        bgcolor="rgba(0,0,0,0)",
    )
    apply_plotly_theme(fig)
    fig.update_layout(height=300, margin=dict(t=0, b=0, l=0, r=0), showlegend=False)
    return fig


def _suspect_card(result: AnalysisResult, row) -> str:
    a = investigate(result, int(row["transaction_id"])).assessment
    color = LEVEL_COLORS[a.level]
    # O motivo do ML ("padrão semelhante a fraudes") aparece em quase todos;
    # no cartão vale mais mostrar os sinais específicos do caso.
    specific = [r for r in a.reasons if not r.startswith("Modelo estatístico")] or a.reasons
    reasons = "".join(f"<li>{esc(r)}</li>" for r in specific[:2])
    return (
        f'<div class="sx-suspect" style="--lvl:{color}">'
        f'<div class="sx-suspect-score">{a.risk_score}</div>'
        f'<div class="sx-suspect-who">{esc(row["customer"])}</div>'
        f'<div class="sx-suspect-what">{fmt_brl(row["amount"])} · {esc(row["city"])}<br>'
        f'{pd.Timestamp(row["timestamp"]):%d/%m %H:%M} · {ACTION_LABEL[a.action]}</div>'
        f'<ul>{reasons}</ul></div>'
    )


def _render_dashboard(result: AnalysisResult) -> None:
    left, right = st.columns([1.3, 1], gap="medium")
    with left:
        with st.container(key="sx-panel-daily"):
            st.markdown('<div class="sx-panel-title">Transações por dia, por nível de risco</div>', unsafe_allow_html=True)
            st.plotly_chart(_daily_chart(result), key="tx_daily", theme=None, config=CHART_CONFIG)
    with right:
        with st.container(key="sx-panel-riskmap"):
            st.markdown('<div class="sx-panel-title">Onde estão os casos de risco alto</div>', unsafe_allow_html=True)
            st.plotly_chart(_risk_map(result), key="tx_riskmap", theme=None, config=CHART_CONFIG)

    st.markdown(f'<div class="sx-section-title">Os {DASHBOARD_SUSPECTS} casos mais suspeitos</div>', unsafe_allow_html=True)
    for col, (_, row) in zip(st.columns(DASHBOARD_SUSPECTS, gap="small"), top_suspects(result.frame, DASHBOARD_SUSPECTS).iterrows()):
        with col:
            st.markdown(_suspect_card(result, row), unsafe_allow_html=True)
            st.button(
                "Investigar",
                key=f"tx_suspect_{int(row['transaction_id'])}",
                on_click=_open_investigation,
                args=(int(row["transaction_id"]),),
                width="stretch",
            )


# ----------------------------------------------------------------------
# fila do analista: o motor recomenda, o analista decide
# ----------------------------------------------------------------------


def _show_queue_in_table() -> None:
    """Filtra a tabela para a fila INTEIRA: de todos os clientes (não só os de
    teste) e sem os outros filtros, que esconderiam parte dela.
    """
    st.session_state["tx_f_status"] = list(QUEUE_STATUSES)
    for key in ("tx_f_split", "tx_f_level", "tx_f_action", "tx_f_profile", "tx_f_customer"):
        st.session_state[key] = []
    st.session_state.pop("tx_f_amount", None)
    st.session_state[QUEUE_TOAST_KEY] = True


def _queue_row(row) -> None:
    """Uma transação da fila como linha de lista, com o botão de investigar."""
    transaction_id = int(row["transaction_id"])
    with st.container(key=f"sx-row-q-{transaction_id}", horizontal=True, vertical_alignment="center", wrap=False):
        st.markdown(
            row_html(
                row["level"],
                int(row["risk_score"]),
                esc(row["customer"]),
                f'{esc(row["city"])} · {esc(_channel_text(row["channel"], row["payment_method"]))}',
                float(row["amount"]),
                row["timestamp"],
                row["action"],
            ),
            unsafe_allow_html=True,
            width="stretch",
        )
        st.button(
            "Investigar",
            key=f"tx_queue_open_{transaction_id}",
            on_click=_open_investigation,
            args=(transaction_id,),
            help=f"Abrir a investigação da transação #{transaction_id}",
        )


def _render_queue_preview(frame: pd.DataFrame) -> None:
    """As transações mais arriscadas que esperam o analista, uma por linha."""
    queue = review_queue(frame).head(QUEUE_PREVIEW)
    heading = (
        "A única transação que espera decisão" if len(queue) == 1 else f"As {len(queue)} mais arriscadas que esperam decisão"
    )
    st.markdown(f'<div class="sx-card-title sx-list-title">{heading}</div>', unsafe_allow_html=True)
    with st.container(key="sx-list-queue"):
        for _, row in queue.iterrows():
            _queue_row(row)


def _render_queue(frame: pd.DataFrame) -> None:
    counts = status_counts(frame)
    pending = sum(counts[s] for s in QUEUE_STATUSES)
    decided = counts[STATUS_ANALYST_APPROVED] + counts[STATUS_ANALYST_BLOCKED]

    st.subheader("Fila do analista")
    st.caption(
        "O Sentinel recomenda; o analista decide. Toda transação que o motor não aprovou espera aqui uma decisão "
        "final — aprovar ou bloquear —, da mais arriscada para a menos. A decisão fica gravada no banco, numa "
        "tabela própria: a transação original não muda."
    )
    cards = [
        card(
            "Na fila",
            fmt_int(pending),
            f"{fmt_int(counts[STATUS_PENDING_REVIEW])} aguardando revisão · "
            f"{fmt_int(counts[STATUS_PREVENTIVE_BLOCK])} bloqueadas preventivamente",
            LEVEL_COLORS["médio"],
            size="sm",
        ),
        card("Aprovadas pelo analista", fmt_int(counts[STATUS_ANALYST_APPROVED]), "liberadas após revisão", LEVEL_COLORS["baixo"], size="sm"),
        card("Bloqueadas pelo analista", fmt_int(counts[STATUS_ANALYST_BLOCKED]), "bloqueio confirmado", LEVEL_COLORS["alto"], size="sm"),
        card("Decididas", fmt_int(decided), f"de {fmt_int(pending + decided)} que passaram pelo analista", size="sm"),
    ]
    for col, html in zip(st.columns(4, gap="small"), cards):
        col.markdown(html, unsafe_allow_html=True)

    next_id = next_in_queue(frame)
    # lado a lado, cada botão do tamanho do rótulo (em colunas fixas o
    # segundo era cortado em janelas estreitas)
    with st.container(horizontal=True, key="tx-queue-actions"):
        st.button(
            "Abrir próxima da fila",
            type="primary",
            key="tx_queue_next",
            on_click=_open_investigation,
            args=(next_id,),
            disabled=next_id is None,
        )
        st.button("Ver fila completa na tabela", key="tx_queue_table", on_click=_show_queue_in_table)
    if next_id is None:
        st.success(QUEUE_EMPTY, icon=":material/task_alt:")
    else:
        _render_queue_preview(frame)


# ----------------------------------------------------------------------
# tabela investigável
# ----------------------------------------------------------------------


def _render_filters(frame: pd.DataFrame):
    customers = frame[["customer_id", "customer"]].drop_duplicates().sort_values("customer")
    labels = {int(r.customer_id): f"{r.customer} (#{r.customer_id})" for r in customers.itertuples()}
    lo, hi = float(frame["amount"].min()), float(frame["amount"].max())
    lo, hi = float(int(lo)), float(int(hi) + 1)

    with st.expander("Filtros"):
        c1, c2, c3 = st.columns(3)
        levels = c1.multiselect("Nível", LEVELS, key="tx_f_level", placeholder="Todos")
        actions = c2.multiselect("Ação", ACTIONS, key="tx_f_action", placeholder="Todas")
        profiles = c3.multiselect("Perfil do cliente", sorted(frame["profile"].unique()), key="tx_f_profile", placeholder="Todos")
        c4, c5, c6 = st.columns(3)
        picked = c4.multiselect("Cliente", list(labels), format_func=labels.get, key="tx_f_customer", placeholder="Todos")
        # padrão = teste: os scores dos clientes de treino são "dentro da
        # amostra" (o modelo aprendeu com eles), então abrir a tabela neles
        # mostraria um desempenho melhor que o real. Quem quiser, inclui os outros.
        st.session_state.setdefault("tx_f_split", [SPLIT_TEST])
        splits = c5.multiselect(
            "Conjunto",
            [SPLIT_TEST, SPLIT_VALIDATION, SPLIT_TRAIN],
            key="tx_f_split",
            placeholder="Todos",
            help="Abre em \"teste\": clientes que o modelo nunca viu, os únicos que entram na medição de eficiência. "
            "Limpe o filtro para ver todos.",
        )
        amount = c6.slider("Faixa de valor (R$)", lo, hi, (lo, hi), step=1.0, key="tx_f_amount")
        statuses = st.multiselect(
            "Status",
            STATUSES,
            key="tx_f_status",
            placeholder="Todos",
            help="Recomendação do motor somada à decisão do analista. \"Ver fila completa na tabela\" seleciona os dois "
            "status que esperam o analista.",
        )

    return apply_filters(
        frame,
        levels=levels,
        actions=actions,
        customers=picked,
        profiles=profiles,
        amount_range=amount,
        splits=splits,
        statuses=statuses,
    )


def _styled(display: pd.DataFrame):
    return display.style.format(
        {"Valor": fmt_brl, "Data/hora": lambda t: pd.Timestamp(t).strftime("%d/%m/%Y %H:%M")}
    ).apply(style_levels, axis=None)


TABLE_COLUMNS = ["Cliente", "Valor", "Cidade", "Risk Score", "Nível", "Ação", "Status"]


def _render_table(view) -> None:
    """Tabela ordenada por Risk Score decrescente; clicar numa linha abre a
    janela de investigação.
    """
    display = pd.DataFrame(
        {
            "ID": view["transaction_id"].to_numpy(),
            "Cliente": view["customer"].to_numpy(),
            "Valor": view["amount"].to_numpy(),
            "Cidade": view["city"].to_numpy(),
            "Canal": [_channel_text(c, p) for c, p in zip(view["channel"], view["payment_method"])],
            "Data/hora": view["timestamp"].to_numpy(),
            "Risk Score": view["risk_score"].to_numpy(),
            "Nível": view["level"].to_numpy(),
            "Ação": view["action"].to_numpy(),
            "Status": view["status"].to_numpy(),
            "Conjunto": view["conjunto"].to_numpy(),
        }
    )
    key = _table_key("tx_table")
    st.dataframe(
        _styled(display),
        hide_index=True,
        height=420,
        # o essencial à vista; ID, canal, data e conjunto seguem nos dados
        # (filtros e testes) e aparecem na janela de investigação
        column_order=TABLE_COLUMNS,
        column_config=lean_columns(),
        on_select=functools.partial(_pick_row, key, [int(i) for i in view["transaction_id"]]),
        selection_mode="single-row",
        key=key,
    )


# ----------------------------------------------------------------------
# janela de investigação
# ----------------------------------------------------------------------


def _channel_text(channel: str, payment_method) -> str:
    """'Online', 'Presencial · senha' ou 'Presencial · aproximação' (online não tem forma de pagamento)."""
    payment = None if channel == "online" or pd.isna(payment_method) else payment_method
    return CHANNEL_OPTIONS.get((channel, payment), channel)


def _device_text(row) -> str:
    novelty = "novo para este cliente (primeira vez visto)" if row["new_device"] else "já usado antes por este cliente"
    trust = "não confiável" if row["device_untrusted"] else "confiável"
    return f"{row['device_type']} — {novelty}; {trust}"


def _decide(transaction_id: int, decision: str, recommended_action: str, risk_score: int) -> None:
    note = st.session_state.get(f"tx_note_{transaction_id}", "")
    record_decision(resolve_db_path(), transaction_id, decision, recommended_action, risk_score, note)
    st.session_state[DECISION_MSG_KEY] = f"Transação #{transaction_id} {decision} pelo analista."


def _undo(transaction_id: int) -> None:
    undo_decision(resolve_db_path(), transaction_id)
    st.session_state[DECISION_MSG_KEY] = f"Decisão da transação #{transaction_id} desfeita: vale de novo a recomendação do motor."


def _render_decision(transaction_id: int, row, a, decision, next_id: int | None, pending: int) -> None:
    """Recomendação do motor, status atual e os botões da decisão final.
    `decision` é a linha gravada em `analyst_decisions` (ou None).

    Os botões estão dentro da janela, que o Streamlit reexecuta sozinha; por
    isso cada ação termina em `st.rerun()` (a página inteira): os contadores
    da fila, atrás da janela, ficam atualizados e a janela continua aberta
    porque o ID segue em `st.session_state`.
    """
    with st.container(key="sx-panel-decision"):
        st.markdown('<div class="sx-panel-title">Decisão do analista</div>', unsafe_allow_html=True)
        st.markdown(f"Recomendação do Sentinel: **{ACTION_LABEL[a.action]}** · Status: **{row['status']}**")
        if decision is not None:
            note = f" Observação: “{decision['note']}”." if isinstance(decision["note"], str) else ""
            st.caption(
                f"Decidida em {pd.Timestamp(decision['decided_at']):%d/%m/%Y às %H:%M}, com Risk Score "
                f"{decision['risk_score']} e recomendação \"{ACTION_LABEL[decision['recommended_action']]}\".{note}"
            )
        st.text_input(
            "Observação (opcional)",
            key=f"tx_note_{transaction_id}",
            max_chars=500,
            placeholder="ex.: cliente confirmou a compra por telefone",
        )
        approve_col, block_col, undo_col = st.columns(3, gap="small")
        if approve_col.button(
            "Aprovar transação", key="tx_approve", disabled=row["decision"] == DECISION_APPROVED, width="stretch"
        ):
            _decide(transaction_id, DECISION_APPROVED, a.action, a.risk_score)
            st.rerun()
        if block_col.button(
            "Bloquear transação", key="tx_block", type="primary", disabled=row["decision"] == DECISION_BLOCKED, width="stretch"
        ):
            _decide(transaction_id, DECISION_BLOCKED, a.action, a.risk_score)
            st.rerun()
        if undo_col.button("Desfazer decisão", key="tx_undo", disabled=row["decision"] is None, width="stretch"):
            _undo(transaction_id)
            st.rerun()
        if pending == 0:
            st.success(QUEUE_EMPTY, icon=":material/task_alt:")
        elif next_id is None:
            st.caption("Esta é a única transação que ainda espera decisão.")
        elif st.button("Próxima da fila →", key="tx_panel_next"):
            _open_investigation(next_id)
            st.rerun()


ML_CAVEAT = (
    "o score do ML não é probabilidade calibrada. O treino dá peso maior às fraudes (classes balanceadas), o que "
    "infla o número: ele serve para ordenar por risco, não para dizer a chance de ser fraude"
)


def _decimal(value: float, places: int) -> str:
    return f"{value:.{places}f}".replace(".", ",")


def _render_ml_explanation(result: AnalysisResult, transaction_id: int) -> None:
    """Expander com a conta do score de ML: valor → z → contribuição → s → p."""
    with st.expander("Como o ML calculou este score"):
        e = explain_ml(result, transaction_id)
        simulation_notice(ML_CAVEAT)
        st.caption(
            "z = (valor − média do treino) ÷ desvio do treino; contribuição = coeficiente × z. Positiva empurra para "
            "fraude, negativa para legítima. O valor é o que entra no modelo: sim/não vira 1/0, a velocidade vai em "
            "log(1 + km/h), a distância numa escala de 0 a 1 e o valor acima da média é a razão menos 1."
        )
        display = e.table.rename(
            columns={
                "caracteristica": "Característica",
                "valor": "Valor",
                "z": "z",
                "coeficiente": "Coeficiente",
                "contribuicao": "Contribuição",
            }
        )
        st.dataframe(
            display.style.format(
                {
                    "Valor": lambda v: f"{round(v, 3):g}".replace(".", ","),
                    "z": lambda v: _decimal(v, 2),
                    "Coeficiente": lambda v: _decimal(v, 3),
                    "Contribuição": lambda v: _decimal(v, 3),
                }
            ),
            hide_index=True,
            height="content",
        )
        st.markdown(
            panel(
                "Da soma ao score",
                facts_grid(
                    [
                        ("Intercepto b", _decimal(e.intercept, 3)),
                        ("Soma s = b + contribuições", _decimal(e.total, 3)),
                        ("Probabilidade p = 1 ÷ (1 + e^(−s))", _decimal(e.probability, 4)),
                        ("Score do ML = 100 × p", _decimal(e.score, 1)),
                    ]
                ),
            ),
            unsafe_allow_html=True,
        )
        cfg = result.engine.config
        st.caption(
            f"Os números da tabela estão arredondados. Este é só o score do ML: no Risk Score ele pesa "
            f"{fmt_pct(cfg.ml_weight, 0)}, e as regras, {fmt_pct(cfg.behavior_weight, 0)}. Coeficientes e média são os "
            f"do modelo treinado nesta análise; a conta é a de `src/risk/ml_from_scratch.py`."
        )


def _render_investigation(result: AnalysisResult, frame: pd.DataFrame, decisions: pd.DataFrame, transaction_id: int) -> None:
    inv = investigate(result, transaction_id)
    row, a = inv.row, inv.assessment
    cfg = result.engine.config
    status_row = frame[frame["transaction_id"] == transaction_id].iloc[0]
    decision = decisions.loc[transaction_id] if transaction_id in decisions.index else None

    st.markdown(f"Transação #{transaction_id} · {esc(row['customer'])}")
    st.caption(
        f"Score interno {a.raw_score} = {fmt_pct(cfg.ml_weight, 0)} × ML ({a.ml_score:.0f}) + "
        f"{fmt_pct(cfg.behavior_weight, 0)} × regras ({a.behavior_score:.0f}), com o piso de viagem impossível "
        f"quando aplicável. O Risk Score exibido é o score interno reescalado para que as faixas calibradas "
        f"({cfg.bands.review_threshold} e {cfg.bands.block_threshold}) apareçam como 30 e 70."
    )

    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown(score_card(a, cfg), unsafe_allow_html=True)
        pending = int(frame["status"].isin(QUEUE_STATUSES).sum())
        _render_decision(transaction_id, status_row, a, decision, next_in_queue(frame, exclude=transaction_id), pending)
        st.markdown(reasons_panel(a), unsafe_allow_html=True)
        truth = "fraude" if row["is_fraud"] else "legítima"
        scenario = f" — {SCENARIO_LABEL.get(row['fraud_scenario'], row['fraud_scenario'])}" if row["is_fraud"] else ""
        st.caption(f"Rótulo da simulação (não existe em produção real): {truth}{scenario}.")
    with right:
        render_map(row, "tx_map")
        # Hábito estimado só com as compras ANTERIORES a esta — o mesmo com
        # que o motor a comparou. Vazio nas primeiras compras do cliente.
        known = pd.notna(row["habit_avg_amount"])
        habit_amount = fmt_brl(row["habit_avg_amount"]) if known else "sem histórico suficiente"
        window = f"{fmt_hour(row['habit_hour_start'])}–{fmt_hour(row['habit_hour_end'])}" if known else "sem histórico suficiente"
        st.markdown(
            facts_panel(
                "Ficha da transação",
                [
                    ("Cliente", f"{esc(row['customer'])} (#{row['customer_id']}) — perfil {esc(row['profile'])}"),
                    ("Valor", f"{fmt_brl(row['amount'])}" f'<div class="k">média habitual do cliente: {habit_amount}</div>'),
                    ("Cidade da compra", f"{esc(row['city'])} — {esc(row['merchant'])}"),
                    (
                        "Data e horário",
                        f"{row['timestamp']:%d/%m/%Y} às {row['timestamp']:%H:%M}" f'<div class="k">janela habitual: {window}</div>',
                    ),
                    ("Local habitual", f"{esc(row['home_city'])} (residência)"),
                    ("Distância da residência", fmt_km(row["distance_from_home_km"])),
                    ("Dispositivo", esc(_device_text(row))),
                    ("Canal e pagamento", esc(_channel_text(row["channel"], row["payment_method"]))),
                    ("Conjunto", esc(row["conjunto"])),
                ],
            ),
            unsafe_allow_html=True,
        )
    # largura inteira da janela: a tabela tem cinco colunas
    _render_ml_explanation(result, transaction_id)


def _investigation_dialog(result: AnalysisResult, frame: pd.DataFrame, decisions: pd.DataFrame, transaction_id: int) -> None:
    """Abre a janela da transação. O título muda com o ID, então o diálogo é
    declarado a cada chamada.
    """

    @st.dialog(f"Investigação da transação #{transaction_id}", width="large", on_dismiss=_close_dialog)
    def window() -> None:
        _render_investigation(result, frame, decisions, transaction_id)

    window()


# ----------------------------------------------------------------------
# eficiência medida ao vivo
# ----------------------------------------------------------------------


def _render_efficiency(result: AnalysisResult) -> None:
    eff = efficiency(result)
    m = eff["metrics"]
    frauds, legit = eff["frauds"], eff["legit"]

    st.subheader("Eficiência medida nesta análise")
    simulation_notice(SIMULATION_NOTICE)
    st.caption(
        f"Calculada agora, só sobre os {eff['customers']} clientes de TESTE "
        f"({fmt_int(eff['transactions'])} transações, {fmt_int(frauds)} fraudes): clientes que o modelo nunca viu no "
        f"treino e cujos dados não serviram para escolher peso nem faixas. Treino e validação ficam de fora — "
        f"métricas ali não seriam eficiência. \"Sinalizada\" = decisão revisar ou bloquear."
    )

    cols = st.columns(4)
    cols[0].markdown(
        card("Fraudes capturadas", f"{m['tp']} de {frauds}", f"{fmt_pct(m['recall'])} das fraudes sinalizadas", LEVEL_COLORS["baixo"], size="sm"),
        unsafe_allow_html=True,
    )
    cols[1].markdown(
        card("Falsos positivos", fmt_int(m["fp"]), f"{fmt_pct(m['fp'] / legit if legit else 0)} das {fmt_int(legit)} legítimas", LEVEL_COLORS["alto"], size="sm"),
        unsafe_allow_html=True,
    )
    cols[2].markdown(
        card("Fraudes perdidas", fmt_int(m["fn"]), "aprovadas automaticamente", LEVEL_COLORS["alto"], size="sm"),
        unsafe_allow_html=True,
    )
    cols[3].markdown(
        card("Precisão da sinalização", fmt_pct(m["precision"]), "das sinalizadas, eram fraude", size="sm"),
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.1, 1], gap="medium")
    with left:
        st.markdown(
            panel("Matriz de confusão", confusion_matrix_html(m["tn"], m["fp"], m["fn"], m["tp"])),
            unsafe_allow_html=True,
        )
    with right:
        by_action = eff["by_action"]
        st.markdown(
            panel(
                "Decisão do sistema × rótulo da simulação",
                html_table(
                    ["Ação", "Legítimas", "Fraudes"],
                    [[ACTION_LABEL[a], fmt_int(r["legítima"]), fmt_int(r["fraude"])] for a, r in by_action.iterrows()],
                ),
            ),
            unsafe_allow_html=True,
        )
        scenario = eff["by_scenario"]
        st.markdown(
            panel(
                "Fraudes capturadas por cenário",
                bar_rows(
                    [
                        (
                            SCENARIO_LABEL.get(name, name.replace("_", " ")),
                            f"{int(r['detected'])} de {int(r['total'])}",
                            float(r["recall"]),
                            fmt_pct(r["recall"]),
                        )
                        for name, r in scenario.iterrows()
                    ]
                ),
            ),
            unsafe_allow_html=True,
        )


def _render_model(result: AnalysisResult) -> None:
    weights = model_weights(result)
    strongest = max(abs(v) for _, v in weights) or 1.0
    st.subheader("O que o modelo de ML aprendeu")
    st.caption(
        "Pesos que a Regressão Logística aprendeu SOZINHA com as transações de treino: ninguém os escreveu. "
        "Quanto maior a barra, mais a característica move o score de ML; positivo aumenta o risco, negativo "
        "diminui. As características estão padronizadas, então os pesos são comparáveis entre si. Como os "
        "dados são simulados, os pesos mostram o que distingue as fraudes DESTA simulação."
    )
    st.markdown(
        panel(
            "Peso de cada característica no score de ML",
            bar_rows(
                [
                    (label, "aumenta o risco" if value > 0 else "diminui o risco", abs(value) / strongest, f"{value:+.2f}".replace(".", ","))
                    for label, value in weights
                ]
            ),
        ),
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------
# página
# ----------------------------------------------------------------------


def _parse_lookup(text: str) -> int | None:
    text = (text or "").strip().lstrip("#")
    return int(text) if text.isdigit() else None


def _submit_lookup(valid_ids: frozenset) -> None:
    """Callback do formulário de busca: ID existente abre a janela; senão, avisa."""
    text = st.session_state.get("tx_lookup", "").strip()
    if not text:
        return
    transaction_id = _parse_lookup(text)
    if transaction_id in valid_ids:
        _open_investigation(transaction_id)
    else:
        st.session_state[LOOKUP_ERROR_KEY] = f"Não encontrei a transação \"{text}\" nesta análise."


def _render_lookup(valid_ids: frozenset) -> None:
    with st.form("tx_lookup_form", clear_on_submit=True, border=False):
        field, button = st.columns([0.7, 0.3], vertical_alignment="bottom")
        field.text_input("Ou investigue por ID da transação", key="tx_lookup", placeholder="ex.: 1976 (Enter abre)")
        button.form_submit_button("Abrir investigação", on_click=_submit_lookup, args=(valid_ids,))
    error = st.session_state.pop(LOOKUP_ERROR_KEY, None)
    if error:
        st.warning(error)


def _scroll_to_table() -> None:
    """Leva a página até a tabela. O contador muda o conteúdo a cada pedido, para
    o script rodar de novo mesmo que a pessoa clique duas vezes.
    """
    count = st.session_state.get("tx_scroll_count", 0) + 1
    st.session_state["tx_scroll_count"] = count
    st.html(
        f"<script>/* {count} */ setTimeout(() => document.getElementById('sx-tx-anchor')"
        "?.scrollIntoView({behavior: 'smooth', block: 'start'}), 150);</script>",
        unsafe_allow_javascript=True,
    )


def render():
    st.title("Central de Transações")
    st.markdown(
        "Análise de risco das transações do banco sintético — executada ao vivo, sob demanda. "
        f"Atenção: {SIMULATION_NOTICE}."
    )

    db_path = resolve_db_path()
    problem = database_problem(db_path)
    if problem:
        st.error(problem, icon=":material/database_off:")
        return

    message = st.session_state.pop(DECISION_MSG_KEY, None)
    if message:
        st.toast(message, icon=":material/gavel:")

    run = st.session_state.pop(RUN_FLAG, False)
    result = st.session_state.get(RESULT_KEY)
    if result is None and not run:
        _render_empty_state()
        return

    action_col, clear_col, _ = st.columns([0.3, 0.2, 0.5])
    action_col.button("Executar análise de risco", type="primary", key="tx_run", on_click=_request_run)
    clear_slot = clear_col.empty()  # preenchido depois: o botão só existe com resultado

    just_ran = False
    if run:
        result = _run_with_status()
        just_ran = result is not None
    if result is None:
        return  # a análise falhou: a explicação já está no status e o botão acima permite tentar de novo
    clear_slot.button("Limpar resultado", key="tx_clear", on_click=_clear_result)
    if not just_ran:
        _render_step_log(result)

    _render_summary(result)
    _render_dashboard(result)

    # Decisões: lidas do banco a cada reexecução (consulta pequena); a análise não roda de novo.
    decisions = load_decisions(db_path)
    frame = with_status(result.frame, decisions)
    _render_queue(frame)

    st.markdown('<div id="sx-tx-anchor"></div>', unsafe_allow_html=True)
    st.subheader("Transações")
    view = _render_filters(frame).reset_index(drop=True)
    st.caption(
        f"Mostrando {fmt_int(len(view))} de {fmt_int(len(frame))} transações, ordenadas por Risk Score "
        "decrescente. **Clique numa linha** para abrir a investigação numa janela, ou busque pelo ID abaixo."
    )
    _render_table(view)
    valid_ids = frozenset(int(i) for i in result.frame["transaction_id"])
    _render_lookup(valid_ids)
    if st.session_state.pop(QUEUE_TOAST_KEY, False):
        st.toast(f"Tabela filtrada: {fmt_int(len(view))} transações da fila, de todos os clientes.", icon=":material/filter_alt:")
        _scroll_to_table()

    _render_efficiency(result)
    _render_model(result)

    # uma janela só, por último: o resto da página já está desenhado atrás dela
    transaction_id = st.session_state.get(DIALOG_KEY)
    if transaction_id is not None:
        if transaction_id in valid_ids:
            _investigation_dialog(result, frame, decisions, transaction_id)
        else:
            st.session_state.pop(DIALOG_KEY, None)

