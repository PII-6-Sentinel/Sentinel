"""Apoio aos testes de interface com `st.dialog` e seleção de linha.

O `AppTest` (Streamlit 1.66.1) ENXERGA o conteúdo de um `st.dialog` e permite
usar os widgets de dentro dele. O que ele não oferece, por API pública, são
dois eventos que o navegador envia:

- fechar a janela (X, clique fora ou Esc);
- clicar numa linha de um `st.dataframe`.

Os dois chegam ao servidor como estado de widget; estas funções montam
exatamente esse estado e reexecutam o script, de modo que os callbacks REAIS
(`on_dismiss`, `on_select`) rodam. Usam a API interna do `AppTest`
(`_tree.get_widget_states` e `_run`): se uma versão futura do Streamlit
mudar isso, o ajuste é só aqui. O que continua fora do alcance dos testes é
o lado do navegador (a janela de fato aparecer, o foco, a rolagem), que se
confere à mão.
"""

import json

from streamlit.testing.v1 import AppTest


def dialog_title(at: AppTest) -> str | None:
    """Título da janela aberta nesta execução (None se não há janela)."""
    found = at.get("dialog")
    return found[0].proto.dialog.title if found else None


def close_dialog(at: AppTest) -> AppTest:
    """O mesmo evento que o X, o clique fora ou o Esc enviam."""
    window = at.get("dialog")[0]
    states = at._tree.get_widget_states()
    event = states.widgets.add()
    event.id = window.proto.dialog.id
    event.trigger_value = True
    return at._run(states)


def dataframe(at: AppTest, key_prefix: str):
    """O `st.dataframe` cuja chave começa por `key_prefix`."""
    return next(d for d in at.dataframe if str(d.key).startswith(key_prefix))


def select_row(at: AppTest, key_prefix: str, position: int) -> AppTest:
    """Clica na linha `position` (como desenhada) da tabela."""
    table = dataframe(at, key_prefix)
    states = at._tree.get_widget_states()
    event = states.widgets.add()
    event.id = table.proto.id
    event.string_value = json.dumps({"selection": {"rows": [position], "columns": [], "cells": []}})
    return at._run(states)
