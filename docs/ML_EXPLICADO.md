# Como o Machine Learning do Sentinel funciona — roteiro para a banca

> **Dados sintéticos.** Os rótulos de fraude foram gerados com os mesmos sinais
> que o modelo lê (circularidade). Os números abaixo validam a **lógica** do
> sistema; não provam desempenho em fraude real.

Todos os números são do banco sintético padrão (seed 42, 130 clientes) e saem
executados no notebook
[`notebooks/02_ml_do_zero.ipynb`](../notebooks/02_ml_do_zero.ipynb).

## Em 30 segundos

O modelo é uma **Regressão Logística**. Ele olha 11 sinais de cada compra,
multiplica cada um por um peso que aprendeu no treino, soma tudo e transforma a
soma num número de 0 a 1. Esse número × 100 é o score de ML, que o motor
combina com um score de regras explicáveis.

O motor treina com o scikit-learn. A mesma conta foi reescrita passo a passo,
só com NumPy, e os testes mostram que o resultado é o mesmo.

## Onde está cada coisa

| O quê | Onde |
|---|---|
| Modelo usado pelo motor (scikit-learn) | [`src/risk/ml_score.py`](../src/risk/ml_score.py): `MLScorer`, `ml_feature_matrix`, `ML_FEATURES` |
| A conta feita do zero (não é usada pelo motor) | [`src/risk/ml_from_scratch.py`](../src/risk/ml_from_scratch.py): `sigmoid`, `Standardizer`, `balanced_sample_weights`, `objective`, `ScratchLogisticRegression` (`fit`, `explain`), `average_precision`, `compare_with_sklearn` |
| Como cada característica é calculada | [`src/synthetic/features.py`](../src/synthetic/features.py) |
| Split por cliente, métricas, calibração de limiares | [`src/risk/evaluation.py`](../src/risk/evaluation.py) |
| Combinação do ML com as regras | [`src/risk/engine.py`](../src/risk/engine.py): `combine_scores` |
| Escolha do peso na validação | [`src/risk/report.py`](../src/risk/report.py): `choose_rules_weight` |
| Provas de equivalência | [`tests/test_ml_from_scratch.py`](../tests/test_ml_from_scratch.py) |
| A conta de uma transação na tela | Central de Transações → janela de investigação → **Como o ML calculou este score**: [`app/risk_analysis.py`](../app/risk_analysis.py): `explain_ml` (o `explain` do zero com os pesos do modelo do motor) |

## Os dados

Split **por cliente**: o modelo é avaliado em clientes que nunca viu.

| Conjunto | Clientes | Transações | Fraudes | Para quê |
|---|---|---|---|---|
| treino | 64 | 3.311 | 111 | ajustar o modelo |
| validação | 27 | 1.345 | 40 | escolher peso e limiares |
| teste | 39 | 2.256 | 56 | medir |

**Por que não usar acurácia:** no teste, "aprovar tudo" acerta 97,5% e não pega
nenhuma fraude. O motor acerta 88,5% e pega 55 das 56.

## A conta, passo a passo

**0. Características (11).** Calculadas só com o passado do cliente.

| Característica | Mede | Cálculo |
|---|---|---|
| `amount_deviation` | valor fora do padrão | `(valor − média) / média` das compras anteriores (0 com menos de 5) |
| `location_distance` | distância de casa | `ln(1 + km) / ln(1 + 20.000)` |
| `unusual_hour` | fora do horário habitual | horas até a janela habitual (quantis 5% e 95%) `/ 12` (0 com menos de 5 compras) |
| `new_device` | aparelho nunca usado | 0 ou 1 |
| `new_city` | primeira compra na cidade | 0 ou 1 (a cidade natal nunca conta) |
| `device_untrusted` | aparelho não confiável | 0 ou 1 |
| `log_speed_kmh` | velocidade desde a compra anterior | `ln(1 + km/h)` |
| `is_impossible_travel` | mais de 900 km/h | 0 ou 1 |
| `is_online` | compra online | 0 ou 1 |
| `is_contactless` | aproximação | 0 ou 1 |
| `channel_rarity` | canal raro para o cliente | `1 − compras anteriores no canal / compras anteriores` |

**1. Padronização** (média e desvio do treino):
`z_j = (x_j − média_j) / desvio_j`

**2. Soma ponderada:** `s = b + Σ w_j · z_j`

**3. Sigmoide:** `p = 1 / (1 + e^(−s))`, e o score de ML é `p × 100`.

**4. Perda** que o treino minimiza (log loss ponderada + penalidade L2, C = 1):
`L = ½‖w‖² + C · Σ peso_i · ( −[y_i ln p_i + (1 − y_i) ln(1 − p_i)] )`

**5. Pesos de classe** (`class_weight="balanced"`): `peso_c = n / (2 · n_c)`

- legítima: 3.311 / (2 × 3.200) = **0,517**
- fraude: 3.311 / (2 × 111) = **14,914**

Com isso as duas classes somam o mesmo peso (1.655,5 cada).

**6. Gradiente** (para onde a perda sobe):
`∂L/∂w = w + C · Σ peso_i (p_i − y_i) z_i` e `∂L/∂b = C · Σ peso_i (p_i − y_i)`

**7. Descida do gradiente:** `θ ← θ − passo · gradiente`, começando em zero.
A perda parte de `n · ln 2 = 2.295,0` e chega a **564,14** em **304
iterações** (passo inicial 0,001, reduzido à metade quando a perda não cai o
suficiente).

## O que o modelo aprendeu

Coeficientes sobre características padronizadas (do zero × scikit-learn):

| Característica | Do zero | scikit-learn |
|---|---|---|
| `unusual_hour` | +0,9585 | +0,9582 |
| `amount_deviation` | +0,9529 | +0,9529 |
| `is_online` | +0,9043 | +0,9052 |
| `new_city` | +0,7387 | +0,7386 |
| `channel_rarity` | −0,7337 | −0,7330 |
| `new_device` | +0,6037 | +0,6033 |
| `location_distance` | +0,4560 | +0,4562 |
| `log_speed_kmh` | +0,2829 | +0,2830 |
| `device_untrusted` | +0,2736 | +0,2743 |
| `is_impossible_travel` | +0,2561 | +0,2557 |
| `is_contactless` | +0,0564 | +0,0592 |
| intercepto | −2,7974 | −2,7971 |

## Prova de equivalência

| Medida | Resultado | Limite no teste automático |
|---|---|---|
| Maior diferença entre coeficientes | 0,0028 | ≤ 0,01 |
| Diferença no intercepto | 0,0003 | ≤ 0,01 |
| Maior diferença de probabilidade (teste) | 0,0016 | ≤ 0,01 |
| PR-AUC no teste: do zero / scikit-learn | 0,75425 / 0,75426 | diferença < 0,0005 |

**De onde vem a diferença:** a função minimizada é a mesma; muda quando cada um
para. O scikit-learn usa o otimizador L-BFGS com a tolerância padrão e para um
pouco antes do mínimo (perda 564,14337 contra 564,14297). Apertando a
tolerância dele, a maior distância até os nossos coeficientes cai de 0,0028
para 0,000001.

## Uma transação, conta por conta

Fraude do teste com o score de ML mediano (critério fixo), transação #4164:
compra online de R$ 290,65 a 1.038 km de casa, em aparelho novo.

| Característica | Contribuição (`w · z`) |
|---|---|
| `new_device` | +5,09 |
| `is_online` | +1,41 |
| `location_distance` | +1,33 |
| `device_untrusted` | +0,89 |
| `channel_rarity` | −0,41 |
| `amount_deviation` | −0,26 |
| `unusual_hour` | −0,25 |
| `new_city` | −0,11 |
| `log_speed_kmh` | +0,08 |
| `is_contactless` | −0,03 |
| `is_impossible_travel` | −0,03 |
| **soma** | **+7,71** |
| intercepto | −2,80 |
| **s** | **+4,91** |

`p = 1 / (1 + e^(−4,91)) = 0,9927` → score de ML **99,3** (o scikit-learn dá o
mesmo).

## Precisão, recall e PR-AUC

Limiar escolhido na validação (o maior que ainda pega ≥ 90% das fraudes):
sinaliza se o score de ML for maior que 20. No teste, ML sozinho (relatório
oficial, scikit-learn):

| | não sinalizada | sinalizada |
|---|---|---|
| era legítima | 1.989 | 211 |
| era fraude | 1 | 55 |

- **precisão** = 55 / (55 + 211) = 0,207
- **recall** = 55 / (55 + 1) = 0,982
- **PR-AUC** (average precision) = `Σ (R_k − R_{k−1}) · P_k` = 0,754 (um
  sorteio daria 0,025)

A versão do zero dá 210 alarmes falsos em vez de 211: os até 0,0016 de
diferença mudam de lado uma transação rente ao limiar.

## Como o ML entra no motor

`score interno = 0,7 × regras + 0,3 × ML`, arredondado. Viagem impossível nunca
é aprovada automaticamente.

- **Peso atual: 70% regras / 30% ML**, escolhido na validação (maior PR-AUC com
  no mínimo 30% de peso nas regras). Textos que registram a Etapa 12 citam o
  inverso (30% regras / 70% ML); vale o código.
- **Faixas calibradas na validação:** 0-18 aprovar, 19-79 revisar, 80-100
  bloquear (na tela, remapeadas para 30 e 70).
- Na transação acima: `0,7 × 55,6 + 0,3 × 99,3 = 68,7` → 69 → **revisar**
  (Risk Score exibido 64).

| No teste | PR-AUC | Precisão | Recall | Falsos positivos |
|---|---|---|---|---|
| Só regras | 0,629 | 0,172 | 0,804 | 217 |
| Só ML | **0,754** | 0,207 | 0,982 | 211 |
| Motor (70/30) | 0,694 | 0,176 | 0,982 | 258 |

## Perguntas prováveis

**Por que Regressão Logística?** É o modelo supervisionado mais simples que
combina vários sinais e deixa a conta aberta: cada característica tem um peso,
e cada decisão se decompõe em parcelas.

**Um score 99 quer dizer 99% de chance de fraude?** Não. Os pesos de classe
fazem o modelo se comportar como se metade das compras fosse fraude, o que
infla `p`. O score serve para ordenar por risco.

**Por que `channel_rarity` é negativo?** Colinearidade com `is_online`: as duas
carregam informação parecida e dividem o efeito. Não se lê esse coeficiente
sozinho. Isso aparece na tela: as regras podem listar "canal raro" como motivo
enquanto, na conta do ML, a contribuição dessa característica é negativa.

**O ML é melhor que o motor?** No teste da seed 42, sim (PR-AUC 0,754 contra
0,694). Em 3 das 5 seeds testadas o motor fica à frente
([`RISK_ENGINE.md`](RISK_ENGINE.md), limitação 6). As regras pesam por
explicabilidade, não porque melhorem o número.

**Por que a curva de pesos não aponta um vencedor claro?** Na validação, o
PR-AUC vai só de 0,619 a 0,627 entre 30% e 80% de regras. Com 40 fraudes, a
escolha é frágil.

## Limitações

1. Dados sintéticos com rótulos circulares: nada aqui mede fraude real (ver
   [`VALIDACAO.md`](VALIDACAO.md)).
2. Amostra pequena: 111 fraudes no treino e 56 no teste. O PR-AUC do ML é 0,553
   na validação e 0,754 no teste, o que mostra o tamanho da incerteza.
3. Modelo linear: cada sinal soma sua parte; ele não aprende sozinho que um
   sinal só é suspeito junto de outro.
4. A probabilidade não é calibrada.
5. Muitos alarmes falsos no limiar atual; num banco real o limiar seria
   escolhido pelo custo.
6. A versão do zero é didática: não tem os recursos numéricos de um otimizador
   de produção e existe para explicar e conferir.

## Como reproduzir

```bash
pytest tests/test_ml_from_scratch.py
jupyter nbconvert --to notebook --execute --inplace notebooks/02_ml_do_zero.ipynb
```
