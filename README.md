# Radar de Quebra de Safra por Clima

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Status](https://img.shields.io/badge/status-recorte%20inicial-orange)
![Validação](https://img.shields.io/badge/valida%C3%A7%C3%A3o-walk--forward-success)
![Dados](https://img.shields.io/badge/dados-p%C3%BAblicos%20IBGE%20%2B%20INMET-informational)

Pipeline reprodutível de machine learning que estima o **rendimento agrícola municipal** (kg/ha) a partir de variáveis climáticas do ciclo da safra e do histórico do próprio município, e sinaliza **risco de quebra de safra**. O projeto foi desenhado com postura conservadora contra vazamento de dados (*data leakage*) e contra falhas de execução.

**Status:** o pipeline está implementado e coberto por testes automatizados (`pytest`), mas **nenhuma execução com clima real foi documentada neste repositório**. Este README não cita métricas de desempenho de propósito: qualquer número só vale depois de rodar com o INMET real. Somente **soja no Paraná** tem janela de ciclo plausível; as demais culturas são **experimentais** (o programa avisa ao executar).

O recorte inicial é parametrizável: **uma UF e uma cultura** (padrão: soja no Paraná, 2003 a 2023). O mesmo código roda para outras UFs e culturas por argumentos de linha de comando.

---

## Sumário

1. [Visão geral](#visão-geral)
2. [Fontes de dados](#fontes-de-dados)
3. [Arquitetura do projeto](#arquitetura-do-projeto)
4. [Fluxo do pipeline](#fluxo-do-pipeline)
5. [Instalação](#instalação)
6. [Execução](#execução)
7. [Parâmetros principais](#parâmetros-principais)
8. [Dados do INMET e fallback automático](#dados-do-inmet-e-fallback-automático)
9. [Regra de pareamento município e estação](#regra-de-pareamento-município-e-estação)
10. [Como o projeto previne vazamento de dados e falhas de execução](#como-o-projeto-previne-vazamento-de-dados-e-falhas-de-execução)
11. [Metodologia de modelagem e avaliação](#metodologia-de-modelagem-e-avaliação)
12. [Saídas geradas](#saídas-geradas)
13. [Limitações conhecidas](#limitações-conhecidas)
14. [Próximos passos](#próximos-passos)

---

## Visão geral

| Item | Definição |
|---|---|
| Unidade de análise | Município e ano de safra |
| Alvo principal | Rendimento médio da produção (kg/ha), PAM/IBGE |
| Alvo derivado | Quebra de safra: rendimento abaixo de 85% da média dos três anos mais recentes **já publicados** (t-2, t-3 e t-4 com a defasagem padrão de 2 anos; limiar configurável) |
| Variáveis | Defasagens do próprio rendimento, área, coordenadas, clima do ciclo e anomalias climáticas |
| Validação | Walk-forward cronológico, sem embaralhamento |
| Alvo de modelagem | Razão rendimento / média histórica do município (reconvertida para kg/ha), para não depender da tendência tecnológica; `--alvo absoluto` desativa |
| Seleção de modelo | Erro absoluto médio fora da amostra, bootstrap que reamostra **anos** e teste de equivalência (TOST) com margem configurável |
| Referências | Três baselines (média dos 3 anos publicados, último valor publicado, tendência linear por município); vale o melhor na validação |
| Ablação | O mesmo modelo com e sem clima, na validação e no teste |
| Otimização | Optuna (TPE) no mesmo critério da seleção (MAE); os parâmetros só são adotados se vencerem num ano de validação **fora da busca** |
| Teste final | Últimos anos da série, com **o mesmo protocolo da validação** (retreino anual); cada consulta ao teste fica registrada |

---

## Fontes de dados

Somente três fontes públicas são usadas:

1. **PAM/IBGE via SIDRA** (`apisidra.ibge.gov.br`), tabela 5457: rendimento médio, área colhida e área plantada por município e ano.
2. **IBGE Localidades e Malhas** (`servicodados.ibge.gov.br`): código de município com 7 dígitos, UF e centroide calculado a partir da malha municipal.
3. **INMET**: consulta programática (`apitempo.inmet.gov.br`) com timeout, retentativas e disjuntor de falhas, com **fallback automático para arquivos locais**.

---

## Arquitetura do projeto

```text
Radar-Quebra-Safra/
├── data/
│   ├── raw/
│   │   ├── sidra_pam/
│   │   ├── ibge_localidades/
│   │   └── inmet_clima/
│   ├── interim/
│   │   ├── municipios_estacoes.parquet
│   │   └── base_consolidada_temporal.parquet
│   └── processed/
│       ├── treino.parquet
│       ├── validacao.parquet
│       └── teste.parquet
├── notebooks/
│   └── 01_eda_apenas_treino.ipynb
├── src/
│   ├── __init__.py                  configuração central e exceções
│   ├── ingestao_api.py              SIDRA, IBGE e INMET (API + fallback)
│   ├── limpeza_e_pareamento.py      validação, limpeza e pareamento espacial
│   ├── features_sem_vazamento.py    variáveis causais, divisão cronológica, testes anti-vazamento
│   ├── selecao_e_optuna.py          comparação estatística e otimização
│   ├── treino_e_avaliacao.py        avaliação no teste, resíduos, persistência
│   └── relatorios_e_graficos.py     gráficos e relatórios em Markdown
├── tests/                           pytest: vazamento, janela climática, estatística
├── models/
│   ├── melhor_modelo_safra.joblib
│   ├── hiperparametros_e_metricas.json
│   └── registro_avaliacoes_teste.jsonl
├── reports/
│   ├── figures/
│   ├── relatorio_eda.md
│   ├── comparacao_estatistica_modelos.md
│   └── relatorio_final_modelo.md
├── main.py
├── requirements.txt
└── README.md
```

Os arquivos em `data/interim`, `data/processed`, `models` e `reports` são gerados pela execução.

---

## Fluxo do pipeline

```mermaid
flowchart LR
    A[SIDRA PAM] --> D[Limpeza e validação]
    B[IBGE Localidades e Malhas] --> D
    C[INMET API] -->|falha ou timeout| F[Fallback local]
    C --> D
    F --> D
    D --> E[Pareamento município e estação]
    E --> G[Variáveis causais por ciclo]
    G --> H{Divisão cronológica}
    H --> I[Treino]
    H --> J[Validação]
    H --> K[Teste intocado]
    I --> L[EDA apenas treino]
    I --> M[Walk-forward e Optuna]
    J --> M
    M --> N[Treino final]
    N --> O[Avaliação única no teste]
    K --> O
    O --> P[Modelo, métricas e relatórios]
```

---

## Instalação

Requer Python 3.10 ou superior.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

No Linux ou macOS, ative com `source .venv/bin/activate`.

---

## Execução

Execução padrão (soja, Paraná, 2003 a 2023):

```bash
python main.py
```

Outra UF e cultura:

```bash
python main.py --uf RS --cultura milho --ano-inicio 2003 --ano-fim 2023
```

Teste técnico rápido do pipeline sem depender do INMET (usa clima **sintético**, nunca para conclusões):

```bash
python main.py --modo-clima sintetico_teste --n-trials 6 --n-bootstrap 300
```

O orquestrador imprime o status de cada uma das 6 etapas e termina com código de saída distinto por tipo de erro:

| Código | Significado |
|---|---|
| 0 | Sucesso |
| 1 | Erro inesperado (traceback impresso) |
| 2 | Erro de validação de dados ou parâmetros |
| 3 | Erro de ingestão (rede, fonte indisponível, sem dados locais) |
| 4 | Vazamento de dados detectado pelos testes automáticos |

---

## Exemplos por cultura e estado

Cada execução analisa **um estado e uma cultura**. Para alternar, troque `--uf` e `--cultura`:

```bash
python main.py --uf MT --cultura soja
python main.py --uf RS --cultura trigo
python main.py --uf SP --cultura cana
python main.py --uf GO --cultura milho --ano-inicio 2008 --ano-fim 2023
```

Cana-de-açúcar em Pernambuco, com a janela do clima ajustada para a safra do Nordeste (setembro do ano anterior a agosto do ano da safra) e série a partir de 2008, quando a rede automática do INMET é mais completa:

```bash
python main.py --uf PE --cultura cana --ano-inicio 2008 --ano-fim 2023 --ciclo-mes-inicio 9 --ciclo-mes-fim 8
```

Cada execução sobrescreve `reports/` e `models/`; copie essas pastas antes de rodar outra combinação se quiser guardá-las. O carregamento local filtra os arquivos do BDMEP pela UF e pelo intervalo de anos pedidos, então rodar outra UF não reaproveita estações da anterior; se faltarem arquivos, o modo `auto` baixa o histórico anual do INMET.

---

## Parâmetros principais

| Argumento | Padrão | Descrição |
|---|---|---|
| `--uf` | PR | Sigla da UF |
| `--cultura` | soja | soja, milho, trigo, arroz, feijao ou cana |
| `--ano-inicio`, `--ano-fim` | 2003, 2023 | Janela de safras |
| `--anos-validacao`, `--anos-teste` | 4, 3 | Tamanho dos blocos finais da série |
| `--defasagem-publicacao` | 2 | Anos de atraso assumidos para a PAM estar disponível |
| `--ciclo-mes-inicio`, `--ciclo-mes-fim` | por cultura | Janela mensal do ciclo (soja: outubro do ano anterior a março) |
| `--distancia-maxima-km` | 150 | Distância máxima entre município e estação |
| `--cobertura-minima` | 0.8 | Fração mínima de dias com chuva válida no ciclo |
| `--limiar-quebra` | 0.85 | Fração da média histórica abaixo da qual há quebra |
| `--n-trials` | 25 | Tentativas do Optuna |
| `--alvo` | razao | `razao` (previsão do rendimento relativo à média histórica) ou `absoluto` |
| `--margem-equivalencia` | 0.05 | Margem do teste de equivalência, como fração do erro do melhor modelo |
| `--n-bootstrap` | 1000 | Reamostragens do bootstrap |
| `--modo-clima` | auto | `auto`, `api`, `local`, `historico_zip` ou `sintetico_teste` |
| `--timeout-http`, `--tentativas-http` | 20, 3 | Controle das chamadas HTTP |
| `--forcar-download` | desligado | Ignora o cache bruto e baixa de novo |

Para simular previsão antecipada, antecipe `--ciclo-mes-fim`: o clima usado termina nesse mês e nada posterior entra nas variáveis.

---

## Dados do INMET e fallback automático

O modo `auto` segue esta ordem:

1. Lista as estações automáticas pela API do INMET e baixa o diário das mais próximas dos municípios, com timeout, retentativas com recuo exponencial e **disjuntor**: após 3 falhas consecutivas a API é abandonada, sem insistir em centenas de chamadas.
2. Em caso de falha, lê arquivos locais em `data/raw/inmet_clima/`.
3. Se também não houver dados locais, baixa o **histórico anual oficial do INMET** (`portal.inmet.gov.br/uploads/dadoshistoricos/ANO.zip`), extrai só os arquivos da UF para `data/raw/inmet_clima/bdmep/` e lê os CSVs horários do BDMEP. Cada zip pode ter centenas de MB e fica em cache em `data/raw/inmet_clima/zips/`. Use `--modo-clima historico_zip` para ir direto a essa fonte.
4. Se tudo falhar, o pipeline para com mensagem explicando como fornecer os dados. Ele **não inventa dados** silenciosamente.

Formatos locais aceitos (podem coexistir):

**Esquema simples** (arquivos `clima_diario*.csv` e `estacoes*.csv`, separador vírgula):

```text
clima_diario_2020.csv : codigo_estacao,data,precipitacao_mm,temp_max_c,temp_min_c
estacoes.csv          : codigo_estacao,latitude,longitude
```

**Arquivos históricos do BDMEP/INMET** (`INMET_*.CSV`, dados horários, cabeçalho de 8 linhas): são lidos e agregados para diário (soma de chuva, máxima e mínima de temperatura), com `-9999` tratado como ausente.

O modo `sintetico_teste` existe apenas para validar o código de ponta a ponta. Ele grava os dados em `data/raw/inmet_clima/_sintetico_teste/`, marca `origem_clima = sintetico_apenas_teste` no JSON de métricas e insere um aviso no topo de todos os relatórios.

---

## Regra de pareamento município e estação

A regra é estática, documentada e independente do alvo:

1. O ponto do município é o centroide geométrico da malha municipal do IBGE.
2. Para cada município, as até 5 estações mais próximas (distância de grande círculo) dentro de `distancia_maxima_km` são ordenadas por proximidade e gravadas em `data/interim/municipios_estacoes.parquet`.
3. Em cada município e ano de safra, usa-se a **estação mais próxima cuja cobertura de chuva na janela do ciclo seja de pelo menos `cobertura_minima`**. Se nenhuma atender, o clima daquele município e ano fica ausente (tratado por imputação dentro do pipeline).
4. A estação usada e sua distância são registradas (`codigo_estacao_usada`, `distancia_estacao_km`).
5. **Regra temporal:** só entram dias da janela do ciclo (por exemplo, outubro do ano anterior a março do ano da safra). Dados posteriores ao fim do ciclo são descartados por construção, e uma verificação automática confirma que a data máxima usada nunca ultrapassa o limite.

---

## Como o projeto previne vazamento de dados e falhas de execução

### Vazamento de dados

| Risco | Medida implementada |
|---|---|
| Alvo do futuro prevendo o passado | Todas as variáveis derivadas do rendimento usam deslocamento de `defasagem_publicacao_anos` (padrão 2) sobre uma **grade anual completa** por município, de modo que o deslocamento seja realmente em anos e nunca em linhas. Médias e desvios móveis são calculados sobre a série já deslocada. |
| Estatísticas calculadas no dataset inteiro | As variáveis são causais por linha. Normais climáticas são médias expansivas apenas com anos anteriores. Nenhuma média, mediana ou desvio global é calculado antes da divisão. |
| Prova automática de ausência de vazamento temporal | `verificar_ausencia_de_vazamento` reconstrói todas as variáveis com a base truncada em vários anos de corte e exige resultado idêntico ao da base completa. Qualquer variável que dependa de informação futura interrompe a execução (código 4). Esse teste sozinho não pega uma variável construída com o alvo do mesmo ano. Por isso há um segundo teste, `verificar_sensibilidade_ao_alvo`: altera o rendimento e a área de um ano e exige que nenhuma variável de anos anteriores a (ano + defasagem) mude. Isso detecta lag 0 e defasagem mal configurada. Os casos negativos (variável com o alvo do mesmo ano, defasagem curta demais, dia de clima fora do ciclo) são exercitados em `tests/`. |
| Escalonador, imputador ou modelo ajustados com validação ou teste | Imputação, escalonamento e modelo vivem em `sklearn.Pipeline` e são ajustados dentro de cada dobra, apenas com as linhas de treino daquela dobra. |
| Validação embaralhada | Validação walk-forward: para cada ano de validação, treino somente com anos até esse ano menos a defasagem de publicação. |
| Seleção de modelo ou hiperparâmetros olhando o teste | As funções de seleção e do Optuna recebem apenas treino e validação. O teste só entra na etapa final. |
| Limiar de quebra ajustado com dados | O limiar é um parâmetro fixo, definido antes de qualquer resultado. |
| Espionagem na EDA | A EDA lê somente `treino.parquet`. Validação e teste não são carregados. |
| Treino final contaminado | O treino final usa apenas anos até (primeiro ano de teste menos defasagem), respeitando o atraso real de publicação da PAM. |
| Clima posterior ao ciclo | Janela do ciclo aplicada na agregação; qualquer dia fora da janela que chegue à agregação interrompe a execução, e a verificação confere as datas mínima e máxima realmente alimentadas (antes de reindexar para o calendário). Um teste injeta chuva depois do fim do ciclo e exige que o resultado não mude. |
| Ganho ilusório do Optuna | A busca usa as dobras de validação menos a última; os parâmetros só são adotados se vencerem os padrões no último ano de validação, que a busca nunca viu. Seleção e otimização usam o mesmo critério (MAE). |
| Early stopping embaralhado | `HistGradientBoosting` roda com `early_stopping=False`, pois o padrão automático separaria uma fração aleatória que mistura anos. |
| Reuso silencioso do teste | Cada execução anexa uma linha a `models/registro_avaliacoes_teste.jsonl` com o hash dos dados; o relatório informa quantas consultas anteriores existem. Ajustar decisões olhando o teste anula a garantia, e o programa só consegue avisar, não impedir. |
| Ordem das partições | `verificar_ordem_cronologica` exige treino antes de validação antes de teste. |

### Falhas de execução

| Risco | Medida implementada |
|---|---|
| Colunas ausentes | `validar_colunas` em toda fronteira entre módulos, com mensagem listando o que falta |
| Código IBGE como número | Código de município sempre texto de 7 dígitos, validado por expressão regular; inválidos são descartados |
| Marcadores do SIDRA | `-` é zero verdadeiro e vira 0; `..`, `...` e `X` viram ausente. Rendimento zero com área plantada positiva é perda total e é **mantido** como quebra (não é descartado como se fosse dado ausente) |
| Chuva horária do INMET | O dia só tem chuva se houver pelo menos 20 horas medidas, e temperatura se houver pelo menos 18; as horas UTC são convertidas para o horário local (UTC-3) antes de agrupar por dia |
| Datas inválidas | `to_datetime` com `errors="coerce"` e remoção de nulas |
| Valores fisicamente impossíveis | Chuva fora de 0 a 500 mm e temperaturas fora de faixa viram ausentes; máxima menor que mínima invalida o par |
| Divisão por zero | `divisao_segura` e proteções em métricas (R2 com variância zero, MAPE só com observados positivos, precisão e revocação sem denominador) |
| Rede instável | Sessão com retentativas e recuo, timeouts em toda chamada, cache bruto em disco, uso do cache se o download falhar |
| API do INMET fora do ar | Disjuntor de falhas e fallback automático para dados locais |
| Estação sem dados em um ano | HTTP 404 do INMET é tratado como "sem dados", não como instabilidade |
| Pastas inexistentes | `criar_pastas` cria toda a estrutura de saída automaticamente |
| Parâmetros incoerentes | `Configuracao.validar` checa UF, cultura, meses, janelas e anos mínimos antes de qualquer download |
| Erros opacos | Exceções próprias (`ErroIngestao`, `ErroValidacao`, `ErroVazamento`) com códigos de saída distintos |
| Reprodutibilidade | Semente única para modelos, Optuna e bootstrap; cache bruto versionável |

---

## Metodologia de modelagem e avaliação

**Divisão cronológica** (padrão para 2003 a 2023, com defasagem 2): os primeiros anos sem histórico mínimo são descartados; treino até 2016, validação de 2017 a 2020 (4 anos) e teste de 2021 a 2023. Validação e teste usam o **mesmo protocolo**: para cada ano avaliado, retreina com anos até esse ano menos a defasagem.

**Modelos comparados:** três baselines (média dos três anos publicados mais recentes, último valor publicado e tendência linear por município), regressão Ridge, Random Forest e Gradient Boosting com histograma. A referência de todas as comparações é o baseline de menor erro na validação.

**Comparação estatística:**

- Métrica de decisão: erro absoluto médio fora da amostra nas dobras walk-forward.
- Diferença média do erro absoluto entre modelos, pareada por observação.
- Intervalo de confiança de 95% por **bootstrap que reamostra anos inteiros**: seca e geada atingem todos os municípios no mesmo ano, então as observações de um ano não são independentes. Com poucos anos o intervalo é largo, e isso é intencional. O intervalo por município é mostrado apenas como informação otimista.
- Skill score de MSE (1 menos MSE do modelo sobre MSE do baseline), contagem de anos em que o modelo supera a referência e MAE ponderado pela área colhida.
- Equivalência por **TOST**: um candidato mais simples só substitui o melhor se o intervalo da diferença, com nível ajustado pelo número de comparações, couber inteiro em mais ou menos `--margem-equivalencia` do erro. Intervalo que contém zero não é prova de equivalência.
- Wilcoxon por município aparece só como informação, porque ignora a dependência entre municípios.
- Ablação: o mesmo modelo com e sem as variáveis climáticas, para testar a tese de que o clima agrega informação.
- Comparação do RMSE de validação com o de teste, métricas por disponibilidade de clima e deriva (KS) das variáveis entre treino e teste.

**Otimização:** Optuna com amostrador TPE e semente fixa. O objetivo é o erro absoluto médio, o mesmo critério da seleção, nas dobras de otimização; a confirmação é feita no último ano de validação, fora da busca.

**Avaliação final:** erro absoluto médio, raiz do erro quadratico médio, viés, erro percentual médio, R2, intervalos por bootstrap, métricas por ano, precisão e revocação da detecção de quebra, histograma de resíduos, resíduo contra previsto, resíduos por ano e municípios com maior erro. O desempenho é sempre comparado com a referência, e o alerta de quebra traz PR-AUC e ROC-AUC do ranking de risco (o alerta é uma regra de limiar sobre a regressão, sem probabilidade calibrada nem Brier).

---

## Saídas geradas

| Arquivo | Conteúdo |
|---|---|
| `data/interim/municipios_estacoes.parquet` | Estações candidatas por município, com distância e ordem |
| `data/interim/base_consolidada_temporal.parquet` | Base com todas as variáveis causais |
| `data/processed/{treino,validacao,teste}.parquet` | Partições cronológicas |
| `models/melhor_modelo_safra.joblib` | Pipeline treinado, lista de variáveis e configuração |
| `models/hiperparametros_e_metricas.json` | Hiperparâmetros, métricas de validação e de teste, origem do clima |
| `reports/relatorio_eda.md` | Análise exploratória usando apenas o treino |
| `reports/comparacao_estatistica_modelos.md` | Justificativa estatística da escolha do modelo |
| `reports/relatorio_final_modelo.md` | Avaliação final e análise de resíduos |
| `reports/figures/` | Gráficos em PNG |

### Guia dos gráficos (`reports/figures/`)

| Gráfico | O que responde |
|---|---|
| `01` a `05`, `20` | EDA do treino: rendimento por ano, distribuição, ausentes, correlações com o alvo e entre variáveis climáticas |
| `06` | Qual modelo erra menos na validação walk-forward |
| `08_forest_diferenca_vs_baseline` | A diferença contra a referência ingênua é estatisticamente real? (barra cruzando zero = não) |
| `09_distribuicao_erro_por_modelo` | Como o erro se distribui em cada modelo |
| `15_rmse_por_dobra_walk_forward` | Algum modelo só ganha em um ano específico? |
| `14_curva_de_aprendizado_treino_validacao` | Há sobreajuste? Mais anos de dados ajudariam? |
| `07_convergencia_optuna` | A otimização de hiperparâmetros convergiu? |
| `10`, `11`, `12`, `13`, `19` | Diagnóstico do teste: previsto contra observado, resíduos, resíduos por ano e quantil-quantil |
| `16_fronteira_decisao_quebra_quadrantes` | Fronteira da regra de alerta: acertos, alarmes falsos e quebras não detectadas |
| `17_precisao_revocacao_vs_limiar_alerta` | Como precisão e revocação mudam com o limiar de alerta (escolhido só na validação) |
| `18_fronteira_decisao_2d_ilustrativa` | Fronteira de um classificador simples em duas variáveis climáticas |

O topo de `reports/relatorio_final_modelo.md` traz o **veredito**: o melhor modelo e se ele realmente supera a melhor referência. O mesmo veredito é impresso no fim do `main.py`.

Carregar o modelo salvo:

```python
import joblib
import pandas as pd

pacote = joblib.load("models/melhor_modelo_safra.joblib")
base = pd.read_parquet("data/processed/teste.parquet")
previsao = pacote["pipeline"].predict(base[pacote["colunas_preditoras"]])
```

---

## Testes automatizados

```powershell
python -m pytest tests -q
```

Cobrem: defasagem em anos com lacunas, semântica de t-2 a t-4, invariância a dados futuros, detecção de lag 0 e de defasagem curta, janela climática, conversão UTC para local e horas mínimas no BDMEP, filtro por UF e ano, marcadores do SIDRA, perda total, estação principal, métricas, bootstrap, divisão cronológica, alvo em razão e veredito.

---

## Limitações conhecidas

- O recorte inicial cobre uma UF e uma cultura por execução. Só soja no Paraná tem janela de ciclo plausível; a PAM de milho mistura primeira e segunda safra, o feijão tem três safras e a cana tem ciclo longo. Essas culturas são experimentais.
- A distância à estação não é usada como variável (seria proxy de época, pois há menos estações nos anos iniciais). Mesmo assim, até 150 km a chuva decorrela, o que atenua o efeito climático; cada município usa uma única estação, sem interpolação.
- A estação usada é a principal do município (a utilizável em mais anos), com reserva nos anos em que ela falha; a coluna `estacao_reserva` registra a troca, e a normal climática ainda pode misturar estações.
- `clima_dias_secos_max` trata dia sem medição como interrupção da sequência seca (subestima), e a cobertura mínima de 80% limita o efeito.
- A fonte via API do INMET escolhe estações por proximidade a qualquer município e pode concentrar-se em um aglomerado.
- Sem fenologia mensal, déficit hídrico, ENSO, NDVI, solo ou clima em grade (ERA5-Land, CHIRPS, NASA POWER).
- O notebook de EDA é fino e delega à função do pipeline; a EDA completa está em `reports/relatorio_eda.md`.
- A cobertura de estações automáticas do INMET é irregular antes de 2010; municípios distantes de estações podem ter clima ausente.
- Com defasagem de publicação 2, o modelo é conservador. Use `--defasagem-publicacao 1` para um cenário retrospectivo menos restritivo.
- O clima é agregado por ciclo inteiro. Fases fenológicas (floração, enchimento de grãos) são aproximadas apenas pela chuva dos 60 dias finais.
- Não há dados de solo, irrigação, cultivar ou preço.
- Resultados com clima sintético (`sintetico_teste`) não têm validade científica e servem somente para testar o código.

## Próximos passos

- Rodar a série completa com dados reais do INMET e documentar as métricas obtidas.
- Incluir fases fenológicas por calendário agrícola do Zoneamento Agrícola.
- Classificador probabilístico para o alerta (hoje há varredura de limiar escolhida na validação, mas sem calibração nem Brier).
- Validação cruzada temporal aninhada completa e mais anos de teste.
- Clima em grade para cobrir os buracos do INMET e variáveis de fase fenológica.
- Tratamento de outliers e filtro de área mínima.
- Estender para várias UFs com validação cruzada espacial.

---

## Aviso

Este projeto é analítico e não constitui recomendação de seguro, crédito ou investimento. Respeite os termos de uso das fontes públicas utilizadas.
