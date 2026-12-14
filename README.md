# Radar de Quebra de Safra por Clima

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Status](https://img.shields.io/badge/status-recorte%20inicial-orange)
![Validação](https://img.shields.io/badge/valida%C3%A7%C3%A3o-walk--forward-success)
![Dados](https://img.shields.io/badge/dados-p%C3%BAblicos%20IBGE%20%2B%20INMET-informational)

Pipeline reprodutível de machine learning que estima o **rendimento agrícola municipal** (kg/ha) a partir de variáveis climáticas do ciclo da safra e do histórico do próprio município, e sinaliza **risco de quebra de safra**. O projeto foi desenhado com postura conservadora contra vazamento de dados (*data leakage*) e contra falhas de execução.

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
| Alvo derivado | Quebra de safra: rendimento abaixo de 85% da média dos três anos anteriores disponíveis (limiar configurável) |
| Variáveis | Defasagens do próprio rendimento, área, coordenadas, clima do ciclo e anomalias climáticas |
| Validação | Walk-forward cronológico, sem embaralhamento |
| Seleção de modelo | Erro absoluto médio fora da amostra, bootstrap por município e teste de Wilcoxon pareado |
| Otimização | Optuna (TPE) respeitando o corte temporal |
| Teste final | Últimos anos da série, avaliados uma única vez |

---

## Fontes de dados

Somente três fontes públicas são usadas:

1. **PAM/IBGE via SIDRA** (`apisidra.ibge.gov.br`), tabela 5457: rendimento médio, área colhida e área plantada por município e ano.
2. **IBGE Localidades e Malhas** (`servicodados.ibge.gov.br`): código de município com 7 dígitos, UF e centroide calculado a partir da malha municipal.
3. **INMET**: consulta programática (`apitempo.inmet.gov.br`) com timeout, retentativas e disjuntor de falhas, com **fallback automático para arquivos locais**.

---

## Arquitetura do projeto

```text
risco-climatico-safra-ml/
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
│   ├── features_sem_vazamento.py    variáveis causais, divisão cronológica, teste anti-vazamento
│   ├── selecao_e_optuna.py          comparação estatística e otimização
│   ├── treino_e_avaliacao.py        treino final, teste único, residuos, persistência
│   └── relatorios_e_graficos.py     gráficos e relatórios em Markdown
├── models/
│   ├── melhor_modelo_safra.joblib
│   └── hiperparametros_e_metricas.json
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

Cada execução sobrescreve `reports/` e `models/`; copie essas pastas antes de rodar outra combinação se quiser guardá-las. Trocar de estado baixa os arquivos do INMET da nova UF.

---

## Parâmetros principais

| Argumento | Padrão | Descrição |
|---|---|---|
| `--uf` | PR | Sigla da UF |
| `--cultura` | soja | soja, milho, trigo, arroz, feijao ou cana |
| `--ano-inicio`, `--ano-fim` | 2003, 2023 | Janela de safras |
| `--anos-validacao`, `--anos-teste` | 3, 3 | Tamanho dos blocos finais da série |
| `--defasagem-publicacao` | 2 | Anos de atraso assumidos para a PAM estar disponível |
| `--ciclo-mes-inicio`, `--ciclo-mes-fim` | por cultura | Janela mensal do ciclo (soja: outubro do ano anterior a março) |
| `--distancia-maxima-km` | 150 | Distância máxima entre município e estação |
| `--cobertura-minima` | 0.8 | Fração mínima de dias com chuva válida no ciclo |
| `--limiar-quebra` | 0.85 | Fração da média histórica abaixo da qual há quebra |
| `--n-trials` | 25 | Tentativas do Optuna |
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
| Prova automática de ausência de vazamento temporal | `verificar_ausencia_de_vazamento` reconstrói todas as variáveis com a base truncada em vários anos de corte e exige resultado idêntico ao da base completa. Qualquer variável que dependa de informação futura interrompe a execução (código 4). Foi testado também o caso negativo, injetando uma variável com valor futuro, que é detectada. |
| Escalonador, imputador ou modelo ajustados com validação ou teste | Imputação, escalonamento e modelo vivem em `sklearn.Pipeline` e são ajustados dentro de cada dobra, apenas com as linhas de treino daquela dobra. |
| Validação embaralhada | Validação walk-forward: para cada ano de validação, treino somente com anos até esse ano menos a defasagem de publicação. |
| Seleção de modelo ou hiperparâmetros olhando o teste | As funções de seleção e do Optuna recebem apenas treino e validação. O teste só entra na etapa final. |
| Limiar de quebra ajustado com dados | O limiar é um parâmetro fixo, definido antes de qualquer resultado. |
| Espionagem na EDA | A EDA lê somente `treino.parquet`. Validação e teste não são carregados. |
| Treino final contaminado | O treino final usa apenas anos até (primeiro ano de teste menos defasagem), respeitando o atraso real de publicação da PAM. |
| Clima posterior ao ciclo | Janela mensal do ciclo aplicada na agregação, mais verificação automática da data máxima utilizada. |
| Ganho ilusório do Optuna | Os parâmetros otimizados só são adotados se superarem os padrões nas mesmas dobras; caso contrário, mantêm-se os padrões. |
| Ordem das partições | `verificar_ordem_cronologica` exige treino antes de validação antes de teste. |

### Falhas de execução

| Risco | Medida implementada |
|---|---|
| Colunas ausentes | `validar_colunas` em toda fronteira entre módulos, com mensagem listando o que falta |
| Código IBGE como número | Código de município sempre texto de 7 dígitos, validado por expressão regular; inválidos são descartados |
| Marcadores do SIDRA (`-`, `..`, `...`, `X`) | Convertidos em ausente, com conversão numérica segura |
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

**Divisão cronológica** (padrão para 2003 a 2023, com defasagem 2): os primeiros anos sem histórico mínimo são descartados; treino até 2017, validação de 2018 a 2020 e teste de 2021 a 2023.

**Modelos comparados:** referência ingênua (média dos três anos anteriores), regressão Ridge, Random Forest e Gradient Boosting com histograma.

**Comparação estatística:**

- Métrica de decisão: erro absoluto médio fora da amostra nas dobras walk-forward.
- Diferença média do erro absoluto entre modelos, pareada por observação.
- Intervalo de confiança de 95% por **bootstrap por município** (reamostra municípios inteiros, respeitando a correlação entre anos).
- Teste de Wilcoxon pareado sobre a diferença média por município.
- Regra de parcimônia: se um candidato mais simples for estatisticamente equivalente ao melhor, ele é preferido.

**Otimização:** Optuna com amostrador TPE e semente fixa. O objetivo é a raiz do erro quadratico médio médio nas dobras walk-forward.

**Avaliação final:** erro absoluto médio, raiz do erro quadratico médio, viés, erro percentual médio, R2, intervalos por bootstrap, métricas por ano, precisão e revocação da detecção de quebra, histograma de resíduos, resíduo contra previsto, resíduos por ano e municípios com maior erro. O desempenho é sempre comparado com a referência ingênua.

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

O topo de `reports/relatorio_final_modelo.md` traz o **veredito**: o melhor modelo e se ele realmente supera a média dos três anos anteriores. O mesmo veredito é impresso no fim do `main.py`.

Carregar o modelo salvo:

```python
import joblib
import pandas as pd

pacote = joblib.load("models/melhor_modelo_safra.joblib")
base = pd.read_parquet("data/processed/teste.parquet")
previsao = pacote["pipeline"].predict(base[pacote["colunas_preditoras"]])
```

---

## Limitações conhecidas

- O recorte inicial cobre uma UF e uma cultura por execução. A PAM de milho agrega primeira e segunda safra.
- A cobertura de estações automáticas do INMET é irregular antes de 2010; municípios distantes de estações podem ter clima ausente.
- Com defasagem de publicação 2, o modelo é conservador. Use `--defasagem-publicacao 1` para um cenário retrospectivo menos restritivo.
- O clima é agregado por ciclo inteiro. Fases fenológicas (floração, enchimento de grãos) são aproximadas apenas pela chuva dos 60 dias finais.
- Não há dados de solo, irrigação, cultivar ou preço.
- Resultados com clima sintético (`sintetico_teste`) não têm validade científica e servem somente para testar o código.

## Próximos passos

- Rodar a série completa com dados reais do INMET e documentar as métricas obtidas.
- Incluir fases fenológicas por calendário agrícola do Zoneamento Agrícola.
- Calibrar o alerta de quebra por limiar de probabilidade escolhido apenas na validação.
- Estender para várias UFs com validação cruzada espacial.

---

## Aviso

Este projeto é analítico e não constitui recomendação de seguro, crédito ou investimento. Respeite os termos de uso das fontes públicas utilizadas.
