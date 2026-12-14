import numpy as np
import optuna
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import ErroValidacao
from src.features_sem_vazamento import COLUNA_ALVO, COLUNAS_HISTORICO, COLUNAS_PREDITORAS

MODELOS_CANDIDATOS = ["ridge", "random_forest", "hist_gradient_boosting"]
BASELINES = {
    "baseline_media_3a": "rendimento_media_3a",
    "baseline_ultimo_valor": "rendimento_lag",
    "baseline_tendencia_linear": "rendimento_tendencia_linear",
}
MODELO_REFERENCIA = "baseline_media_3a"
ORDEM_COMPLEXIDADE = {"ridge": 1, "hist_gradient_boosting": 2, "random_forest": 3}
NIVEL_CONFIANCA = 0.95
COLUNA_BASE_RAZAO = "rendimento_media_3a"


class BaselineColuna(BaseEstimator, RegressorMixin):
    def __init__(self, coluna="rendimento_media_3a"):
        self.coluna = coluna

    def fit(self, X, y):
        valores = np.asarray(y, dtype=float)
        self.mediana_ = float(np.nanmedian(valores)) if np.isfinite(valores).any() else 0.0
        return self

    def predict(self, X):
        valores = np.asarray(X[self.coluna], dtype=float)
        reserva = np.asarray(X[COLUNA_BASE_RAZAO], dtype=float)
        reserva = np.where(np.isfinite(reserva), reserva, self.mediana_)
        return np.where(np.isfinite(valores), valores, reserva)


class ModeloEmRazao(BaseEstimator, RegressorMixin):
    def __init__(self, estimador=None, coluna_base=COLUNA_BASE_RAZAO):
        self.estimador = estimador
        self.coluna_base = coluna_base

    def fit(self, X, y):
        base = np.asarray(X[self.coluna_base], dtype=float)
        alvo = np.asarray(y, dtype=float)
        valido = np.isfinite(base) & (base > 0) & np.isfinite(alvo)
        if not valido.any():
            raise ErroValidacao("Nenhuma linha com media historica positiva para treinar o alvo em razao.")
        self.estimador_ = clone(self.estimador)
        self.estimador_.fit(X.loc[X.index[valido]], alvo[valido] / base[valido])
        return self

    def predict(self, X):
        base = np.asarray(X[self.coluna_base], dtype=float)
        razao = np.asarray(self.estimador_.predict(X), dtype=float)
        previsto = razao * base
        return np.where(np.isfinite(base) & (base > 0), previsto, np.where(np.isfinite(base), base, 0.0))


def construir_pipeline(nome, parametros=None, semente=42, alvo="razao"):
    parametros = dict(parametros or {})
    if nome in BASELINES:
        return Pipeline([("modelo", BaselineColuna(BASELINES[nome]))])
    imputador = SimpleImputer(strategy="median", keep_empty_features=True)
    if nome == "ridge":
        configuracao = {"alpha": 1.0}
        configuracao.update(parametros)
        interno = Pipeline(
            [("imputador", imputador), ("escalonador", StandardScaler()), ("modelo", Ridge(**configuracao))]
        )
    elif nome == "random_forest":
        configuracao = {"n_estimators": 300, "min_samples_leaf": 5, "max_features": 0.6}
        configuracao.update(parametros)
        interno = Pipeline(
            [
                ("imputador", imputador),
                ("modelo", RandomForestRegressor(random_state=semente, n_jobs=-1, **configuracao)),
            ]
        )
    elif nome == "hist_gradient_boosting":
        configuracao = {"learning_rate": 0.05, "max_iter": 300, "max_depth": 4, "min_samples_leaf": 30}
        configuracao.update(parametros)
        interno = Pipeline(
            [
                (
                    "modelo",
                    HistGradientBoostingRegressor(random_state=semente, early_stopping=False, **configuracao),
                )
            ]
        )
    else:
        raise ErroValidacao(f"Modelo desconhecido: {nome}")
    if alvo == "razao":
        return ModeloEmRazao(estimador=interno)
    return interno


def calcular_metricas_regressao(observado, previsto, pesos=None):
    y = np.asarray(observado, dtype=float)
    p = np.asarray(previsto, dtype=float)
    w = np.asarray(pesos, dtype=float) if pesos is not None else np.ones_like(y)
    mascara = np.isfinite(y) & np.isfinite(p)
    y = y[mascara]
    p = p[mascara]
    w = w[mascara]
    if y.size == 0:
        return {
            "mae_kgha": np.nan,
            "mae_ponderado_area_kgha": np.nan,
            "rmse_kgha": np.nan,
            "vies_kgha": np.nan,
            "mape_pct": np.nan,
            "r2": np.nan,
            "n_observacoes": 0,
        }
    erro = p - y
    positivos = y > 0
    soma_quadrados_total = float(np.sum((y - y.mean()) ** 2))
    soma_quadrados_residual = float(np.sum(erro**2))
    pesos_validos = np.isfinite(w) & (w > 0)
    mae_ponderado = (
        float(np.sum(np.abs(erro[pesos_validos]) * w[pesos_validos]) / np.sum(w[pesos_validos]))
        if pesos is not None and pesos_validos.any()
        else np.nan
    )
    return {
        "mae_kgha": float(np.mean(np.abs(erro))),
        "mae_ponderado_area_kgha": mae_ponderado,
        "rmse_kgha": float(np.sqrt(np.mean(erro**2))),
        "vies_kgha": float(np.mean(erro)),
        "mape_pct": float(np.mean(np.abs(erro[positivos]) / y[positivos]) * 100.0) if positivos.any() else np.nan,
        "r2": 1.0 - soma_quadrados_residual / soma_quadrados_total if soma_quadrados_total > 0 else np.nan,
        "n_observacoes": int(y.size),
    }


def gerar_dobras_walk_forward(dados_desenvolvimento, anos_validacao, defasagem):
    for ano in anos_validacao:
        indices_validacao = dados_desenvolvimento.index[dados_desenvolvimento["ano"] == ano]
        indices_treino = dados_desenvolvimento.index[dados_desenvolvimento["ano"] <= ano - defasagem]
        if len(indices_treino) == 0 or len(indices_validacao) == 0:
            raise ErroValidacao(f"Dobra do ano {ano} sem dados de treino ou de validacao.")
        yield int(ano), indices_treino, indices_validacao


def prever_com_retreino_anual(dados, anos_alvo, nome, parametros, config, colunas=None):
    colunas = list(colunas or COLUNAS_PREDITORAS)
    blocos = []
    for ano, indices_treino, indices_alvo in gerar_dobras_walk_forward(dados, anos_alvo, config.defasagem_publicacao_anos):
        modelo = construir_pipeline(nome, parametros, config.semente, config.alvo_modelagem)
        modelo.fit(dados.loc[indices_treino, colunas], dados.loc[indices_treino, COLUNA_ALVO])
        bloco = dados.loc[
            indices_alvo, ["codigo_municipio", "ano", COLUNA_ALVO, "area_colhida_ha", "clima_ausente"]
        ].copy()
        bloco["previsto"] = modelo.predict(dados.loc[indices_alvo, colunas])
        bloco["referencia"] = dados.loc[indices_alvo, "rendimento_media_3a"].to_numpy()
        bloco["modelo"] = nome
        bloco["n_treino"] = len(indices_treino)
        blocos.append(bloco)
    resultado = pd.concat(blocos, ignore_index=True).rename(columns={COLUNA_ALVO: "observado"})
    resultado["erro_absoluto"] = (resultado["previsto"] - resultado["observado"]).abs()
    resultado["erro_quadratico"] = (resultado["previsto"] - resultado["observado"]) ** 2
    return resultado


def avaliar_modelos_walk_forward(dados_desenvolvimento, nomes_modelos, anos_validacao, config, parametros_por_modelo=None):
    parametros_por_modelo = parametros_por_modelo or {}
    previsoes = [
        prever_com_retreino_anual(
            dados_desenvolvimento, anos_validacao, nome, parametros_por_modelo.get(nome), config
        )
        for nome in nomes_modelos
    ]
    return pd.concat(previsoes, ignore_index=True)


def resumir_metricas_por_modelo(previsoes):
    linhas = []
    for nome, grupo in previsoes.groupby("modelo", sort=False):
        metricas = calcular_metricas_regressao(grupo["observado"], grupo["previsto"], grupo["area_colhida_ha"])
        metricas["modelo"] = nome
        por_ano = [
            calcular_metricas_regressao(sub["observado"], sub["previsto"])["rmse_kgha"]
            for _, sub in grupo.groupby("ano")
        ]
        metricas["rmse_medio_por_dobra_kgha"] = float(np.nanmean(por_ano))
        linhas.append(metricas)
    tabela = pd.DataFrame(linhas)
    colunas = [
        "modelo",
        "mae_kgha",
        "mae_ponderado_area_kgha",
        "rmse_kgha",
        "rmse_medio_por_dobra_kgha",
        "vies_kgha",
        "mape_pct",
        "r2",
        "n_observacoes",
    ]
    return tabela[colunas].sort_values("mae_kgha").reset_index(drop=True)


def bootstrap_por_cluster(valores, clusters, n_bootstrap, semente, nivel=NIVEL_CONFIANCA):
    quadro = pd.DataFrame({"valor": np.asarray(valores, dtype=float), "cluster": np.asarray(clusters)})
    quadro = quadro.dropna(subset=["valor"])
    agregado = quadro.groupby("cluster")["valor"].agg(["sum", "count"])
    somas = agregado["sum"].to_numpy()
    contagens = agregado["count"].to_numpy()
    if len(agregado) < 2:
        media = float(quadro["valor"].mean()) if len(quadro) else np.nan
        return media, np.nan, np.nan
    gerador = np.random.default_rng(semente)
    sorteio = gerador.integers(0, len(agregado), size=(n_bootstrap, len(agregado)))
    medias = somas[sorteio].sum(axis=1) / contagens[sorteio].sum(axis=1)
    alfa = (1.0 - nivel) / 2.0
    return float(somas.sum() / contagens.sum()), float(np.quantile(medias, alfa)), float(np.quantile(medias, 1.0 - alfa))


def skill_score_mse(erro_quadratico_modelo, erro_quadratico_referencia):
    denominador = float(np.mean(erro_quadratico_referencia))
    if not np.isfinite(denominador) or denominador <= 0:
        return np.nan
    return float(1.0 - np.mean(erro_quadratico_modelo) / denominador)


def comparar_com_referencia(previsoes, modelo_referencia, config, nivel=NIVEL_CONFIANCA):
    referencia = previsoes[previsoes["modelo"] == modelo_referencia].set_index(["codigo_municipio", "ano"])
    linhas = []
    for nome in previsoes["modelo"].unique():
        if nome == modelo_referencia:
            continue
        alvo = previsoes[previsoes["modelo"] == nome].set_index(["codigo_municipio", "ano"])
        comum = alvo.index.intersection(referencia.index)
        diferenca = (alvo.loc[comum, "erro_absoluto"] - referencia.loc[comum, "erro_absoluto"]).rename("d")
        diferenca = diferenca.reset_index()
        media, inferior, superior = bootstrap_por_cluster(
            diferenca["d"], diferenca["ano"], config.n_bootstrap, config.semente, nivel
        )
        _, inferior_mun, superior_mun = bootstrap_por_cluster(
            diferenca["d"], diferenca["codigo_municipio"], config.n_bootstrap, config.semente, nivel
        )
        por_municipio = diferenca.groupby("codigo_municipio")["d"].mean().to_numpy()
        if len(por_municipio) >= 10 and np.any(por_municipio != 0):
            valor_p = float(stats.wilcoxon(por_municipio, zero_method="wilcox").pvalue)
        else:
            valor_p = np.nan
        diferenca_por_ano = diferenca.groupby("ano")["d"].mean()
        linhas.append(
            {
                "modelo": nome,
                "referencia": modelo_referencia,
                "diferenca_media_erro_abs_kgha": media,
                "ic95_inferior": inferior,
                "ic95_superior": superior,
                "ic_por_municipio_inferior": inferior_mun,
                "ic_por_municipio_superior": superior_mun,
                "anos_em_que_supera": int((diferenca_por_ano < 0).sum()),
                "n_anos": int(len(diferenca_por_ano)),
                "skill_score_mse": skill_score_mse(
                    alvo.loc[comum, "erro_quadratico"], referencia.loc[comum, "erro_quadratico"]
                ),
                "p_wilcoxon_informativo": valor_p,
                "n_pares": int(len(diferenca)),
                "n_municipios": int(diferenca["codigo_municipio"].nunique()),
            }
        )
    return pd.DataFrame(linhas)


def escolher_referencia(metricas):
    baselines = metricas[metricas["modelo"].isin(BASELINES)]
    if baselines.empty:
        return MODELO_REFERENCIA
    return str(baselines.sort_values("mae_kgha").iloc[0]["modelo"])


def escolher_modelo(metricas, previsoes, config):
    candidatos = metricas[metricas["modelo"].isin(MODELOS_CANDIDATOS)]
    if candidatos.empty:
        raise ErroValidacao("Nenhum modelo candidato avaliado.")
    melhor_linha = candidatos.sort_values("mae_kgha").iloc[0]
    melhor = str(melhor_linha["modelo"])
    margem = config.margem_equivalencia * float(melhor_linha["mae_kgha"])
    previsoes_candidatos = previsoes[previsoes["modelo"].isin(MODELOS_CANDIDATOS)]
    n_comparacoes = max(len(candidatos) - 1, 1)
    nivel_tost = 1.0 - 2.0 * (0.05 / n_comparacoes)
    comparacao = comparar_com_referencia(previsoes_candidatos, melhor, config)
    comparacao_tost = comparar_com_referencia(previsoes_candidatos, melhor, config, nivel_tost)
    comparacao["ic_tost_inferior"] = comparacao_tost["ic95_inferior"].to_numpy()
    comparacao["ic_tost_superior"] = comparacao_tost["ic95_superior"].to_numpy()
    comparacao["margem_equivalencia_kgha"] = margem
    comparacao["equivalente_tost"] = (
        (comparacao["ic_tost_inferior"] >= -margem) & (comparacao["ic_tost_superior"] <= margem)
    )
    equivalentes = [melhor] + [str(n) for n in comparacao.loc[comparacao["equivalente_tost"], "modelo"]]
    escolhido = min(equivalentes, key=lambda nome: ORDEM_COMPLEXIDADE[nome])
    if escolhido == melhor:
        justificativa = (
            f"'{melhor}' obteve o menor erro absoluto medio fora da amostra e nenhum candidato mais simples "
            f"foi comprovadamente equivalente a ele (margem de {config.margem_equivalencia:.0%} do erro)."
        )
    else:
        justificativa = (
            f"'{melhor}' teve o menor erro absoluto medio, porem '{escolhido}' e mais simples e o intervalo "
            f"da diferenca (bootstrap por ano, nivel {nivel_tost:.1%}, ajustado para {n_comparacoes} comparacao(oes)) "
            f"cabe inteiro na margem de equivalencia de mais ou menos {margem:.1f} kg/ha "
            f"({config.margem_equivalencia:.0%} do erro). Pelo criterio de parcimonia, '{escolhido}' foi escolhido."
        )
    return escolhido, melhor, comparacao, justificativa


def sugerir_parametros(tentativa, nome):
    if nome == "ridge":
        return {"alpha": tentativa.suggest_float("alpha", 1e-3, 1e3, log=True)}
    if nome == "random_forest":
        return {
            "n_estimators": tentativa.suggest_int("n_estimators", 100, 400, step=50),
            "max_depth": tentativa.suggest_int("max_depth", 3, 20),
            "min_samples_leaf": tentativa.suggest_int("min_samples_leaf", 1, 30),
            "max_features": tentativa.suggest_float("max_features", 0.3, 1.0),
        }
    if nome == "hist_gradient_boosting":
        return {
            "learning_rate": tentativa.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_iter": tentativa.suggest_int("max_iter", 100, 500, step=50),
            "max_depth": tentativa.suggest_int("max_depth", 2, 8),
            "min_samples_leaf": tentativa.suggest_int("min_samples_leaf", 10, 100),
            "l2_regularization": tentativa.suggest_float("l2_regularization", 1e-3, 10.0, log=True),
        }
    raise ErroValidacao(f"Sem espaco de busca definido para {nome}")


def mae_medio_walk_forward(nome, parametros, dados, anos, config):
    previsoes = prever_com_retreino_anual(dados, anos, nome, parametros, config)
    return float(np.mean([grupo["erro_absoluto"].mean() for _, grupo in previsoes.groupby("ano")]))


def dividir_anos_para_otimizacao(anos_validacao):
    anos = list(anos_validacao)
    if len(anos) >= 3:
        return anos[:-1], anos[-1]
    return anos, None


def otimizar_hiperparametros(nome, dados_desenvolvimento, anos_validacao, config):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    anos_otimizacao, ano_confirmacao = dividir_anos_para_otimizacao(anos_validacao)
    mae_padrao = mae_medio_walk_forward(nome, {}, dados_desenvolvimento, anos_otimizacao, config)

    def objetivo(tentativa):
        parametros = sugerir_parametros(tentativa, nome)
        return mae_medio_walk_forward(nome, parametros, dados_desenvolvimento, anos_otimizacao, config)

    estudo = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=config.semente))
    estudo.optimize(objetivo, n_trials=config.n_trials, catch=(ValueError,), show_progress_bar=False)
    concluidas = [t for t in estudo.trials if t.value is not None]
    resumo = {
        "anos_otimizacao": anos_otimizacao,
        "ano_confirmacao": ano_confirmacao,
        "mae_otimizacao_padrao": mae_padrao,
        "mae_otimizacao_otimizado": mae_padrao,
        "mae_confirmacao_padrao": np.nan,
        "mae_confirmacao_otimizado": np.nan,
        "confirmado_fora_da_busca": ano_confirmacao is not None,
    }
    if not concluidas:
        return {}, resumo, False, pd.DataFrame()
    melhor_valor = float(estudo.best_value)
    resumo["mae_otimizacao_otimizado"] = melhor_valor
    parametros_candidatos = dict(estudo.best_params)
    if ano_confirmacao is not None:
        resumo["mae_confirmacao_padrao"] = mae_medio_walk_forward(
            nome, {}, dados_desenvolvimento, [ano_confirmacao], config
        )
        resumo["mae_confirmacao_otimizado"] = mae_medio_walk_forward(
            nome, parametros_candidatos, dados_desenvolvimento, [ano_confirmacao], config
        )
        usar_otimizado = resumo["mae_confirmacao_otimizado"] < resumo["mae_confirmacao_padrao"]
    else:
        usar_otimizado = melhor_valor < mae_padrao
    parametros_finais = parametros_candidatos if usar_otimizado else {}
    tabela = estudo.trials_dataframe()
    tentativas = tabela[["number", "value"] + [c for c in tabela.columns if c.startswith("params_")]]
    return parametros_finais, resumo, usar_otimizado, tentativas.sort_values("value").reset_index(drop=True)


def calcular_curva_de_aprendizado(nome, parametros, dados_desenvolvimento, anos_validacao, config, minimo_anos=3):
    dobras = list(gerar_dobras_walk_forward(dados_desenvolvimento, anos_validacao, config.defasagem_publicacao_anos))
    disponiveis_por_dobra = {
        ano: sorted(int(a) for a in dados_desenvolvimento.loc[indices_treino, "ano"].unique())
        for ano, indices_treino, _ in dobras
    }
    maximo_comum = min(len(anos) for anos in disponiveis_por_dobra.values())
    colunas_vazias = ["n_anos_treino", "rmse_treino_in_sample", "rmse_validacao", "desvio_validacao", "n_dobras"]
    if maximo_comum < minimo_anos:
        return pd.DataFrame(columns=colunas_vazias)
    registros = []
    for ano, _, indices_validacao in dobras:
        validacao = dados_desenvolvimento.loc[indices_validacao]
        for quantidade in range(minimo_anos, maximo_comum + 1):
            anos_usados = disponiveis_por_dobra[ano][-quantidade:]
            treino = dados_desenvolvimento[dados_desenvolvimento["ano"].isin(anos_usados)]
            modelo = construir_pipeline(nome, parametros, config.semente, config.alvo_modelagem)
            modelo.fit(treino[COLUNAS_PREDITORAS], treino[COLUNA_ALVO])
            rmse_treino = calcular_metricas_regressao(
                treino[COLUNA_ALVO], modelo.predict(treino[COLUNAS_PREDITORAS])
            )["rmse_kgha"]
            rmse_validacao = calcular_metricas_regressao(
                validacao[COLUNA_ALVO], modelo.predict(validacao[COLUNAS_PREDITORAS])
            )["rmse_kgha"]
            registros.append(
                {
                    "n_anos_treino": quantidade,
                    "dobra": ano,
                    "rmse_treino_in_sample": rmse_treino,
                    "rmse_validacao": rmse_validacao,
                }
            )
    quadro = pd.DataFrame(registros)
    agregado = quadro.groupby("n_anos_treino").agg(
        rmse_treino_in_sample=("rmse_treino_in_sample", "mean"),
        rmse_validacao=("rmse_validacao", "mean"),
        desvio_validacao=("rmse_validacao", "std"),
        n_dobras=("dobra", "nunique"),
    )
    return agregado.reset_index()


def calcular_rmse_baseline_nas_dobras(nome_baseline, dados_desenvolvimento, anos_validacao, config):
    previsoes = prever_com_retreino_anual(dados_desenvolvimento, anos_validacao, nome_baseline, None, config)
    return float(np.mean([np.sqrt(g["erro_quadratico"].mean()) for _, g in previsoes.groupby("ano")]))


def executar_ablacao_clima(dados_desenvolvimento, nome, parametros, anos_validacao, config):
    sem_clima = prever_com_retreino_anual(
        dados_desenvolvimento, anos_validacao, nome, parametros, config, COLUNAS_HISTORICO
    )
    sem_clima["modelo"] = f"{nome}_somente_historico"
    com_clima = prever_com_retreino_anual(dados_desenvolvimento, anos_validacao, nome, parametros, config)
    com_clima["modelo"] = f"{nome}_historico_mais_clima"
    juntas = pd.concat([sem_clima, com_clima], ignore_index=True)
    metricas = resumir_metricas_por_modelo(juntas)
    comparacao = comparar_com_referencia(juntas, f"{nome}_somente_historico", config)
    return {"metricas": metricas, "comparacao": comparacao}


def executar_selecao_e_otimizacao(treino, validacao, config):
    desenvolvimento = pd.concat([treino, validacao], ignore_index=True)
    anos_validacao = sorted(int(a) for a in validacao["ano"].unique())
    nomes = list(BASELINES) + MODELOS_CANDIDATOS
    previsoes = avaliar_modelos_walk_forward(desenvolvimento, nomes, anos_validacao, config)
    metricas = resumir_metricas_por_modelo(previsoes)
    referencia = escolher_referencia(metricas)
    escolhido, melhor_mae, comparacao_entre_candidatos, justificativa = escolher_modelo(metricas, previsoes, config)
    previsoes_comparaveis = previsoes[previsoes["modelo"].isin([referencia] + MODELOS_CANDIDATOS)]
    comparacao_com_baseline = comparar_com_referencia(previsoes_comparaveis, referencia, config)
    parametros, resumo_otimizacao, usou_otimizado, tentativas = otimizar_hiperparametros(
        escolhido, desenvolvimento, anos_validacao, config
    )
    parametros_curva = parametros if usou_otimizado else {}
    curva = calcular_curva_de_aprendizado(escolhido, parametros_curva, desenvolvimento, anos_validacao, config)
    if not curva.empty:
        curva["rmse_baseline_validacao"] = calcular_rmse_baseline_nas_dobras(
            referencia, desenvolvimento, anos_validacao, config
        )
    previsoes_escolhido_final = prever_com_retreino_anual(desenvolvimento, anos_validacao, escolhido, parametros, config)
    ablacao = executar_ablacao_clima(desenvolvimento, escolhido, parametros_curva, anos_validacao, config)
    return {
        "curva_aprendizado": curva,
        "modelo_escolhido": escolhido,
        "modelo_menor_mae": melhor_mae,
        "modelo_referencia": referencia,
        "justificativa": justificativa,
        "metricas_walk_forward": metricas,
        "comparacao_com_baseline": comparacao_com_baseline,
        "comparacao_entre_candidatos": comparacao_entre_candidatos,
        "previsoes_walk_forward": previsoes,
        "previsoes_escolhido_parametros_finais": previsoes_escolhido_final,
        "parametros_otimizados": parametros,
        "resumo_otimizacao": resumo_otimizacao,
        "usou_parametros_otimizados": usou_otimizado,
        "tentativas_optuna": tentativas,
        "ablacao_clima": ablacao,
        "anos_validacao": anos_validacao,
    }
