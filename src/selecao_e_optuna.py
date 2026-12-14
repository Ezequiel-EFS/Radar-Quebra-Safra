import numpy as np
import optuna
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import ErroValidacao
from src.features_sem_vazamento import COLUNA_ALVO, COLUNAS_PREDITORAS

MODELOS_CANDIDATOS = ["ridge", "random_forest", "hist_gradient_boosting"]
MODELO_REFERENCIA = "baseline_media_3a"
ORDEM_COMPLEXIDADE = {"ridge": 1, "hist_gradient_boosting": 2, "random_forest": 3}
NIVEL_CONFIANCA = 0.95


class BaselineMedia3Anos(BaseEstimator, RegressorMixin):
    def __init__(self, coluna="rendimento_media_3a"):
        self.coluna = coluna

    def fit(self, X, y):
        valores = np.asarray(y, dtype=float)
        self.mediana_ = float(np.nanmedian(valores)) if np.isfinite(valores).any() else 0.0
        return self

    def predict(self, X):
        valores = np.asarray(X[self.coluna], dtype=float)
        return np.where(np.isfinite(valores), valores, self.mediana_)


def construir_pipeline(nome, parametros=None, semente=42):
    parametros = dict(parametros or {})
    if nome == MODELO_REFERENCIA:
        return Pipeline([("modelo", BaselineMedia3Anos())])
    imputador = SimpleImputer(strategy="median", keep_empty_features=True)
    if nome == "ridge":
        configuracao = {"alpha": 1.0}
        configuracao.update(parametros)
        return Pipeline(
            [("imputador", imputador), ("escalonador", StandardScaler()), ("modelo", Ridge(**configuracao))]
        )
    if nome == "random_forest":
        configuracao = {"n_estimators": 300, "min_samples_leaf": 5, "max_features": 0.6}
        configuracao.update(parametros)
        return Pipeline(
            [
                ("imputador", imputador),
                ("modelo", RandomForestRegressor(random_state=semente, n_jobs=-1, **configuracao)),
            ]
        )
    if nome == "hist_gradient_boosting":
        configuracao = {"learning_rate": 0.05, "max_iter": 300, "max_depth": 4, "min_samples_leaf": 30}
        configuracao.update(parametros)
        return Pipeline([("modelo", HistGradientBoostingRegressor(random_state=semente, **configuracao))])
    raise ErroValidacao(f"Modelo desconhecido: {nome}")


def calcular_metricas_regressao(observado, previsto):
    y = np.asarray(observado, dtype=float)
    p = np.asarray(previsto, dtype=float)
    mascara = np.isfinite(y) & np.isfinite(p)
    y = y[mascara]
    p = p[mascara]
    if y.size == 0:
        return {
            "mae_kgha": np.nan,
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
    return {
        "mae_kgha": float(np.mean(np.abs(erro))),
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


def avaliar_modelos_walk_forward(dados_desenvolvimento, nomes_modelos, anos_validacao, config, parametros_por_modelo=None):
    parametros_por_modelo = parametros_por_modelo or {}
    previsoes = []
    for nome in nomes_modelos:
        for ano, indices_treino, indices_validacao in gerar_dobras_walk_forward(
            dados_desenvolvimento, anos_validacao, config.defasagem_publicacao_anos
        ):
            modelo = construir_pipeline(nome, parametros_por_modelo.get(nome), config.semente)
            modelo.fit(
                dados_desenvolvimento.loc[indices_treino, COLUNAS_PREDITORAS],
                dados_desenvolvimento.loc[indices_treino, COLUNA_ALVO],
            )
            bloco = dados_desenvolvimento.loc[indices_validacao, ["codigo_municipio", "ano", COLUNA_ALVO]].copy()
            bloco["previsto"] = modelo.predict(dados_desenvolvimento.loc[indices_validacao, COLUNAS_PREDITORAS])
            bloco["referencia"] = dados_desenvolvimento.loc[indices_validacao, "rendimento_media_3a"].to_numpy()
            bloco["modelo"] = nome
            bloco["n_treino"] = len(indices_treino)
            previsoes.append(bloco)
    resultado = pd.concat(previsoes, ignore_index=True).rename(columns={COLUNA_ALVO: "observado"})
    resultado["erro_absoluto"] = (resultado["previsto"] - resultado["observado"]).abs()
    resultado["erro_quadratico"] = (resultado["previsto"] - resultado["observado"]) ** 2
    return resultado


def resumir_metricas_por_modelo(previsoes):
    linhas = []
    for nome, grupo in previsoes.groupby("modelo", sort=False):
        metricas = calcular_metricas_regressao(grupo["observado"], grupo["previsto"])
        metricas["modelo"] = nome
        por_ano = [
            calcular_metricas_regressao(sub["observado"], sub["previsto"])["rmse_kgha"]
            for _, sub in grupo.groupby("ano")
        ]
        metricas["rmse_medio_por_dobra_kgha"] = float(np.nanmean(por_ano))
        linhas.append(metricas)
    tabela = pd.DataFrame(linhas)
    colunas = ["modelo", "mae_kgha", "rmse_kgha", "rmse_medio_por_dobra_kgha", "vies_kgha", "mape_pct", "r2", "n_observacoes"]
    return tabela[colunas].sort_values("mae_kgha").reset_index(drop=True)


def bootstrap_por_cluster(valores, clusters, n_bootstrap, semente):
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
    alfa = (1.0 - NIVEL_CONFIANCA) / 2.0
    return float(somas.sum() / contagens.sum()), float(np.quantile(medias, alfa)), float(np.quantile(medias, 1.0 - alfa))


def comparar_com_referencia(previsoes, modelo_referencia, config):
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
            diferenca["d"], diferenca["codigo_municipio"], config.n_bootstrap, config.semente
        )
        por_municipio = diferenca.groupby("codigo_municipio")["d"].mean().to_numpy()
        if len(por_municipio) >= 10 and np.any(por_municipio != 0):
            valor_p = float(stats.wilcoxon(por_municipio, zero_method="wilcox").pvalue)
        else:
            valor_p = np.nan
        linhas.append(
            {
                "modelo": nome,
                "referencia": modelo_referencia,
                "diferenca_media_erro_abs_kgha": media,
                "ic95_inferior": inferior,
                "ic95_superior": superior,
                "p_wilcoxon_por_municipio": valor_p,
                "n_pares": int(len(diferenca)),
                "n_municipios": int(diferenca["codigo_municipio"].nunique()),
            }
        )
    return pd.DataFrame(linhas)


def escolher_modelo(metricas, previsoes, config):
    candidatos = metricas[metricas["modelo"].isin(MODELOS_CANDIDATOS)]
    if candidatos.empty:
        raise ErroValidacao("Nenhum modelo candidato avaliado.")
    melhor = str(candidatos.sort_values("mae_kgha").iloc[0]["modelo"])
    comparacao = comparar_com_referencia(
        previsoes[previsoes["modelo"].isin(MODELOS_CANDIDATOS)], melhor, config
    )
    equivalentes = [melhor]
    for _, linha in comparacao.iterrows():
        ic_contem_zero = linha["ic95_inferior"] <= 0.0 <= linha["ic95_superior"]
        valor_p = linha["p_wilcoxon_por_municipio"]
        sem_evidencia = (not np.isfinite(valor_p)) or valor_p >= 0.05
        if ic_contem_zero and sem_evidencia:
            equivalentes.append(str(linha["modelo"]))
    escolhido = min(equivalentes, key=lambda nome: ORDEM_COMPLEXIDADE[nome])
    if escolhido == melhor:
        justificativa = (
            f"'{melhor}' obteve o menor erro absoluto medio fora da amostra e nenhum candidato mais simples "
            "e estatisticamente equivalente a ele."
        )
    else:
        justificativa = (
            f"'{melhor}' teve o menor erro absoluto medio, porem '{escolhido}' e estatisticamente equivalente "
            "(intervalo de confianca da diferenca contem zero e teste de Wilcoxon sem evidencia contra) "
            "e mais simples; pelo criterio de parcimonia, '{0}' foi escolhido.".format(escolhido)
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


def rmse_medio_walk_forward(nome, parametros, dados_desenvolvimento, anos_validacao, config):
    rmses = []
    for _, indices_treino, indices_validacao in gerar_dobras_walk_forward(
        dados_desenvolvimento, anos_validacao, config.defasagem_publicacao_anos
    ):
        modelo = construir_pipeline(nome, parametros, config.semente)
        modelo.fit(
            dados_desenvolvimento.loc[indices_treino, COLUNAS_PREDITORAS],
            dados_desenvolvimento.loc[indices_treino, COLUNA_ALVO],
        )
        previsto = modelo.predict(dados_desenvolvimento.loc[indices_validacao, COLUNAS_PREDITORAS])
        rmses.append(calcular_metricas_regressao(dados_desenvolvimento.loc[indices_validacao, COLUNA_ALVO], previsto)["rmse_kgha"])
    return float(np.mean(rmses))


def otimizar_hiperparametros(nome, dados_desenvolvimento, anos_validacao, config):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rmse_padrao = rmse_medio_walk_forward(nome, {}, dados_desenvolvimento, anos_validacao, config)

    def objetivo(tentativa):
        parametros = sugerir_parametros(tentativa, nome)
        return rmse_medio_walk_forward(nome, parametros, dados_desenvolvimento, anos_validacao, config)

    estudo = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=config.semente))
    estudo.optimize(objetivo, n_trials=config.n_trials, catch=(ValueError,), show_progress_bar=False)
    concluidas = [t for t in estudo.trials if t.value is not None]
    if not concluidas:
        return {}, rmse_padrao, rmse_padrao, False, pd.DataFrame()
    melhor_valor = float(estudo.best_value)
    usar_otimizado = melhor_valor < rmse_padrao
    parametros_finais = dict(estudo.best_params) if usar_otimizado else {}
    tentativas = estudo.trials_dataframe()[["number", "value"] + [c for c in estudo.trials_dataframe().columns if c.startswith("params_")]]
    return parametros_finais, rmse_padrao, melhor_valor, usar_otimizado, tentativas.sort_values("value").reset_index(drop=True)


def calcular_curva_de_aprendizado(nome, parametros, dados_desenvolvimento, anos_validacao, config, minimo_anos=3):
    registros = []
    for ano, _, indices_validacao in gerar_dobras_walk_forward(
        dados_desenvolvimento, anos_validacao, config.defasagem_publicacao_anos
    ):
        anos_disponiveis = sorted(
            int(a) for a in dados_desenvolvimento.loc[dados_desenvolvimento["ano"] <= ano - config.defasagem_publicacao_anos, "ano"].unique()
        )
        for quantidade in range(minimo_anos, len(anos_disponiveis) + 1):
            anos_usados = anos_disponiveis[-quantidade:]
            treino = dados_desenvolvimento[dados_desenvolvimento["ano"].isin(anos_usados)]
            modelo = construir_pipeline(nome, parametros, config.semente)
            modelo.fit(treino[COLUNAS_PREDITORAS], treino[COLUNA_ALVO])
            rmse_treino = calcular_metricas_regressao(treino[COLUNA_ALVO], modelo.predict(treino[COLUNAS_PREDITORAS]))["rmse_kgha"]
            validacao = dados_desenvolvimento.loc[indices_validacao]
            rmse_validacao = calcular_metricas_regressao(
                validacao[COLUNA_ALVO], modelo.predict(validacao[COLUNAS_PREDITORAS])
            )["rmse_kgha"]
            registros.append(
                {"n_anos_treino": quantidade, "dobra": ano, "rmse_treino": rmse_treino, "rmse_validacao": rmse_validacao}
            )
    if not registros:
        return pd.DataFrame(columns=["n_anos_treino", "rmse_treino", "rmse_validacao", "desvio_validacao", "n_dobras"])
    quadro = pd.DataFrame(registros)
    agregado = quadro.groupby("n_anos_treino").agg(
        rmse_treino=("rmse_treino", "mean"),
        rmse_validacao=("rmse_validacao", "mean"),
        desvio_validacao=("rmse_validacao", "std"),
        n_dobras=("dobra", "nunique"),
    )
    return agregado.reset_index()


def executar_selecao_e_otimizacao(treino, validacao, config):
    desenvolvimento = pd.concat([treino, validacao], ignore_index=True)
    anos_validacao = sorted(int(a) for a in validacao["ano"].unique())
    nomes = [MODELO_REFERENCIA] + MODELOS_CANDIDATOS
    previsoes = avaliar_modelos_walk_forward(desenvolvimento, nomes, anos_validacao, config)
    metricas = resumir_metricas_por_modelo(previsoes)
    escolhido, melhor_mae, comparacao_entre_candidatos, justificativa = escolher_modelo(metricas, previsoes, config)
    comparacao_com_baseline = comparar_com_referencia(previsoes, MODELO_REFERENCIA, config)
    parametros, rmse_padrao, rmse_otimizado, usou_otimizado, tentativas = otimizar_hiperparametros(
        escolhido, desenvolvimento, anos_validacao, config
    )
    parametros_curva = parametros if usou_otimizado else {}
    curva = calcular_curva_de_aprendizado(escolhido, parametros_curva, desenvolvimento, anos_validacao, config)
    return {
        "curva_aprendizado": curva,
        "modelo_escolhido": escolhido,
        "modelo_menor_mae": melhor_mae,
        "justificativa": justificativa,
        "metricas_walk_forward": metricas,
        "comparacao_com_baseline": comparacao_com_baseline,
        "comparacao_entre_candidatos": comparacao_entre_candidatos,
        "previsoes_walk_forward": previsoes,
        "parametros_otimizados": parametros,
        "rmse_walk_forward_padrao": rmse_padrao,
        "rmse_walk_forward_otimizado": rmse_otimizado,
        "usou_parametros_otimizados": usou_otimizado,
        "tentativas_optuna": tentativas,
        "anos_validacao": anos_validacao,
    }
