import numpy as np
import pandas as pd
import pytest

from src import ErroValidacao, ErroVazamento
from src.features_sem_vazamento import (
    COLUNAS_PREDITORAS,
    dividir_cronologicamente,
    gerar_variaveis,
)
from src.selecao_e_optuna import (
    ModeloEmRazao,
    bootstrap_por_cluster,
    calcular_metricas_regressao,
    construir_pipeline,
    gerar_dobras_walk_forward,
    prever_com_retreino_anual,
    skill_score_mse,
)
from src.treino_e_avaliacao import classificar_veredito


def test_metricas_de_regressao_valores_conhecidos():
    metricas = calcular_metricas_regressao([100, 200, 300], [110, 190, 330])
    assert metricas["mae_kgha"] == pytest.approx(50 / 3)
    assert metricas["rmse_kgha"] == pytest.approx(np.sqrt((100 + 100 + 900) / 3))
    assert metricas["vies_kgha"] == pytest.approx(10.0)


def test_mae_ponderado_pela_area():
    metricas = calcular_metricas_regressao([100, 100], [110, 200], pesos=[900, 100])
    assert metricas["mae_ponderado_area_kgha"] == pytest.approx((10 * 900 + 100 * 100) / 1000)


def test_skill_score_zero_quando_iguais_e_positivo_quando_melhor():
    erro = np.array([4.0, 9.0, 16.0])
    assert skill_score_mse(erro, erro) == pytest.approx(0.0)
    assert skill_score_mse(erro / 2, erro) == pytest.approx(0.5)


def test_bootstrap_por_ano_cobre_a_media():
    valores = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    clusters = np.array([2018, 2018, 2019, 2019, 2020, 2020])
    media, inferior, superior = bootstrap_por_cluster(valores, clusters, 500, 1)
    assert inferior <= media <= superior


def test_bootstrap_com_um_cluster_nao_inventa_intervalo():
    _, inferior, superior = bootstrap_por_cluster([1.0, 2.0], ["a", "a"], 100, 1)
    assert np.isnan(inferior) and np.isnan(superior)


def test_dobras_respeitam_a_defasagem(base_bruta, config):
    base = gerar_variaveis(base_bruta, config)
    for ano, treino, validacao in gerar_dobras_walk_forward(base, [2018, 2019], 2):
        assert base.loc[treino, "ano"].max() <= ano - 2
        assert (base.loc[validacao, "ano"] == ano).all()


def test_divisao_cronologica_nao_se_sobrepoe(base_bruta, config):
    base = gerar_variaveis(base_bruta, config)
    treino, validacao, teste = dividir_cronologicamente(base, config)
    assert treino["ano"].max() < validacao["ano"].min() <= validacao["ano"].max() < teste["ano"].min()


def test_divisao_falha_com_poucos_anos(base_bruta, config):
    base = gerar_variaveis(base_bruta, config)
    pouca = base[base["ano"] <= 2010]
    with pytest.raises(ErroValidacao):
        dividir_cronologicamente(pouca, config)


def test_modelo_em_razao_reconverte_para_kgha(base_bruta, config):
    base = gerar_variaveis(base_bruta, config)
    base["rendimento_kgha"] = 1.1 * base["rendimento_media_3a"]
    modelo = construir_pipeline("ridge", None, 1, "razao")
    assert isinstance(modelo, ModeloEmRazao)
    modelo.fit(base[COLUNAS_PREDITORAS], base["rendimento_kgha"])
    previsto = modelo.predict(base[COLUNAS_PREDITORAS])
    assert np.allclose(previsto, base["rendimento_kgha"], rtol=0.02)


def test_previsao_walk_forward_so_treina_com_anos_publicados(base_bruta, config):
    base = gerar_variaveis(base_bruta, config)
    previsoes = prever_com_retreino_anual(base, [2020], "baseline_media_3a", None, config)
    assert (previsoes["ano"] == 2020).all()
    assert previsoes["n_treino"].iloc[0] == int((base["ano"] <= 2018).sum())


def test_baselines_usam_apenas_historico_publicado(base_bruta, config):
    base = gerar_variaveis(base_bruta, config)
    for nome in ("baseline_media_3a", "baseline_ultimo_valor", "baseline_tendencia_linear"):
        previsoes = prever_com_retreino_anual(base, [2020], nome, None, config)
        assert previsoes["previsto"].notna().all()


def test_veredito_exige_intervalo_inteiro_de_um_lado():
    assert classificar_veredito({"ic95_inferior": -50.0, "ic95_superior": -5.0}) == "supera_baseline"
    assert classificar_veredito({"ic95_inferior": 5.0, "ic95_superior": 50.0}) == "pior_que_baseline"
    assert classificar_veredito({"ic95_inferior": -5.0, "ic95_superior": 50.0}) == "equivalente_ao_baseline"
    assert classificar_veredito({"ic95_inferior": np.nan, "ic95_superior": 1.0}) == "indeterminado"
