import numpy as np
import pytest

from src import ErroVazamento
from src import features_sem_vazamento as modulo
from src.features_sem_vazamento import (
    COLUNAS_PREDITORAS,
    extrapolar_tendencia_linear,
    gerar_variaveis,
    verificar_ausencia_de_vazamento,
    verificar_sensibilidade_ao_alvo,
)


def test_defasagem_e_em_anos_mesmo_com_lacuna(base_bruta, config):
    codigo = base_bruta["codigo_municipio"].iloc[0]
    com_lacuna = base_bruta.copy()
    mascara = (com_lacuna["codigo_municipio"] == codigo) & (com_lacuna["ano"] == 2010)
    com_lacuna.loc[mascara, ["rendimento_kgha", "area_colhida_ha", "area_plantada_ha"]] = np.nan
    resultado = gerar_variaveis(com_lacuna, config)
    linha = resultado[(resultado["codigo_municipio"] == codigo) & (resultado["ano"] == 2012)]
    assert linha.empty or np.isnan(linha["rendimento_lag"].iloc[0])
    linha_2013 = resultado[(resultado["codigo_municipio"] == codigo) & (resultado["ano"] == 2013)].iloc[0]
    original = base_bruta[(base_bruta["codigo_municipio"] == codigo) & (base_bruta["ano"] == 2011)]["rendimento_kgha"].iloc[0]
    assert linha_2013["rendimento_lag"] == pytest.approx(original)


def test_media_3a_usa_t_menos_2_a_t_menos_4(base_bruta, config):
    resultado = gerar_variaveis(base_bruta, config)
    codigo = base_bruta["codigo_municipio"].iloc[0]
    serie = base_bruta[base_bruta["codigo_municipio"] == codigo].set_index("ano")["rendimento_kgha"]
    linha = resultado[(resultado["codigo_municipio"] == codigo) & (resultado["ano"] == 2015)].iloc[0]
    esperado = np.mean([serie[2013], serie[2012], serie[2011]])
    assert linha["rendimento_media_3a"] == pytest.approx(esperado)
    assert linha["limiar_quebra_kgha"] == pytest.approx(config.limiar_quebra * esperado)


def test_variaveis_nao_mudam_ao_remover_futuro(base_bruta, config):
    assert verificar_ausencia_de_vazamento(base_bruta, config, [2012, 2018, 2022]) is True


def test_distancia_da_estacao_nao_e_preditora():
    assert "distancia_estacao_km" not in COLUNAS_PREDITORAS


def test_sensibilidade_ao_alvo_detecta_lag_zero(base_bruta, config, monkeypatch):
    gerar_original = modulo.gerar_variaveis

    def gerar_com_vazamento(base, configuracao):
        resultado = gerar_original(base, configuracao)
        reunido = resultado.merge(
            base[["codigo_municipio", "ano", "rendimento_kgha"]].rename(columns={"rendimento_kgha": "alvo_mesmo_ano"}),
            on=["codigo_municipio", "ano"],
            how="left",
        )
        reunido["rendimento_lag"] = reunido["alvo_mesmo_ano"]
        return reunido.drop(columns=["alvo_mesmo_ano"])

    monkeypatch.setattr(modulo, "gerar_variaveis", gerar_com_vazamento)
    with pytest.raises(ErroVazamento):
        verificar_sensibilidade_ao_alvo(base_bruta, config, [2015])


def test_sensibilidade_ao_alvo_detecta_defasagem_curta(base_bruta, config, monkeypatch):
    gerar_original = modulo.gerar_variaveis

    def gerar_defasagem_um(base, configuracao):
        from dataclasses import replace

        return gerar_original(base, replace(configuracao, defasagem_publicacao_anos=1))

    monkeypatch.setattr(modulo, "gerar_variaveis", gerar_defasagem_um)
    with pytest.raises(ErroVazamento):
        verificar_sensibilidade_ao_alvo(base_bruta, config, [2015])


def test_tendencia_linear_exata():
    janela = [1000.0, 1100.0, 1200.0, 1300.0, 1400.0]
    assert extrapolar_tendencia_linear(janela, 2) == pytest.approx(1600.0)


def test_tendencia_linear_exige_minimo_de_pontos():
    assert np.isnan(extrapolar_tendencia_linear([np.nan, np.nan, 1000.0, np.nan, 1100.0], 2))
