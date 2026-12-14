import numpy as np
import pandas as pd
import pytest

from src import ErroVazamento
from src.ingestao_api import ler_arquivo_bdmep, carregar_clima_local
from src.limpeza_e_pareamento import (
    agregar_clima_por_ciclo,
    associar_clima_a_municipios,
    atribuir_ano_safra,
    converter_valor_sidra,
    distancia_haversine_km,
    limpar_pam,
    verificar_janela_climatica,
)


def construir_clima(ano_safra, chuva_apos_ciclo=0.0):
    datas = pd.date_range(f"{ano_safra - 1}-09-01", f"{ano_safra}-06-30", freq="D")
    quadro = pd.DataFrame(
        {"codigo_estacao": "E1", "data": datas, "precipitacao_mm": 2.0, "temp_max_c": 30.0, "temp_min_c": 18.0}
    )
    depois = quadro["data"] > pd.Timestamp(f"{ano_safra}-03-31")
    quadro.loc[depois, "precipitacao_mm"] = chuva_apos_ciclo
    return quadro


def test_dias_depois_do_ciclo_nao_alteram_o_clima(config):
    sem = agregar_ciclo(config, construir_clima(2010, 0.0))
    com = agregar_ciclo(config, construir_clima(2010, 400.0))
    assert sem["clima_precip_total_mm"] == pytest.approx(com["clima_precip_total_mm"])


def agregar_ciclo(config, clima):
    resultado = agregar_clima_por_ciclo(clima, config)
    return resultado[resultado["ano_safra"] == 2010].iloc[0]


def test_verificacao_da_janela_falha_com_data_fora():
    quadro = pd.DataFrame(
        {
            "data_maxima_utilizada": [pd.Timestamp("2010-04-02")],
            "data_minima_utilizada": [pd.Timestamp("2009-10-01")],
            "limite_do_ciclo": [pd.Timestamp("2010-03-31")],
            "inicio_do_ciclo": [pd.Timestamp("2009-10-01")],
        }
    )
    with pytest.raises(ErroVazamento):
        verificar_janela_climatica(quadro)


def test_verificacao_da_janela_aprova_dados_do_ciclo(config):
    resultado = agregar_clima_por_ciclo(construir_clima(2010), config)
    verificar_janela_climatica(resultado)


def test_ano_safra_da_soja():
    datas = pd.Series(pd.to_datetime(["2009-10-01", "2010-03-31", "2010-04-01", "2009-09-30"]))
    resultado = atribuir_ano_safra(datas, 10, 3)
    assert resultado.iloc[0] == 2010
    assert resultado.iloc[1] == 2010
    assert np.isnan(resultado.iloc[2])
    assert np.isnan(resultado.iloc[3])


def test_hifen_do_sidra_e_zero_e_pontos_sao_ausentes():
    convertido = converter_valor_sidra(pd.Series(["-", "..", "...", "X", "1234", "12,5"]))
    assert convertido.iloc[0] == 0.0
    assert convertido.iloc[1:4].isna().all()
    assert convertido.iloc[4] == 1234.0
    assert convertido.iloc[5] == pytest.approx(12.5)


def test_perda_total_com_area_plantada_e_mantida(config):
    bruto = pd.DataFrame(
        {
            "codigo_municipio": ["4100103"] * 6,
            "codigo_variavel": ["112", "216", "8331", "112", "216", "8331"],
            "ano": [2010, 2010, 2010, 2011, 2011, 2011],
            "valor_texto": ["-", "-", "500", "-", "-", "-"],
        }
    )
    limpo = limpar_pam(bruto, config)
    assert len(limpo) == 1
    assert limpo.iloc[0]["ano"] == 2010
    assert limpo.iloc[0]["rendimento_kgha"] == 0.0


def test_haversine_curitiba_londrina():
    distancia = distancia_haversine_km(-25.43, -49.27, -23.31, -51.16)
    assert 295 < float(distancia) < 312


def escrever_bdmep(caminho, horas_com_chuva):
    cabecalho = (
        "REGIAO:;S\nUF:;PR\nESTACAO:;TESTE\nCODIGO (WMO):;A001\nLATITUDE:;-25,4\nLONGITUDE:;-49,2\n"
        "ALTITUDE:;900\nDATA DE FUNDACAO:;2003-01-01\n"
    )
    colunas = "DATA (YYYY-MM-DD);HORA (UTC);PRECIPITACAO TOTAL, HORARIO (mm);TEMPERATURA MAXIMA NA HORA ANT. (AUT) (C);TEMPERATURA MINIMA NA HORA ANT. (AUT) (C);\n"
    linhas = []
    for dia in ("2010-01-10", "2010-01-11"):
        for hora in range(24):
            chuva = "1,0" if hora < horas_com_chuva else "-9999"
            linhas.append(f"{dia};{hora:02d}:00;{chuva};30,0;20,0;")
    caminho.write_text(cabecalho + colunas + "\n".join(linhas) + "\n", encoding="latin-1")


def test_bdmep_dia_com_poucas_horas_nao_vira_chuva_valida(tmp_path):
    arquivo = tmp_path / "INMET_S_PR_A001_TESTE_01-01-2010_A_31-12-2010.CSV"
    escrever_bdmep(arquivo, horas_com_chuva=3)
    diario, _ = ler_arquivo_bdmep(arquivo)
    assert diario["precipitacao_mm"].isna().all()


def test_bdmep_converte_utc_para_horario_local(tmp_path):
    arquivo = tmp_path / "INMET_S_PR_A001_TESTE_01-01-2010_A_31-12-2010.CSV"
    escrever_bdmep(arquivo, horas_com_chuva=24)
    diario, estacao = ler_arquivo_bdmep(arquivo)
    datas = set(diario["data"].dt.strftime("%Y-%m-%d"))
    assert "2010-01-09" in datas
    dia_completo = diario[diario["data"] == pd.Timestamp("2010-01-10")].iloc[0]
    assert dia_completo["precipitacao_mm"] == pytest.approx(24.0)
    assert estacao["codigo_estacao"] == "A001"


def test_clima_local_ignora_outra_uf_e_outros_anos(config, tmp_path):
    pasta = config.caminho("data", "raw", "inmet_clima", "bdmep")
    pasta.mkdir(parents=True)
    escrever_bdmep(pasta / "INMET_S_PR_A001_TESTE_01-01-2010_A_31-12-2010.CSV", 24)
    escrever_bdmep(pasta / "INMET_S_RS_A002_OUTRA_01-01-2010_A_31-12-2010.CSV", 24)
    escrever_bdmep(pasta / "INMET_S_PR_A003_ANTIGA_01-01-1995_A_31-12-1995.CSV", 24)
    clima, estacoes = carregar_clima_local(config)
    assert set(estacoes["codigo_estacao"]) == {"A001"}


def test_estacao_principal_evita_trocas_desnecessarias(config):
    pareamento = pd.DataFrame(
        {
            "codigo_municipio": ["4100103", "4100103"],
            "codigo_estacao": ["PERTO", "LONGE"],
            "distancia_km": [10.0, 50.0],
            "ordem": [1, 2],
        }
    )
    colunas_clima = {c: 1.0 for c in __import__("src.limpeza_e_pareamento", fromlist=["x"]).COLUNAS_CLIMA}
    linhas = []
    for ano in range(2008, 2014):
        linhas.append({"codigo_estacao": "LONGE", "ano_safra": ano, "cobertura_clima": 1.0, **colunas_clima})
        if ano != 2010:
            linhas.append({"codigo_estacao": "PERTO", "ano_safra": ano, "cobertura_clima": 1.0, **colunas_clima})
    resultado = associar_clima_a_municipios(pareamento, pd.DataFrame(linhas), config)
    usada_2010 = resultado[resultado["ano"] == 2010].iloc[0]
    assert usada_2010["estacao_reserva"] == 1
    assert (resultado[resultado["ano"] != 2010]["estacao_reserva"] == 0).all()
