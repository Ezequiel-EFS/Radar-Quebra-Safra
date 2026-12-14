import numpy as np
import pandas as pd

from src import ErroValidacao, ErroVazamento

MAPA_VARIAVEIS_PAM = {
    "112": "rendimento_kgha",
    "216": "area_colhida_ha",
    "8331": "area_plantada_ha",
}

COLUNAS_CLIMA = [
    "clima_precip_total_mm",
    "clima_precip_60d_finais_mm",
    "clima_fracao_dias_chuva",
    "clima_dias_secos_max",
    "clima_tmax_media_c",
    "clima_tmin_media_c",
    "clima_fracao_dias_calor",
    "clima_amplitude_media_c",
]

LIMIAR_DIA_SECO_MM = 1.0
LIMIAR_DIA_CALOR_C = 32.0
DIAS_FASE_FINAL = 60
FRACAO_MINIMA_ANOS_ESTACAO_PRINCIPAL = 0.8


def validar_colunas(quadro, colunas_obrigatorias, nome_fonte):
    if not isinstance(quadro, pd.DataFrame):
        raise ErroValidacao(f"{nome_fonte}: objeto recebido nao e um DataFrame.")
    ausentes = [coluna for coluna in colunas_obrigatorias if coluna not in quadro.columns]
    if ausentes:
        raise ErroValidacao(
            f"{nome_fonte}: colunas obrigatorias ausentes {ausentes}. "
            f"Colunas encontradas: {list(quadro.columns)}"
        )


def divisao_segura(numerador, denominador):
    if denominador is None or not np.isfinite(denominador) or denominador == 0:
        return np.nan
    return float(numerador) / float(denominador)


def normalizar_codigo_municipio(serie):
    texto = serie.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    valido = texto.str.fullmatch(r"\d{7}").fillna(False)
    return texto.where(valido)


def converter_valor_sidra(serie):
    texto = serie.astype("string").str.strip()
    zero_absoluto = texto == "-"
    texto = texto.replace({"-": pd.NA, "..": pd.NA, "...": pd.NA, "X": pd.NA, "": pd.NA})
    numerico = pd.to_numeric(texto.str.replace(",", ".", regex=False), errors="coerce")
    return numerico.mask(zero_absoluto.fillna(False), 0.0)


def limpar_pam(bruto, config):
    validar_colunas(bruto, ["codigo_municipio", "codigo_variavel", "ano", "valor_texto"], "PAM bruto")
    quadro = bruto[["codigo_municipio", "codigo_variavel", "ano", "valor_texto"]].copy()
    quadro["codigo_municipio"] = normalizar_codigo_municipio(quadro["codigo_municipio"])
    quadro["ano"] = pd.to_numeric(quadro["ano"], errors="coerce")
    quadro["codigo_variavel"] = quadro["codigo_variavel"].astype("string").str.strip()
    quadro["valor"] = converter_valor_sidra(quadro["valor_texto"])
    total_bruto = len(quadro)
    quadro = quadro.dropna(subset=["codigo_municipio", "ano"])
    quadro["ano"] = quadro["ano"].astype(int)
    quadro = quadro[quadro["ano"].between(config.ano_inicio, config.ano_fim)]
    quadro = quadro[quadro["codigo_variavel"].isin(MAPA_VARIAVEIS_PAM)]
    quadro["variavel"] = quadro["codigo_variavel"].map(MAPA_VARIAVEIS_PAM)
    largo = quadro.pivot_table(
        index=["codigo_municipio", "ano"], columns="variavel", values="valor", aggfunc="first"
    ).reset_index()
    largo.columns.name = None
    for coluna in MAPA_VARIAVEIS_PAM.values():
        if coluna not in largo.columns:
            largo[coluna] = np.nan
    largo = largo.drop_duplicates(subset=["codigo_municipio", "ano"])
    antes = len(largo)
    for coluna in ["area_colhida_ha", "area_plantada_ha"]:
        largo.loc[largo[coluna] < 0, coluna] = np.nan
    rendimento_positivo = largo["rendimento_kgha"] > 0
    perda_total = (largo["rendimento_kgha"] == 0) & (largo["area_plantada_ha"] > 0)
    largo = largo[rendimento_positivo | perda_total]
    if largo.empty:
        raise ErroValidacao(
            "PAM: nenhum registro valido de rendimento apos a limpeza. "
            "Verifique UF, cultura e intervalo de anos."
        )
    largo = largo.sort_values(["codigo_municipio", "ano"]).reset_index(drop=True)
    largo.attrs["diagnostico"] = {
        "linhas_brutas": int(total_bruto),
        "pares_municipio_ano": int(antes),
        "pares_com_rendimento_valido": int(len(largo)),
        "perdas_totais_mantidas": int((largo["rendimento_kgha"] == 0).sum()),
        "municipios_com_dados": int(largo["codigo_municipio"].nunique()),
    }
    return largo[["codigo_municipio", "ano", "rendimento_kgha", "area_colhida_ha", "area_plantada_ha"]]


def limpar_municipios(municipios):
    validar_colunas(
        municipios, ["codigo_municipio", "nome_municipio", "uf", "latitude", "longitude"], "Municipios"
    )
    quadro = municipios.copy()
    quadro["codigo_municipio"] = normalizar_codigo_municipio(quadro["codigo_municipio"])
    quadro["latitude"] = pd.to_numeric(quadro["latitude"], errors="coerce")
    quadro["longitude"] = pd.to_numeric(quadro["longitude"], errors="coerce")
    quadro = quadro.dropna(subset=["codigo_municipio", "latitude", "longitude"])
    quadro = quadro[quadro["latitude"].between(-35.0, 6.0) & quadro["longitude"].between(-75.0, -30.0)]
    quadro = quadro.drop_duplicates(subset=["codigo_municipio"]).reset_index(drop=True)
    if quadro.empty:
        raise ErroValidacao("Municipios: nenhum registro com codigo e coordenadas validos.")
    return quadro


def limpar_estacoes(estacoes):
    validar_colunas(estacoes, ["codigo_estacao", "latitude", "longitude"], "Estacoes")
    quadro = estacoes.copy()
    quadro["codigo_estacao"] = quadro["codigo_estacao"].astype("string").str.strip()
    quadro["latitude"] = pd.to_numeric(quadro["latitude"], errors="coerce")
    quadro["longitude"] = pd.to_numeric(quadro["longitude"], errors="coerce")
    quadro = quadro.dropna(subset=["codigo_estacao", "latitude", "longitude"])
    quadro = quadro[quadro["latitude"].between(-35.0, 6.0) & quadro["longitude"].between(-75.0, -30.0)]
    quadro = quadro.drop_duplicates(subset=["codigo_estacao"]).reset_index(drop=True)
    if quadro.empty:
        raise ErroValidacao("Estacoes: nenhum registro com codigo e coordenadas validos.")
    return quadro


def limpar_clima_diario(clima):
    validar_colunas(
        clima,
        ["codigo_estacao", "data", "precipitacao_mm", "temp_max_c", "temp_min_c"],
        "Clima diario",
    )
    quadro = clima[["codigo_estacao", "data", "precipitacao_mm", "temp_max_c", "temp_min_c"]].copy()
    quadro["codigo_estacao"] = quadro["codigo_estacao"].astype("string").str.strip()
    quadro["data"] = pd.to_datetime(quadro["data"], errors="coerce")
    for coluna in ["precipitacao_mm", "temp_max_c", "temp_min_c"]:
        quadro[coluna] = pd.to_numeric(quadro[coluna], errors="coerce")
    quadro = quadro.dropna(subset=["codigo_estacao", "data"])
    quadro.loc[~quadro["precipitacao_mm"].between(0.0, 500.0), "precipitacao_mm"] = np.nan
    quadro.loc[~quadro["temp_max_c"].between(-10.0, 50.0), "temp_max_c"] = np.nan
    quadro.loc[~quadro["temp_min_c"].between(-15.0, 40.0), "temp_min_c"] = np.nan
    inconsistente = quadro["temp_max_c"] < quadro["temp_min_c"]
    quadro.loc[inconsistente, ["temp_max_c", "temp_min_c"]] = np.nan
    quadro = quadro.drop_duplicates(subset=["codigo_estacao", "data"], keep="last")
    return quadro.sort_values(["codigo_estacao", "data"]).reset_index(drop=True)


def distancia_haversine_km(latitude_a, longitude_a, latitude_b, longitude_b):
    raio_terra_km = 6371.0088
    lat_a, lon_a = np.radians(latitude_a), np.radians(longitude_a)
    lat_b, lon_b = np.radians(latitude_b), np.radians(longitude_b)
    delta_lat = lat_b - lat_a
    delta_lon = lon_b - lon_a
    termo = np.sin(delta_lat / 2.0) ** 2 + np.cos(lat_a) * np.cos(lat_b) * np.sin(delta_lon / 2.0) ** 2
    return 2.0 * raio_terra_km * np.arcsin(np.sqrt(np.clip(termo, 0.0, 1.0)))


def calcular_pareamento(municipios, estacoes, config, vizinhas=5):
    municipios = limpar_municipios(municipios)
    estacoes = limpar_estacoes(estacoes)
    matriz = distancia_haversine_km(
        municipios["latitude"].to_numpy()[:, None],
        municipios["longitude"].to_numpy()[:, None],
        estacoes["latitude"].to_numpy()[None, :],
        estacoes["longitude"].to_numpy()[None, :],
    )
    codigos_municipio = municipios["codigo_municipio"].to_numpy()
    codigos_estacao = estacoes["codigo_estacao"].to_numpy()
    linhas = []
    for posicao in range(matriz.shape[0]):
        ordem_estacoes = np.argsort(matriz[posicao])[:vizinhas]
        ordem = 0
        for indice_estacao in ordem_estacoes:
            distancia = float(matriz[posicao, indice_estacao])
            if distancia > config.distancia_maxima_km:
                break
            ordem += 1
            linhas.append(
                {
                    "codigo_municipio": codigos_municipio[posicao],
                    "codigo_estacao": codigos_estacao[indice_estacao],
                    "distancia_km": distancia,
                    "ordem": ordem,
                }
            )
    pareamento = pd.DataFrame(linhas)
    if pareamento.empty:
        raise ErroValidacao(
            f"Nenhuma estacao a menos de {config.distancia_maxima_km} km de qualquer municipio. "
            "Aumente distancia_maxima_km ou forneca mais estacoes."
        )
    return pareamento


def atribuir_ano_safra(datas, mes_inicio, mes_fim):
    mes = datas.dt.month
    ano = datas.dt.year
    if mes_inicio > mes_fim:
        no_ciclo = (mes >= mes_inicio) | (mes <= mes_fim)
        ano_safra = np.where(mes >= mes_inicio, ano + 1, ano)
    else:
        no_ciclo = (mes >= mes_inicio) & (mes <= mes_fim)
        ano_safra = ano.to_numpy()
    return pd.Series(ano_safra, index=datas.index).where(no_ciclo)


def limites_do_ciclo(ano_safra, mes_inicio, mes_fim):
    ano_inicial = ano_safra - 1 if mes_inicio > mes_fim else ano_safra
    inicio = pd.Timestamp(year=ano_inicial, month=mes_inicio, day=1)
    fim = pd.Timestamp(year=ano_safra, month=mes_fim, day=1) + pd.offsets.MonthEnd(0)
    return inicio, fim


def maior_sequencia_verdadeira(valores_booleanos):
    maior = 0
    atual = 0
    for valor in valores_booleanos:
        if valor:
            atual += 1
            maior = max(maior, atual)
        else:
            atual = 0
    return maior


def agregar_clima_por_ciclo(clima_diario, config):
    mes_inicio, mes_fim = config.ciclo()
    clima = limpar_clima_diario(clima_diario)
    clima["ano_safra"] = atribuir_ano_safra(clima["data"], mes_inicio, mes_fim)
    clima = clima.dropna(subset=["ano_safra"]).copy()
    clima["ano_safra"] = clima["ano_safra"].astype(int)
    clima = clima[clima["ano_safra"].between(config.ano_inicio, config.ano_fim)]
    linhas = []
    for (estacao, ano_safra), grupo in clima.groupby(["codigo_estacao", "ano_safra"], sort=True):
        inicio, fim = limites_do_ciclo(int(ano_safra), mes_inicio, mes_fim)
        dias_esperados = (fim - inicio).days + 1
        calendario = pd.date_range(inicio, fim, freq="D")
        datas_alimentadas = pd.DatetimeIndex(grupo["data"])
        fora_da_janela = int(((datas_alimentadas < inicio) | (datas_alimentadas > fim)).sum())
        if fora_da_janela:
            raise ErroVazamento(
                f"Estacao {estacao}, safra {int(ano_safra)}: {fora_da_janela} dia(s) fora da janela do ciclo "
                f"{inicio.date()} a {fim.date()} entraram na agregacao."
            )
        data_maxima_alimentada = datas_alimentadas.max()
        data_minima_alimentada = datas_alimentadas.min()
        grupo = grupo.set_index("data").reindex(calendario)
        chuva = grupo["precipitacao_mm"]
        tmax = grupo["temp_max_c"]
        tmin = grupo["temp_min_c"]
        dias_chuva_validos = int(chuva.notna().sum())
        dias_temp_validos = int(tmax.notna().sum())
        cobertura = min(divisao_segura(dias_chuva_validos, dias_esperados), 1.0)
        ultimos = chuva.iloc[-DIAS_FASE_FINAL:]
        linhas.append(
            {
                "codigo_estacao": estacao,
                "ano_safra": int(ano_safra),
                "cobertura_clima": cobertura,
                "data_maxima_utilizada": data_maxima_alimentada,
                "data_minima_utilizada": data_minima_alimentada,
                "inicio_do_ciclo": inicio,
                "limite_do_ciclo": fim,
                "clima_precip_total_mm": chuva.mean() * dias_esperados if dias_chuva_validos else np.nan,
                "clima_precip_60d_finais_mm": ultimos.mean() * DIAS_FASE_FINAL
                if ultimos.notna().any()
                else np.nan,
                "clima_fracao_dias_chuva": divisao_segura(
                    int((chuva >= LIMIAR_DIA_SECO_MM).sum()), dias_chuva_validos
                ),
                "clima_dias_secos_max": float(
                    maior_sequencia_verdadeira((chuva < LIMIAR_DIA_SECO_MM).to_numpy())
                )
                if dias_chuva_validos
                else np.nan,
                "clima_tmax_media_c": tmax.mean() if dias_temp_validos else np.nan,
                "clima_tmin_media_c": tmin.mean() if tmin.notna().any() else np.nan,
                "clima_fracao_dias_calor": divisao_segura(
                    int((tmax >= LIMIAR_DIA_CALOR_C).sum()), dias_temp_validos
                ),
                "clima_amplitude_media_c": (tmax - tmin).mean() if (tmax - tmin).notna().any() else np.nan,
            }
        )
    resultado = pd.DataFrame(linhas)
    if resultado.empty:
        raise ErroValidacao(
            "Clima: nenhum dado diario caiu dentro da janela do ciclo da safra. "
            "Verifique datas e o intervalo de anos."
        )
    return resultado


def verificar_janela_climatica(clima_estacao_ano):
    validar_colunas(
        clima_estacao_ano,
        ["data_maxima_utilizada", "data_minima_utilizada", "limite_do_ciclo", "inicio_do_ciclo"],
        "Clima por ciclo",
    )
    depois_do_fim = clima_estacao_ano["data_maxima_utilizada"] > clima_estacao_ano["limite_do_ciclo"]
    antes_do_inicio = clima_estacao_ano["data_minima_utilizada"] < clima_estacao_ano["inicio_do_ciclo"]
    violacoes = depois_do_fim | antes_do_inicio
    if bool(violacoes.any()):
        raise ErroVazamento(
            f"{int(violacoes.sum())} registros climaticos usam datas fora da janela do ciclo da safra."
        )


def associar_clima_a_municipios(pareamento, clima_estacao_ano, config):
    validar_colunas(pareamento, ["codigo_municipio", "codigo_estacao", "distancia_km", "ordem"], "Pareamento")
    validar_colunas(clima_estacao_ano, ["codigo_estacao", "ano_safra", "cobertura_clima"], "Clima por ciclo")
    utilizavel = clima_estacao_ano[clima_estacao_ano["cobertura_clima"] >= config.cobertura_minima]
    juntos = pareamento.merge(utilizavel, on="codigo_estacao", how="inner")
    anos_utilizaveis = juntos.groupby(["codigo_municipio", "codigo_estacao"]).agg(
        n_anos=("ano_safra", "nunique"), melhor_ordem=("ordem", "min")
    )
    anos_utilizaveis = anos_utilizaveis.reset_index()
    maximo_de_anos = anos_utilizaveis.groupby("codigo_municipio")["n_anos"].transform("max")
    elegiveis = anos_utilizaveis[anos_utilizaveis["n_anos"] >= FRACAO_MINIMA_ANOS_ESTACAO_PRINCIPAL * maximo_de_anos]
    principal = (
        elegiveis.sort_values(["codigo_municipio", "melhor_ordem"])
        .drop_duplicates("codigo_municipio")
        .set_index("codigo_municipio")["codigo_estacao"]
    )
    juntos["estacao_reserva"] = (juntos["codigo_estacao"] != juntos["codigo_municipio"].map(principal)).astype(int)
    juntos = juntos.sort_values(["codigo_municipio", "ano_safra", "estacao_reserva", "ordem"])
    escolhido = juntos.drop_duplicates(subset=["codigo_municipio", "ano_safra"], keep="first")
    escolhido = escolhido.rename(
        columns={
            "ano_safra": "ano",
            "codigo_estacao": "codigo_estacao_usada",
            "distancia_km": "distancia_estacao_km",
        }
    )
    colunas = [
        "codigo_municipio",
        "ano",
        "codigo_estacao_usada",
        "distancia_estacao_km",
        "cobertura_clima",
        "estacao_reserva",
    ] + COLUNAS_CLIMA
    return escolhido[colunas].reset_index(drop=True)
