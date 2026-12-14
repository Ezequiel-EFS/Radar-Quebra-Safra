import numpy as np
import pandas as pd

from src import ErroValidacao, ErroVazamento
from src.limpeza_e_pareamento import COLUNAS_CLIMA, validar_colunas

COLUNA_ALVO = "rendimento_kgha"

COLUNAS_ANOMALIA = [f"{coluna}_anomalia" for coluna in COLUNAS_CLIMA]

COLUNAS_PREDITORAS = (
    ["latitude", "longitude", "distancia_estacao_km"]
    + ["rendimento_lag", "rendimento_media_3a", "rendimento_desvio_3a", "area_colhida_lag", "area_plantada_lag"]
    + COLUNAS_CLIMA
    + COLUNAS_ANOMALIA
)

COLUNAS_CHAVE = ["codigo_municipio", "ano"]


def montar_base_bruta(pam_limpo, clima_municipio, municipios, config):
    validar_colunas(pam_limpo, COLUNAS_CHAVE + [COLUNA_ALVO, "area_colhida_ha", "area_plantada_ha"], "PAM limpo")
    validar_colunas(clima_municipio, COLUNAS_CHAVE + ["distancia_estacao_km"] + COLUNAS_CLIMA, "Clima por municipio")
    validar_colunas(municipios, ["codigo_municipio", "latitude", "longitude"], "Municipios")
    codigos = sorted(pam_limpo["codigo_municipio"].unique())
    anos = list(range(config.ano_inicio, config.ano_fim + 1))
    grade = pd.MultiIndex.from_product([codigos, anos], names=COLUNAS_CHAVE).to_frame(index=False)
    base = grade.merge(pam_limpo, on=COLUNAS_CHAVE, how="left")
    base = base.merge(
        clima_municipio[COLUNAS_CHAVE + ["distancia_estacao_km", "cobertura_clima"] + COLUNAS_CLIMA],
        on=COLUNAS_CHAVE,
        how="left",
    )
    base = base.merge(municipios[["codigo_municipio", "latitude", "longitude"]], on="codigo_municipio", how="left")
    return base.sort_values(COLUNAS_CHAVE).reset_index(drop=True)


def gerar_variaveis(base_bruta, config):
    validar_colunas(
        base_bruta,
        COLUNAS_CHAVE + [COLUNA_ALVO, "area_colhida_ha", "area_plantada_ha", "latitude", "longitude"] + COLUNAS_CLIMA,
        "Base bruta",
    )
    defasagem = config.defasagem_publicacao_anos
    base = base_bruta.sort_values(COLUNAS_CHAVE).reset_index(drop=True).copy()
    contagem_por_municipio = base.groupby("codigo_municipio")["ano"].agg(["count", "min", "max"])
    contiguo = (contagem_por_municipio["max"] - contagem_por_municipio["min"] + 1) == contagem_por_municipio["count"]
    if not bool(contiguo.all()):
        raise ErroValidacao("Base bruta precisa ter grade anual completa por municipio para defasagens corretas.")
    por_municipio = base.groupby("codigo_municipio", sort=False)
    rendimento_defasado = por_municipio[COLUNA_ALVO].shift(defasagem)
    base["rendimento_lag"] = rendimento_defasado
    agrupado_defasado = rendimento_defasado.groupby(base["codigo_municipio"], sort=False)
    base["rendimento_media_3a"] = agrupado_defasado.transform(lambda s: s.rolling(3, min_periods=1).mean())
    base["rendimento_desvio_3a"] = agrupado_defasado.transform(lambda s: s.rolling(3, min_periods=2).std())
    base["area_colhida_lag"] = por_municipio["area_colhida_ha"].shift(defasagem)
    base["area_plantada_lag"] = por_municipio["area_plantada_ha"].shift(defasagem)
    for coluna in COLUNAS_CLIMA:
        normal = por_municipio[coluna].transform(lambda s: s.shift(1).expanding(min_periods=3).mean())
        base[f"{coluna}_anomalia"] = base[coluna] - normal
    base["limiar_quebra_kgha"] = config.limiar_quebra * base["rendimento_media_3a"]
    quebra = (base[COLUNA_ALVO] < base["limiar_quebra_kgha"]).astype(float)
    base["quebra_real"] = quebra.where(base["limiar_quebra_kgha"].notna() & base[COLUNA_ALVO].notna())
    if "distancia_estacao_km" not in base.columns:
        base["distancia_estacao_km"] = np.nan
    base = base[base[COLUNA_ALVO].notna() & base["rendimento_media_3a"].notna()]
    return base.reset_index(drop=True)


def verificar_ausencia_de_vazamento(base_bruta, config, anos_de_corte):
    completa = gerar_variaveis(base_bruta, config)
    colunas_comparadas = COLUNAS_PREDITORAS + ["limiar_quebra_kgha"]
    for corte in anos_de_corte:
        truncada = gerar_variaveis(base_bruta[base_bruta["ano"] <= corte], config)
        referencia = completa[completa["ano"] <= corte]
        if len(truncada) != len(referencia):
            raise ErroVazamento(
                f"Corte em {corte}: numero de linhas difere ({len(truncada)} contra {len(referencia)}). "
                "Alguma variavel depende de informacao futura."
            )
        juntos = truncada[COLUNAS_CHAVE + colunas_comparadas].merge(
            referencia[COLUNAS_CHAVE + colunas_comparadas], on=COLUNAS_CHAVE, suffixes=("_trunc", "_ref"), how="inner"
        )
        if len(juntos) != len(referencia):
            raise ErroVazamento(f"Corte em {corte}: chaves municipio/ano divergentes entre base truncada e completa.")
        for coluna in colunas_comparadas:
            iguais = np.allclose(
                juntos[f"{coluna}_trunc"].to_numpy(dtype=float),
                juntos[f"{coluna}_ref"].to_numpy(dtype=float),
                equal_nan=True,
                rtol=1e-9,
                atol=1e-9,
            )
            if not iguais:
                raise ErroVazamento(
                    f"Corte em {corte}: a variavel '{coluna}' muda quando dados futuros sao removidos. "
                    "Isso indica vazamento temporal."
                )
    return True


def dividir_cronologicamente(base, config):
    validar_colunas(base, COLUNAS_CHAVE + [COLUNA_ALVO], "Base consolidada")
    anos = sorted(int(ano) for ano in base["ano"].unique())
    reservado = config.anos_teste + config.anos_validacao
    if len(anos) <= reservado + 3:
        raise ErroValidacao(
            f"Anos disponiveis ({len(anos)}) insuficientes para {config.anos_teste} de teste, "
            f"{config.anos_validacao} de validacao e treino minimo."
        )
    anos_teste = anos[-config.anos_teste :]
    anos_validacao = anos[-reservado : -config.anos_teste]
    anos_treino = anos[:-reservado]
    treino = base[base["ano"].isin(anos_treino)].reset_index(drop=True)
    validacao = base[base["ano"].isin(anos_validacao)].reset_index(drop=True)
    teste = base[base["ano"].isin(anos_teste)].reset_index(drop=True)
    verificar_ordem_cronologica(treino, validacao, teste)
    return treino, validacao, teste


def verificar_ordem_cronologica(treino, validacao, teste):
    for nome, quadro in (("treino", treino), ("validacao", validacao), ("teste", teste)):
        if quadro.empty:
            raise ErroValidacao(f"Particao '{nome}' vazia apos a divisao cronologica.")
    if not (treino["ano"].max() < validacao["ano"].min() and validacao["ano"].max() < teste["ano"].min()):
        raise ErroVazamento("Particoes nao respeitam a ordem cronologica treino < validacao < teste.")
