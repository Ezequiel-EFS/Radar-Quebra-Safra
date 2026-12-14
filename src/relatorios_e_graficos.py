import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from src.features_sem_vazamento import COLUNA_ALVO, COLUNAS_ANOMALIA, COLUNAS_PREDITORAS
from src.limpeza_e_pareamento import COLUNAS_CLIMA
from src.limpeza_e_pareamento import COLUNAS_CLIMA
from src.selecao_e_optuna import MODELO_REFERENCIA, prever_com_retreino_anual
from src.treino_e_avaliacao import metricas_de_alerta


def formatar_numero(valor, casas=2):
    if valor is None:
        return "n/d"
    try:
        numero = float(valor)
    except (TypeError, ValueError):
        return str(valor)
    if not np.isfinite(numero):
        return "n/d"
    return f"{numero:.{casas}f}"


def tabela_markdown(quadro, casas=2):
    if quadro is None or len(quadro) == 0:
        return "(sem dados)"
    quadro = quadro.astype(object)
    colunas = list(quadro.columns)
    linhas = ["| " + " | ".join(str(c) for c in colunas) + " |", "|" + "|".join(["---"] * len(colunas)) + "|"]
    for _, registro in quadro.iterrows():
        celulas = []
        for coluna in colunas:
            valor = registro[coluna]
            if isinstance(valor, (float, np.floating)):
                celulas.append(formatar_numero(valor, casas))
            else:
                celulas.append(str(valor))
        linhas.append("| " + " | ".join(celulas) + " |")
    return "\n".join(linhas)


def salvar_figura(figura, caminho):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    figura.tight_layout()
    figura.savefig(caminho, dpi=130)
    plt.close(figura)
    return caminho


def aviso_clima(origem_clima):
    if origem_clima == "sintetico_apenas_teste":
        return (
            "> AVISO: os dados meteorologicos desta execucao sao SINTETICOS e servem apenas para teste tecnico "
            "do pipeline. As metricas climaticas e de desempenho nao tem validade cientifica.\n\n"
        )
    return ""


def plotar_forest_diferencas(comparacao, caminho):
    quadro = comparacao.reset_index(drop=True)
    figura, eixo = plt.subplots(figsize=(7, 1.2 + 0.8 * len(quadro)))
    posicoes = np.arange(len(quadro))
    medias = quadro["diferenca_media_erro_abs_kgha"].to_numpy(dtype=float)
    inferior = medias - quadro["ic95_inferior"].to_numpy(dtype=float)
    superior = quadro["ic95_superior"].to_numpy(dtype=float) - medias
    eixo.errorbar(medias, posicoes, xerr=[inferior, superior], fmt="o", capsize=4)
    eixo.axvline(0.0, color="red", linestyle="--")
    eixo.set_yticks(posicoes)
    eixo.set_yticklabels(quadro["modelo"])
    eixo.set_xlabel("Diferenca do erro absoluto medio contra o baseline (kg/ha)\nNegativo = modelo melhor")
    eixo.set_title("Diferenca contra o baseline com intervalo de 95 por cento")
    salvar_figura(figura, caminho)


def plotar_distribuicao_erros(previsoes, caminho):
    nomes = list(previsoes["modelo"].unique())
    dados = [previsoes.loc[previsoes["modelo"] == nome, "erro_absoluto"].to_numpy() for nome in nomes]
    figura, eixo = plt.subplots(figsize=(8, 4.5))
    eixo.boxplot(dados, tick_labels=nomes, showfliers=False, showmeans=True)
    eixo.set_ylabel("Erro absoluto (kg/ha)")
    eixo.set_title("Distribuicao do erro por modelo (validacao walk-forward)")
    eixo.tick_params(axis="x", rotation=15)
    salvar_figura(figura, caminho)


def plotar_rmse_por_dobra(previsoes, caminho):
    nomes = list(previsoes["modelo"].unique())
    anos = sorted(previsoes["ano"].unique())
    figura, eixo = plt.subplots(figsize=(8, 4.5))
    largura = 0.8 / len(nomes)
    for indice, nome in enumerate(nomes):
        valores = []
        for ano in anos:
            grupo = previsoes[(previsoes["modelo"] == nome) & (previsoes["ano"] == ano)]
            valores.append(float(np.sqrt(grupo["erro_quadratico"].mean())) if len(grupo) else np.nan)
        eixo.bar(np.arange(len(anos)) + indice * largura, valores, width=largura, label=nome)
    eixo.set_xticks(np.arange(len(anos)) + 0.4 - largura / 2)
    eixo.set_xticklabels([str(a) for a in anos])
    eixo.set_ylabel("Raiz do erro quadratico medio (kg/ha)")
    eixo.set_title("Erro por ano de validacao")
    eixo.legend(fontsize=8)
    salvar_figura(figura, caminho)


def plotar_curva_aprendizado(curva, caminho):
    figura, eixo = plt.subplots(figsize=(7, 4.5))
    eixo.plot(curva["n_anos_treino"], curva["rmse_treino_in_sample"], marker="o", linestyle=":", label="treino (in-sample, so referencia)")
    eixo.plot(curva["n_anos_treino"], curva["rmse_validacao"], marker="o", label="validacao (fora da amostra)")
    desvio = curva["desvio_validacao"].fillna(0.0)
    eixo.fill_between(
        curva["n_anos_treino"], curva["rmse_validacao"] - desvio, curva["rmse_validacao"] + desvio, alpha=0.2
    )
    if "rmse_baseline_validacao" in curva.columns:
        eixo.axhline(float(curva["rmse_baseline_validacao"].iloc[0]), color="gray", linestyle="--", label="baseline na validacao")
    eixo.set_xlabel("Numero de anos usados no treino (iguais em todas as dobras)")
    eixo.set_ylabel("Raiz do erro quadratico medio (kg/ha)")
    eixo.set_title("Curva de aprendizado")
    eixo.legend(fontsize=8)
    salvar_figura(figura, caminho)


def diagnosticar_curva(curva):
    if curva is None or len(curva) < 2:
        return "Curva com poucos pontos: nao foi possivel diagnosticar."
    primeiro = curva.iloc[0]
    ultimo = curva.iloc[-1]
    melhor_ponto = curva.loc[curva["rmse_validacao"].idxmin()]
    frases = [
        "O erro de treino e calculado nos proprios dados ajustados (in-sample): ele e sempre otimista, principalmente em Random Forest, "
        "e por isso NAO e usado para afirmar sobreajuste. O diagnostico abaixo usa apenas o erro de validacao, nas mesmas dobras em todos os pontos."
    ]
    variacao = (float(ultimo["rmse_validacao"]) - float(primeiro["rmse_validacao"])) / float(primeiro["rmse_validacao"])
    if variacao < -0.03:
        frases.append(f"O erro de validacao cai {abs(variacao):.0%} ao usar mais anos: mais historico ajuda.")
    elif variacao > 0.03:
        frases.append(
            f"O erro de validacao SOBE {variacao:.0%} ao usar mais anos: anos antigos podem estar prejudicando (mudanca de regime) ou o modelo sobreajusta."
        )
    else:
        frases.append("O erro de validacao ficou praticamente estavel: mais anos antigos trazem pouco ganho.")
    if int(melhor_ponto["n_anos_treino"]) < int(ultimo["n_anos_treino"]):
        frases.append(f"O menor erro ocorre com {int(melhor_ponto['n_anos_treino'])} anos, nao com o maximo.")
    if "rmse_baseline_validacao" in curva.columns:
        baseline = float(ultimo["rmse_baseline_validacao"])
        if float(ultimo["rmse_validacao"]) >= baseline:
            frases.append(
                "Mesmo com todos os anos, o modelo NAO supera o baseline na validacao: o problema e falta de sinal nas variaveis, nao falta de dados."
            )
        else:
            frases.append("Com todos os anos, o modelo fica abaixo do erro do baseline na validacao.")
    desvio = float(ultimo["desvio_validacao"]) if np.isfinite(ultimo["desvio_validacao"]) else 0.0
    frases.append(f"A variacao entre dobras no ultimo ponto e de {desvio:.0f} kg/ha, entao a curva e ruidosa com poucas dobras.")
    return " ".join(frases)


def analisar_qualidade_da_serie(dados):
    pivo = dados.pivot_table(index="ano", columns="codigo_municipio", values=COLUNA_ALVO)
    anos_por_municipio = dados.groupby("codigo_municipio")["ano"].count()
    municipios_por_ano = dados.groupby("ano")["codigo_municipio"].nunique()
    autocorrelacoes = []
    for coluna in pivo.columns:
        serie = pivo[coluna].dropna()
        if len(serie) >= 6:
            autocorrelacoes.append(float(serie.autocorr(lag=1)))
    por_municipio = dados.groupby("codigo_municipio")[COLUNA_ALVO].agg(["mean", "std"]).dropna()
    heterocedasticidade = float(por_municipio["mean"].corr(por_municipio["std"], method="spearman")) if len(por_municipio) > 5 else np.nan
    razao = dados[COLUNA_ALVO] / dados["rendimento_media_3a"]
    colunas_vif = [c for c in COLUNAS_CLIMA if dados[c].notna().sum() > 50]
    matriz = dados[colunas_vif].dropna()
    vifs = []
    if len(matriz) > 50 and len(colunas_vif) > 2:
        padronizada = (matriz - matriz.mean()) / matriz.std().replace(0, 1)
        for coluna in colunas_vif:
            outras = padronizada.drop(columns=[coluna]).to_numpy()
            alvo = padronizada[coluna].to_numpy()
            coeficientes, *_ = np.linalg.lstsq(outras, alvo, rcond=None)
            residuo = alvo - outras @ coeficientes
            r2 = 1.0 - float(np.sum(residuo**2)) / float(np.sum(alvo**2))
            vifs.append({"variavel": coluna, "vif": 1.0 / max(1.0 - r2, 1e-9)})
    return {
        "municipios_por_ano": municipios_por_ano.reset_index().rename(columns={"codigo_municipio": "municipios"}),
        "anos_por_municipio_quantis": anos_por_municipio.quantile([0.1, 0.5, 0.9]).tolist(),
        "autocorrelacao_lag1_mediana": float(np.nanmedian(autocorrelacoes)) if autocorrelacoes else np.nan,
        "correlacao_media_desvio": heterocedasticidade,
        "proporcao_razao_extrema": float(((razao < 0.3) | (razao > 2.0)).mean()),
        "area_colhida_quantis": dados["area_colhida_lag"].quantile([0.1, 0.5, 0.9]).tolist(),
        "proporcao_perda_total": float((dados[COLUNA_ALVO] == 0).mean()),
        "vif": pd.DataFrame(vifs),
    }


def calcular_curva_limiar(observado, previsto, referencia, limiar_real, limiares):
    linhas = []
    for limiar in limiares:
        metricas = metricas_de_alerta(observado, previsto, referencia, limiar_real, limiar)
        linhas.append(metricas)
    return pd.DataFrame(linhas)


def plotar_curva_limiar(curva_validacao, curva_teste, limiar_real, limiar_otimo, caminho):
    figura, eixos = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)
    for eixo, coluna, titulo in ((eixos[0], "precisao", "Precisao"), (eixos[1], "revocacao", "Revocacao")):
        eixo.plot(curva_validacao["limiar_alerta"], curva_validacao[coluna], label="validacao (walk-forward)")
        eixo.plot(curva_teste["limiar_alerta"], curva_teste[coluna], linestyle="--", label="teste")
        eixo.axvline(limiar_real, color="gray", linestyle=":", label="limiar de quebra real")
        if limiar_otimo is not None:
            eixo.axvline(limiar_otimo, color="red", linestyle="-.", label="limiar de alerta escolhido na validacao")
        eixo.set_xlabel("Limiar de alerta (fracao da media historica)")
        eixo.set_ylabel(titulo)
        eixo.set_title(f"{titulo} contra o limiar de alerta")
        eixo.legend(fontsize=7)
    salvar_figura(figura, caminho)


def plotar_quadrantes_decisao(residuos, limiar, caminho):
    quadro = residuos[residuos["rendimento_media_3a"] > 0].copy()
    quadro["x"] = quadro["previsto"] / quadro["rendimento_media_3a"]
    quadro["y"] = quadro["observado"] / quadro["rendimento_media_3a"]
    real = quadro["y"] < limiar
    alerta = quadro["x"] < limiar
    classes = [
        ("acerto: quebra detectada", real & alerta, "tab:green"),
        ("alarme falso", ~real & alerta, "tab:orange"),
        ("quebra nao detectada", real & ~alerta, "tab:red"),
        ("acerto: sem quebra", ~real & ~alerta, "lightgray"),
    ]
    figura, eixo = plt.subplots(figsize=(7, 6.5))
    for nome, mascara, cor in classes:
        eixo.scatter(quadro.loc[mascara, "x"], quadro.loc[mascara, "y"], s=9, alpha=0.6, color=cor, label=f"{nome} ({int(mascara.sum())})")
    eixo.axvline(limiar, color="black", linestyle="--")
    eixo.axhline(limiar, color="black", linestyle="--")
    eixo.set_xlim(0.2, 2.0)
    eixo.set_ylim(0.0, 2.2)
    eixo.set_xlabel("Previsto dividido pela media historica")
    eixo.set_ylabel("Observado dividido pela media historica")
    eixo.set_title("Fronteira de decisao do alerta de quebra (teste)")
    eixo.legend(fontsize=8, loc="upper right")
    salvar_figura(figura, caminho)


def plotar_fronteira_2d(treino_final, teste, config, caminho):
    candidatas = [coluna for coluna in COLUNAS_ANOMALIA if coluna in treino_final.columns]
    base = treino_final[candidatas + ["quebra_real"]].dropna(subset=["quebra_real"])
    if base["quebra_real"].nunique() < 2 or len(base) < 50:
        return None
    forca = {}
    for coluna in candidatas:
        par = base[[coluna, "quebra_real"]].dropna()
        if len(par) > 30 and par[coluna].nunique() > 1:
            forca[coluna] = abs(float(par[coluna].corr(par["quebra_real"], method="spearman")))
    escolhidas = [c for c, _ in sorted(forca.items(), key=lambda item: -item[1] if np.isfinite(item[1]) else 0)[:2]]
    if len(escolhidas) < 2:
        return None
    classificador = HistGradientBoostingClassifier(max_depth=3, max_iter=100, random_state=config.semente)
    classificador.fit(base[escolhidas], base["quebra_real"].astype(int))
    primeiro = np.nanpercentile(base[escolhidas[0]], [1, 99])
    segundo = np.nanpercentile(base[escolhidas[1]], [1, 99])
    grade_x, grade_y = np.meshgrid(np.linspace(primeiro[0], primeiro[1], 200), np.linspace(segundo[0], segundo[1], 200))
    pontos = pd.DataFrame({escolhidas[0]: grade_x.ravel(), escolhidas[1]: grade_y.ravel()})
    probabilidade = classificador.predict_proba(pontos)[:, 1].reshape(grade_x.shape)
    figura, eixo = plt.subplots(figsize=(7.5, 6))
    mapa = eixo.contourf(grade_x, grade_y, probabilidade, levels=20, cmap="RdYlGn_r", alpha=0.75)
    eixo.contour(grade_x, grade_y, probabilidade, levels=[0.5], colors="black", linewidths=2)
    figura.colorbar(mapa, ax=eixo, label="Probabilidade estimada de quebra")
    teste_valido = teste[escolhidas + ["quebra_real"]].dropna()
    if len(teste_valido) > 600:
        teste_valido = teste_valido.sample(600, random_state=config.semente)
    eixo.scatter(
        teste_valido[escolhidas[0]], teste_valido[escolhidas[1]], c=teste_valido["quebra_real"], cmap="coolwarm", edgecolor="k", s=14
    )
    eixo.set_xlabel(escolhidas[0])
    eixo.set_ylabel(escolhidas[1])
    eixo.set_title("Fronteira de decisao ilustrativa (2 variaveis climaticas)")
    salvar_figura(figura, caminho)
    auc = np.nan
    avaliacao = teste[escolhidas + ["quebra_real"]].dropna(subset=["quebra_real"])
    if avaliacao["quebra_real"].nunique() == 2:
        auc = float(roc_auc_score(avaliacao["quebra_real"].astype(int), classificador.predict_proba(avaliacao[escolhidas])[:, 1]))
    return {"variaveis": escolhidas, "auc_teste": auc}


def plotar_qqplot(residuos, caminho):
    figura, eixo = plt.subplots(figsize=(6, 6))
    stats.probplot(residuos["residuo"].dropna(), dist="norm", plot=eixo)
    eixo.set_title("Teste: grafico quantil-quantil dos residuos")
    salvar_figura(figura, caminho)


def plotar_correlacao_clima(treino, caminho):
    matriz = treino[COLUNAS_CLIMA].corr(method="spearman")
    figura, eixo = plt.subplots(figsize=(8, 7))
    imagem = eixo.imshow(matriz.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm")
    eixo.set_xticks(range(len(matriz.columns)))
    eixo.set_yticks(range(len(matriz.columns)))
    eixo.set_xticklabels(matriz.columns, rotation=60, ha="right", fontsize=8)
    eixo.set_yticklabels(matriz.columns, fontsize=8)
    for linha in range(len(matriz)):
        for coluna in range(len(matriz)):
            eixo.text(coluna, linha, f"{matriz.iloc[linha, coluna]:.2f}", ha="center", va="center", fontsize=7)
    figura.colorbar(imagem, ax=eixo)
    eixo.set_title("Correlacao de Spearman entre variaveis climaticas (treino)")
    salvar_figura(figura, caminho)


def redigir_veredito(resultado_teste, config, origem_clima):
    nome = resultado_teste["nome_modelo"]
    diferenca = resultado_teste["diferenca_vs_baseline_teste"]
    codigo = resultado_teste["veredito"]
    faixa = (
        f"diferenca media do erro absoluto de {formatar_numero(diferenca['estimativa'])} kg/ha "
        f"(intervalo de 95 por cento de {formatar_numero(diferenca['ic95_inferior'])} a {formatar_numero(diferenca['ic95_superior'])})"
    )
    if codigo == "supera_baseline":
        texto = f"O modelo **{nome}** supera a referencia ({resultado_teste['modelo_referencia']}) no teste: {faixa}. O intervalo reamostra anos inteiros e fica inteiramente abaixo de zero. Ele e o recomendado."
    elif codigo == "equivalente_ao_baseline":
        texto = (
            f"O modelo **{nome}** NAO e estatisticamente melhor que a referencia no teste: {faixa}. "
            "O intervalo, que reamostra anos inteiros, inclui zero. Ausencia de evidencia nao prova equivalencia, mas na pratica a referencia entrega desempenho comparavel com muito menos complexidade."
        )
    elif codigo == "pior_que_baseline":
        texto = (
            f"O modelo **{nome}** e PIOR que a referencia no teste: {faixa}. "
            "Com estas variaveis, a referencia e a melhor opcao."
        )
    else:
        texto = "Nao foi possivel comparar estatisticamente o modelo com a referencia."
    if origem_clima == "sintetico_apenas_teste":
        texto += " ATENCAO: o clima desta execucao e sintetico, entao este veredito nao vale para a realidade."
    return texto


def gerar_eda_treino(treino, config, origem_clima):
    pasta_figuras = config.caminho("reports", "figures")
    dados = treino.copy()
    dados["razao_rendimento_historico"] = dados[COLUNA_ALVO] / dados["rendimento_media_3a"]
    por_ano = dados.groupby("ano")[COLUNA_ALVO].describe(percentiles=[0.25, 0.5, 0.75])

    figura, eixo = plt.subplots(figsize=(8, 4.5))
    eixo.plot(por_ano.index, por_ano["50%"], marker="o", label="mediana")
    eixo.fill_between(por_ano.index, por_ano["25%"], por_ano["75%"], alpha=0.25, label="quartis 25 a 75")
    eixo.set_xlabel("Ano da safra")
    eixo.set_ylabel("Rendimento (kg/ha)")
    eixo.set_title("Rendimento municipal por ano (treino)")
    eixo.legend()
    salvar_figura(figura, pasta_figuras / "01_rendimento_por_ano_treino.png")

    figura, eixo = plt.subplots(figsize=(7, 4.5))
    eixo.hist(dados[COLUNA_ALVO].dropna(), bins=40)
    eixo.set_xlabel("Rendimento (kg/ha)")
    eixo.set_ylabel("Frequencia")
    eixo.set_title("Distribuicao do rendimento (treino)")
    salvar_figura(figura, pasta_figuras / "02_distribuicao_rendimento_treino.png")

    ausentes = dados[COLUNAS_PREDITORAS].isna().mean().sort_values(ascending=False) * 100.0
    figura, eixo = plt.subplots(figsize=(8, 6))
    eixo.barh(ausentes.index[::-1], ausentes.values[::-1])
    eixo.set_xlabel("Valores ausentes (%)")
    eixo.set_title("Ausencia por variavel preditora (treino)")
    salvar_figura(figura, pasta_figuras / "03_valores_ausentes_treino.png")

    correlacoes = (
        dados[COLUNAS_PREDITORAS + [COLUNA_ALVO, "razao_rendimento_historico"]]
        .corr(method="spearman")[[COLUNA_ALVO, "razao_rendimento_historico"]]
        .drop(index=[COLUNA_ALVO, "razao_rendimento_historico"])
    )
    correlacoes = correlacoes.reindex(correlacoes[COLUNA_ALVO].abs().sort_values(ascending=False).index)
    figura, eixo = plt.subplots(figsize=(8, 7))
    posicoes = np.arange(len(correlacoes))
    eixo.barh(posicoes - 0.2, correlacoes[COLUNA_ALVO].values, height=0.4, label="rendimento")
    eixo.barh(posicoes + 0.2, correlacoes["razao_rendimento_historico"].values, height=0.4, label="razao ao historico")
    eixo.set_yticks(posicoes)
    eixo.set_yticklabels(correlacoes.index)
    eixo.invert_yaxis()
    eixo.set_xlabel("Correlacao de Spearman")
    eixo.set_title("Correlacao das variaveis com o alvo (treino)")
    eixo.legend()
    salvar_figura(figura, pasta_figuras / "04_correlacao_spearman_treino.png")

    figura, eixo = plt.subplots(figsize=(7, 4.5))
    base_dispersao = dados[["clima_precip_total_mm_anomalia", "razao_rendimento_historico"]].dropna()
    eixo.scatter(
        base_dispersao["clima_precip_total_mm_anomalia"], base_dispersao["razao_rendimento_historico"], s=8, alpha=0.4
    )
    eixo.axhline(config.limiar_quebra, color="red", linestyle="--", label="limiar de quebra")
    eixo.set_xlabel("Anomalia da chuva do ciclo (mm)")
    eixo.set_ylabel("Rendimento dividido pela media historica")
    eixo.set_title("Chuva e rendimento relativo (treino)")
    eixo.legend()
    salvar_figura(figura, pasta_figuras / "05_anomalia_chuva_vs_razao_treino.png")

    plotar_correlacao_clima(dados, pasta_figuras / "20_correlacao_entre_variaveis_climaticas_treino.png")

    descritivas = dados[[COLUNA_ALVO, "area_colhida_lag", "clima_precip_total_mm", "clima_tmax_media_c", "clima_dias_secos_max"]].describe().T
    descritivas = descritivas.reset_index().rename(columns={"index": "variavel"})
    prevalencia = dados["quebra_real"].mean()
    taxa_por_ano = dados.groupby("ano")["quebra_real"].mean().reset_index().rename(columns={"quebra_real": "taxa_quebra"})
    tabela_ausentes = ausentes.head(10).reset_index()
    tabela_ausentes.columns = ["variavel", "ausentes_pct"]
    tabela_correlacao = correlacoes.head(10).reset_index().rename(
        columns={"index": "variavel", COLUNA_ALVO: "spearman_rendimento", "razao_rendimento_historico": "spearman_razao"}
    )
    cobertura = dados["cobertura_clima"].mean() if "cobertura_clima" in dados.columns else np.nan
    qualidade = analisar_qualidade_da_serie(dados)
    q_area = qualidade["area_colhida_quantis"]
    q_anos = qualidade["anos_por_municipio_quantis"]

    texto = f"""# Relatorio de Analise Exploratoria (somente treino)

{aviso_clima(origem_clima)}Cultura: {config.cultura}. UF: {config.uf.upper()}. Origem do clima: {origem_clima}.

Esta analise usa exclusivamente o conjunto de treino. Os conjuntos de validacao e de teste nao foram abertos.

## Escopo dos dados

- Anos do treino: {int(dados['ano'].min())} a {int(dados['ano'].max())}.
- Observacoes municipio-ano: {len(dados)}.
- Municipios distintos: {dados['codigo_municipio'].nunique()}.
- Rendimento medio: {formatar_numero(dados[COLUNA_ALVO].mean())} kg/ha. Mediana: {formatar_numero(dados[COLUNA_ALVO].median())} kg/ha.
- Cobertura media dos dados climaticos nas janelas de ciclo: {formatar_numero(cobertura, 3)}.

## Estatisticas descritivas

{tabela_markdown(descritivas)}

## Evolucao temporal do rendimento

O rendimento por ano mostra tendencia e dispersao entre municipios. A figura `figures/01_rendimento_por_ano_treino.png` apresenta a mediana e os quartis. Como existe tendencia tecnologica, o modelo usa defasagens e medias historicas do proprio municipio em vez de depender do nivel absoluto do ano.

![Rendimento por ano](figures/01_rendimento_por_ano_treino.png)

![Distribuicao do rendimento](figures/02_distribuicao_rendimento_treino.png)

## Quebra de safra no treino

Definicao: quebra ocorre quando o rendimento do ano fica abaixo de {config.limiar_quebra:.0%} da media dos tres anos mais recentes JA PUBLICADOS, isto e, os anos t menos {config.defasagem_publicacao_anos}, t menos {config.defasagem_publicacao_anos + 1} e t menos {config.defasagem_publicacao_anos + 2} (defasagem de publicacao da PAM).

- Prevalencia de quebra no treino: {formatar_numero(prevalencia * 100, 1)} por cento das observacoes.

{tabela_markdown(taxa_por_ano, 3)}

## Valores ausentes

As dez variaveis com maior ausencia (a imputacao por mediana e feita apenas dentro de cada pipeline, ajustada somente nos dados de treino de cada dobra):

{tabela_markdown(tabela_ausentes)}

![Valores ausentes](figures/03_valores_ausentes_treino.png)

## Associacoes com o alvo

Correlacao de Spearman calculada apenas no treino. A coluna de razao compara o rendimento ao historico do municipio, o que isola o efeito do clima da diferenca de nivel entre municipios.

{tabela_markdown(tabela_correlacao, 3)}

![Correlacao](figures/04_correlacao_spearman_treino.png)

![Chuva e razao](figures/05_anomalia_chuva_vs_razao_treino.png)

Correlacao entre as proprias variaveis climaticas (identifica redundancia entre elas):

![Correlacao entre variaveis climaticas](figures/20_correlacao_entre_variaveis_climaticas_treino.png)

## Qualidade e estrutura da serie

- Painel desbalanceado: cada municipio tem de {formatar_numero(q_anos[0], 0)} a {formatar_numero(q_anos[2], 0)} anos de dados (quantis 10 e 90, mediana {formatar_numero(q_anos[1], 0)}). Municipios entram e saem conforme passam a plantar.
- Area colhida defasada (ha), quantis 10, 50 e 90: {formatar_numero(q_area[0], 0)}, {formatar_numero(q_area[1], 0)} e {formatar_numero(q_area[2], 0)}. Municipios pequenos tem rendimento ruidoso; as metricas ponderadas por area estao no relatorio de comparacao.
- Autocorrelacao de ordem 1 do rendimento dentro do municipio (mediana): {formatar_numero(qualidade['autocorrelacao_lag1_mediana'], 3)}. Valores altos indicam tendencia ou persistencia; a serie nao e estacionaria em nivel.
- Correlacao de Spearman entre a media e o desvio padrao municipais: {formatar_numero(qualidade['correlacao_media_desvio'], 3)}. Valor positivo indica heterocedasticidade (variancia cresce com o nivel), o que justifica modelar a razao ao historico.
- Proporcao de observacoes com razao ao historico fora de 0,3 a 2,0 (possiveis outliers): {qualidade['proporcao_razao_extrema']:.1%}. Perdas totais (rendimento zero com area plantada): {qualidade['proporcao_perda_total']:.1%}.

Municipios por ano no treino:

{tabela_markdown(qualidade['municipios_por_ano'], 0)}

Multicolinearidade entre as variaveis climaticas (fator de inflacao da variancia; acima de 5 ou 10 indica redundancia forte):

{tabela_markdown(qualidade['vif'], 2)}

## Observacoes e cuidados

- Todas as variaveis defasadas do alvo usam deslocamento de {config.defasagem_publicacao_anos} ano(s), refletindo a data de publicacao da PAM.
- As anomalias climaticas usam normais calculadas apenas com anos anteriores ao da observacao.
- Nenhuma decisao de modelagem foi tomada olhando validacao ou teste.
"""
    caminho = config.caminho("reports", "relatorio_eda.md")
    caminho.write_text(texto, encoding="utf-8")
    return caminho


def gerar_relatorio_comparacao(resultado_selecao, config, origem_clima):
    pasta_figuras = config.caminho("reports", "figures")
    metricas = resultado_selecao["metricas_walk_forward"]
    comparacao_baseline = resultado_selecao["comparacao_com_baseline"]
    comparacao_candidatos = resultado_selecao["comparacao_entre_candidatos"]
    tentativas = resultado_selecao["tentativas_optuna"]

    figura, eixo = plt.subplots(figsize=(7, 4))
    eixo.bar(metricas["modelo"], metricas["mae_kgha"])
    eixo.set_ylabel("Erro absoluto medio (kg/ha)")
    eixo.set_title("Validacao walk-forward: erro por modelo")
    eixo.tick_params(axis="x", rotation=20)
    salvar_figura(figura, pasta_figuras / "06_comparacao_modelos_walk_forward.png")

    if not tentativas.empty:
        figura, eixo = plt.subplots(figsize=(7, 4))
        ordenadas = tentativas.sort_values("number")
        eixo.plot(ordenadas["number"], ordenadas["value"].cummin(), marker="o")
        eixo.set_xlabel("Tentativa do Optuna")
        eixo.set_ylabel("Menor erro quadratico medio (raiz) ate o momento")
        eixo.set_title("Convergencia da otimizacao")
        salvar_figura(figura, pasta_figuras / "07_convergencia_optuna.png")

    previsoes_wf = resultado_selecao["previsoes_walk_forward"]
    plotar_forest_diferencas(comparacao_baseline, pasta_figuras / "08_forest_diferenca_vs_baseline.png")
    plotar_distribuicao_erros(previsoes_wf, pasta_figuras / "09_distribuicao_erro_por_modelo.png")
    plotar_rmse_por_dobra(previsoes_wf, pasta_figuras / "15_rmse_por_dobra_walk_forward.png")
    curva = resultado_selecao["curva_aprendizado"]
    plotar_curva_aprendizado(curva, pasta_figuras / "14_curva_de_aprendizado_treino_validacao.png")
    diagnostico_curva = diagnosticar_curva(curva)
    resumo = resultado_selecao["resumo_otimizacao"]
    ablacao = resultado_selecao["ablacao_clima"]
    parametros = resultado_selecao["parametros_otimizados"]
    texto_parametros = "\n".join(f"- {chave}: {valor}" for chave, valor in parametros.items()) or "- parametros padrao do modelo"
    texto = f"""# Comparacao Estatistica de Modelos

{aviso_clima(origem_clima)}Origem do clima: {origem_clima}. Cultura: {config.cultura}. UF: {config.uf.upper()}.

## Protocolo

- Validacao walk-forward com retreino anual: para cada ano de validacao {resultado_selecao['anos_validacao']}, o modelo e ajustado somente com anos ate (ano de validacao menos {config.defasagem_publicacao_anos}) e avaliado naquele ano. Nao ha embaralhamento aleatorio. O teste usa exatamente o mesmo protocolo, entao validacao e teste sao comparaveis.
- Alvo de modelagem: **{config.alvo_modelagem}**. Em "razao", o modelo preve rendimento dividido pela media historica do municipio e a previsao e reconvertida para kg/ha; isso evita que arvores subestimem anos novos por nao extrapolarem a tendencia tecnologica.
- Baselines avaliados: media dos 3 anos publicados mais recentes, ultimo valor publicado e tendencia linear por municipio. A referencia usada nas comparacoes e o baseline de menor erro na validacao: **{resultado_selecao['modelo_referencia']}**.
- Imputacao, escalonamento e ajuste dos modelos ocorrem dentro de Pipelines treinados apenas nas linhas de treino de cada dobra.
- O conjunto de teste nao participou da selecao nem da otimizacao.
- Metrica de escolha e de otimizacao: erro absoluto medio fora da amostra (a mesma nos dois). A coluna ponderada pesa cada municipio pela area colhida, para que municipios pequenos e ruidosos nao dominem.

## Desempenho fora da amostra

{tabela_markdown(metricas)}

![Comparacao](figures/06_comparacao_modelos_walk_forward.png)

## Comparacao contra o baseline ({resultado_selecao['modelo_referencia']})

Diferenca media do erro absoluto (modelo menos baseline). Valores negativos indicam modelo melhor. O intervalo de 95 por cento vem de bootstrap que **reamostra anos inteiros** ({config.n_bootstrap} reamostragens), porque seca e geada atingem todos os municipios no mesmo ano e as observacoes de um ano nao sao independentes. Com poucos anos o intervalo e largo, e isso e honesto. As colunas `ic_por_municipio_*` mostram o intervalo que ignora essa dependencia (otimista, so informativo). `anos_em_que_supera` conta em quantos anos o modelo foi melhor. `skill_score_mse` e 1 menos o erro quadratico do modelo dividido pelo do baseline (positivo = melhor que o baseline; 0 = igual). O p do Wilcoxon e apenas informativo.

{tabela_markdown(comparacao_baseline, 4)}

## Comparacao entre candidatos

Referencia: modelo com menor erro absoluto medio ({resultado_selecao['modelo_menor_mae']}).

{tabela_markdown(comparacao_candidatos, 4)}

## Graficos da analise estatistica

Diferenca contra o baseline com intervalo de 95 por cento. Se a barra cruza a linha vermelha em zero, nao ha diferenca estatistica:

![Forest plot](figures/08_forest_diferenca_vs_baseline.png)

Distribuicao do erro absoluto por modelo (a caixa mostra os quartis, o triangulo a media):

![Distribuicao do erro](figures/09_distribuicao_erro_por_modelo.png)

Erro em cada ano de validacao (mostra se um modelo so ganha em um ano especifico):

![Erro por dobra](figures/15_rmse_por_dobra_walk_forward.png)

## Curva de aprendizado (treino contra validacao)

Para o modelo escolhido, o grafico mostra o erro de validacao conforme aumenta o numero de anos de treino. Todos os pontos usam as mesmas dobras. O erro de treino e in-sample e serve so de referencia.

![Curva de aprendizado](figures/14_curva_de_aprendizado_treino_validacao.png)

Diagnostico automatico: {diagnostico_curva}

{tabela_markdown(curva, 1)}

## Decisao

{resultado_selecao['justificativa']}

Modelo escolhido: **{resultado_selecao['modelo_escolhido']}**.

Regra de decisao definida antes dos resultados: escolher o candidato de menor erro absoluto medio; se um candidato mais simples for **comprovadamente equivalente** (teste de equivalencia TOST: o intervalo da diferenca, com nivel ajustado pelo numero de comparacoes, cabe inteiro dentro de mais ou menos {config.margem_equivalencia:.0%} do erro), preferir o mais simples. Nao basta o intervalo conter zero: isso e ausencia de evidencia, nao equivalencia.

## Otimizacao de hiperparametros (Optuna)

- Algoritmo de busca: TPE com semente {config.semente}. Tentativas: {config.n_trials}.
- Objetivo: erro absoluto medio (mesmo criterio da selecao) nas dobras de otimizacao {resumo['anos_otimizacao']}.
- Padrao nas dobras de otimizacao: {formatar_numero(resumo['mae_otimizacao_padrao'])} kg/ha. Melhor da busca: {formatar_numero(resumo['mae_otimizacao_otimizado'])} kg/ha (otimista, pois foi escolhido entre {config.n_trials} tentativas).
- Confirmacao fora da busca no ano {resumo['ano_confirmacao']}: padrao {formatar_numero(resumo['mae_confirmacao_padrao'])} kg/ha contra otimizado {formatar_numero(resumo['mae_confirmacao_otimizado'])} kg/ha.
- Parametros otimizados adotados: {"sim (venceram no ano de confirmacao)" if resultado_selecao['usou_parametros_otimizados'] else "nao (padrao mantido: a busca nao foi confirmada fora das dobras usadas para otimizar)"}.

Hiperparametros finais:

{texto_parametros}

## Ablacao: o clima ajuda?

Mesmo modelo e mesmos parametros, com e sem as variaveis climaticas (somente historico do rendimento e localizacao). Diferenca negativa em `diferenca_media_erro_abs_kgha` significa que o clima reduz o erro.

{tabela_markdown(ablacao['metricas'], 2)}

{tabela_markdown(ablacao['comparacao'], 3)}

## Aviso

A validacao e usada para escolher o modelo, os parametros e a referencia, entao seus numeros sao otimistas. A medida de generalizacao e o teste, que deve ser consultado uma unica vez por decisao de modelagem; o registro de consultas esta em `models/registro_avaliacoes_teste.jsonl`.
"""
    caminho = config.caminho("reports", "comparacao_estatistica_modelos.md")
    caminho.write_text(texto, encoding="utf-8")
    return caminho


def gerar_relatorio_final(resultado_selecao, resultado_teste, config, origem_clima):
    pasta_figuras = config.caminho("reports", "figures")
    residuos = resultado_teste["residuos"]

    figura, eixo = plt.subplots(figsize=(6, 6))
    eixo.scatter(residuos["observado"], residuos["previsto"], s=8, alpha=0.4)
    limite_inferior = float(min(residuos["observado"].min(), residuos["previsto"].min()))
    limite_superior = float(max(residuos["observado"].max(), residuos["previsto"].max()))
    eixo.plot([limite_inferior, limite_superior], [limite_inferior, limite_superior], color="red", linestyle="--")
    eixo.set_xlabel("Observado (kg/ha)")
    eixo.set_ylabel("Previsto (kg/ha)")
    eixo.set_title("Teste: previsto contra observado")
    salvar_figura(figura, pasta_figuras / "10_teste_previsto_vs_observado.png")

    figura, eixo = plt.subplots(figsize=(7, 4.5))
    eixo.hist(residuos["residuo"], bins=40)
    eixo.axvline(0.0, color="red", linestyle="--")
    eixo.set_xlabel("Residuo (observado menos previsto, kg/ha)")
    eixo.set_ylabel("Frequencia")
    eixo.set_title("Teste: distribuicao dos residuos")
    salvar_figura(figura, pasta_figuras / "11_teste_residuos_histograma.png")

    figura, eixo = plt.subplots(figsize=(7, 4.5))
    eixo.scatter(residuos["previsto"], residuos["residuo"], s=8, alpha=0.4)
    eixo.axhline(0.0, color="red", linestyle="--")
    eixo.set_xlabel("Previsto (kg/ha)")
    eixo.set_ylabel("Residuo (kg/ha)")
    eixo.set_title("Teste: residuo contra previsto")
    salvar_figura(figura, pasta_figuras / "12_teste_residuo_vs_previsto.png")

    figura, eixo = plt.subplots(figsize=(7, 4.5))
    dados_caixa = [grupo["residuo"].to_numpy() for _, grupo in residuos.groupby("ano")]
    eixo.boxplot(dados_caixa, tick_labels=[str(a) for a in sorted(residuos["ano"].unique())])
    eixo.axhline(0.0, color="red", linestyle="--")
    eixo.set_xlabel("Ano")
    eixo.set_ylabel("Residuo (kg/ha)")
    eixo.set_title("Teste: residuos por ano")
    salvar_figura(figura, pasta_figuras / "13_teste_residuos_por_ano.png")

    erro_por_municipio = residuos.groupby("codigo_municipio")["erro_absoluto"].mean()
    quantis = erro_por_municipio.quantile([0.1, 0.5, 0.9]).rename("erro_absoluto_medio_kgha").reset_index()
    quantis = quantis.rename(columns={"index": "quantil", "level_0": "quantil"})
    quantis.columns = ["quantil", "erro_absoluto_medio_kgha"]
    piores = erro_por_municipio.sort_values(ascending=False).head(5).reset_index()
    piores.columns = ["codigo_municipio", "erro_absoluto_medio_kgha"]
    desvio_residuo = float(residuos["residuo"].std()) if len(residuos) > 1 else np.nan
    assimetria = float(residuos["residuo"].skew()) if len(residuos) > 2 else np.nan

    metricas = resultado_teste["metricas_teste"]
    metricas_base = resultado_teste["metricas_teste_baseline"]
    intervalos = resultado_teste["intervalos_bootstrap"]
    comparativo = pd.DataFrame(
        [
            {"modelo": resultado_teste["nome_modelo"], **{k: v for k, v in metricas.items()}},
            {"modelo": resultado_teste["modelo_referencia"], **{k: v for k, v in metricas_base.items()}},
        ]
    )
    quebra_modelo = resultado_teste["metricas_quebra_modelo"]
    quebra_base = resultado_teste["metricas_quebra_baseline"]
    tabela_quebra = pd.DataFrame(
        [
            {"modelo": resultado_teste["nome_modelo"], **{k: (v if v is not None else np.nan) for k, v in quebra_modelo.items()}},
            {"modelo": resultado_teste["modelo_referencia"], **{k: (v if v is not None else np.nan) for k, v in quebra_base.items()}},
        ]
    )[["modelo", "n_avaliados", "prevalencia_quebra_real", "verdadeiro_positivo", "falso_positivo", "falso_negativo", "precisao", "revocacao", "f1"]]

    melhora_mae = (
        (metricas_base["mae_kgha"] - metricas["mae_kgha"]) / metricas_base["mae_kgha"] * 100.0
        if metricas_base["mae_kgha"] and np.isfinite(metricas_base["mae_kgha"])
        else np.nan
    )

    limiares = np.round(np.linspace(0.6, 1.15, 45), 4)
    previsoes_wf = resultado_selecao["previsoes_walk_forward"]
    oof_modelo = resultado_selecao["previsoes_escolhido_parametros_finais"]
    curva_validacao = calcular_curva_limiar(
        oof_modelo["observado"], oof_modelo["previsto"], oof_modelo["referencia"], config.limiar_quebra, limiares
    )
    curva_teste = calcular_curva_limiar(
        residuos["observado"], residuos["previsto"], residuos["rendimento_media_3a"], config.limiar_quebra, limiares
    )
    candidatos_f1 = curva_validacao.dropna(subset=["f1"])
    limiar_otimo = float(candidatos_f1.sort_values("f1", ascending=False).iloc[0]["limiar_alerta"]) if len(candidatos_f1) else None
    plotar_curva_limiar(curva_validacao, curva_teste, config.limiar_quebra, limiar_otimo, pasta_figuras / "17_precisao_revocacao_vs_limiar_alerta.png")
    plotar_quadrantes_decisao(residuos, config.limiar_quebra, pasta_figuras / "16_fronteira_decisao_quebra_quadrantes.png")
    plotar_qqplot(residuos, pasta_figuras / "19_qqplot_residuos_teste.png")
    fronteira = plotar_fronteira_2d(
        resultado_teste["treino_final"], resultado_teste["teste"], config, pasta_figuras / "18_fronteira_decisao_2d_ilustrativa.png"
    )
    if limiar_otimo is not None:
        alerta_otimo = metricas_de_alerta(
            residuos["observado"], residuos["previsto"], residuos["rendimento_media_3a"], config.limiar_quebra, limiar_otimo
        )
        tabela_alerta = pd.DataFrame([alerta_otimo])[
            ["limiar_alerta", "verdadeiro_positivo", "falso_positivo", "falso_negativo", "precisao", "revocacao", "f1"]
        ]
    else:
        tabela_alerta = pd.DataFrame()
    veredito = redigir_veredito(resultado_teste, config, origem_clima)
    cvt = resultado_teste["comparacao_validacao_teste"]
    rk = resultado_teste["ranking_do_alerta"]
    registro_consultas = resultado_teste.get("consultas_anteriores_ao_teste", "ver models/registro_avaliacoes_teste.jsonl")
    experimental = (
        "\n\n**Cultura experimental:** a janela do ciclo desta cultura e uma aproximacao e a PAM mistura safras; "
        "nao interprete como resultado validado."
        if config.cultura_experimental()
        else ""
    )
    if fronteira is None:
        texto_fronteira = "Figura 2D nao gerada: poucos exemplos de quebra no treino final."
    else:
        texto_fronteira = (
            f"Variaveis escolhidas pela correlacao no treino: {fronteira['variaveis'][0]} e {fronteira['variaveis'][1]}. "
            f"AUC ilustrativa no teste: {formatar_numero(fronteira['auc_teste'], 3)}."
        )

    texto = f"""# Relatorio Final de Avaliacao

{aviso_clima(origem_clima)}Cultura: {config.cultura}. UF: {config.uf.upper()}. Origem do clima: {origem_clima}.

## Resumo e veredito

Melhor modelo candidato: **{resultado_teste['nome_modelo']}** (escolhido na validacao, com justificativa em `comparacao_estatistica_modelos.md`). Referencia: **{resultado_teste['modelo_referencia']}**.{experimental}

{veredito}

Erro absoluto medio no teste: modelo {formatar_numero(resultado_teste['metricas_teste']['mae_kgha'])} kg/ha contra {formatar_numero(resultado_teste['metricas_teste_baseline']['mae_kgha'])} kg/ha da referencia.

## Protocolo de avaliacao

- Modelo: **{resultado_teste['nome_modelo']}**, selecionado e otimizado somente com treino e validacao.
- Protocolo do teste: {resultado_teste['protocolo_teste']}. E o mesmo da validacao (retreino anual), entao os erros sao comparaveis. O modelo do ultimo ano de teste usa treino ate {resultado_teste['anos_treino_final'][1]} ({resultado_teste['n_treino_final']} observacoes).
- Anos de teste: {resultado_teste['anos_teste']} ({resultado_teste['n_teste']} observacoes). Hiperparametros e escolhas foram feitos sem olhar o teste; consultas anteriores ao teste com estes dados: {registro_consultas}.
- Hiperparametros: {resultado_teste['parametros'] or 'padrao'}.

## Metricas no teste

{tabela_markdown(comparativo, 3)}

Skill score de MSE contra a referencia: {formatar_numero(resultado_teste['diferenca_vs_baseline_teste']['skill_score_mse'], 3)} (positivo = melhor que a referencia). MAE ponderado pela area colhida: modelo {formatar_numero(metricas['mae_ponderado_area_kgha'])} kg/ha, referencia {formatar_numero(metricas_base['mae_ponderado_area_kgha'])} kg/ha. O R2 agregado e inflado pela variancia entre municipios e pela tendencia, entao o skill score e a medida mais honesta.

Validacao contra teste (diferenca grande indica sobreajuste da selecao): RMSE validacao {formatar_numero(cvt['rmse_validacao_kgha'])} kg/ha, RMSE teste {formatar_numero(cvt['rmse_teste_kgha'])} kg/ha (razao {formatar_numero(cvt['razao_rmse_teste_sobre_validacao'], 2)}).

Em quantos anos de teste o modelo superou a referencia: {resultado_teste['diferenca_vs_baseline_teste']['anos_em_que_supera']} de {resultado_teste['diferenca_vs_baseline_teste']['n_anos']}.

Intervalos de confianca de 95 por cento (bootstrap que reamostra ANOS inteiros, pois os municipios de um mesmo ano sao correlacionados; com poucos anos o intervalo e amplo):

- Erro absoluto medio: {formatar_numero(intervalos['mae_kgha']['estimativa'])} kg/ha (de {formatar_numero(intervalos['mae_kgha']['ic95_inferior'])} a {formatar_numero(intervalos['mae_kgha']['ic95_superior'])}).
- Raiz do erro quadratico medio: {formatar_numero(intervalos['rmse_kgha']['estimativa'])} kg/ha (de {formatar_numero(intervalos['rmse_kgha']['ic95_inferior'])} a {formatar_numero(intervalos['rmse_kgha']['ic95_superior'])}).
- Reducao percentual do erro absoluto medio em relacao ao baseline: {formatar_numero(melhora_mae, 1)} por cento.

Metricas por ano de teste:

{tabela_markdown(resultado_teste['metricas_por_ano'], 3)}

Metricas conforme a disponibilidade de clima (clima_ausente igual a 1 significa que a linha nao tinha clima utilizavel):

{tabela_markdown(resultado_teste['metricas_por_disponibilidade_de_clima'], 3)}

## O clima ajuda? (ablacao no teste)

Erro do mesmo modelo usando so historico e localizacao: MAE {formatar_numero(resultado_teste['metricas_teste_somente_historico']['mae_kgha'])} kg/ha, contra {formatar_numero(metricas['mae_kgha'])} kg/ha com clima.

{tabela_markdown(resultado_teste['ablacao_clima_teste'], 3)}

## Deriva das variaveis entre treino e teste

Estatistica de Kolmogorov-Smirnov por variavel (quanto maior, mais a distribuicao no teste difere do treino). Mostra as 8 maiores:

{tabela_markdown(resultado_teste['deriva_das_variaveis'].head(8), 3)}

## Deteccao de quebra de safra

Quebra: rendimento abaixo de {config.limiar_quebra:.0%} da media dos tres anos mais recentes ja publicados (t menos {config.defasagem_publicacao_anos} a t menos {config.defasagem_publicacao_anos + 2}). Alerta do modelo: previsao abaixo do mesmo limiar. O limiar de quebra foi fixado antes de qualquer resultado. O baseline da media nunca emite alerta por construcao.

Qualidade do ranking de risco (independe do limiar de alerta): prevalencia {formatar_numero(rk['prevalencia'], 3)}, PR-AUC {formatar_numero(rk['pr_auc'], 3)} (um sorteio aleatorio teria PR-AUC igual a prevalencia; razao {formatar_numero(rk['pr_auc_sobre_prevalencia'], 2)}), ROC-AUC {formatar_numero(rk['roc_auc'], 3)}. Nao ha classificador probabilistico calibrado nem Brier: o alerta e uma regra de limiar sobre a regressao. Com poucos anos de teste e poucas quebras, precisao e revocacao variam muito.

{tabela_markdown(tabela_quebra, 3)}

## Fronteira de decisao do alerta

O alerta dispara quando a previsao fica abaixo de {config.limiar_quebra:.0%} da media historica. A figura abaixo e a fronteira dessa regra: as linhas tracejadas separam os quatro resultados possiveis (acerto, alarme falso, quebra nao detectada e acerto sem quebra).

![Fronteira de decisao](figures/16_fronteira_decisao_quebra_quadrantes.png)

Precisao e revocacao conforme o limiar de alerta muda. O limiar vermelho foi escolhido olhando apenas a validacao (melhor F1), e o teste mostra se ele se sustenta:

![Limiar de alerta](figures/17_precisao_revocacao_vs_limiar_alerta.png)

Desempenho do alerta no teste com o limiar escolhido na validacao ({formatar_numero(limiar_otimo, 3) if limiar_otimo is not None else 'n/d'}):

{tabela_markdown(tabela_alerta, 3)}

Fronteira ilustrativa com um classificador simples em duas variaveis climaticas (nao e o modelo final; serve para visualizar como o clima separa safras com e sem quebra). {texto_fronteira}

![Fronteira 2D](figures/18_fronteira_decisao_2d_ilustrativa.png)

## Analise de residuos

- Vies medio (previsto menos observado): {formatar_numero(metricas['vies_kgha'])} kg/ha.
- Desvio padrao dos residuos: {formatar_numero(desvio_residuo)} kg/ha. Assimetria: {formatar_numero(assimetria)}.
- Erro absoluto medio por municipio (quantis 10, 50 e 90):

{tabela_markdown(quantis)}

- Municipios com maior erro medio:

{tabela_markdown(piores)}

![Previsto contra observado](figures/10_teste_previsto_vs_observado.png)

![Histograma dos residuos](figures/11_teste_residuos_histograma.png)

![Residuo contra previsto](figures/12_teste_residuo_vs_previsto.png)

![Residuos por ano](figures/13_teste_residuos_por_ano.png)

![Grafico quantil-quantil](figures/19_qqplot_residuos_teste.png)

## Limitacoes

- Mudancas de regime fora do periodo de treino (novas cultivares, secas extremas sem precedente) tendem a gerar erros maiores.
- O pareamento usa uma estacao principal por municipio (a utilizavel em mais anos), com reserva nos anos em que ela falha; em regioes com poucas estacoes a distancia pode chegar a {config.distancia_maxima_km:.0f} km e a chuva decorrela em dezenas de km, o que atenua o efeito climatico. A distancia NAO e usada como variavel (seria proxy de epoca).
- Sem fenologia mensal, deficit hidrico, ENSO, NDVI ou solo; o clima agregado do ciclo dilui veranicos na floracao.
- Perdas totais (rendimento zero com area plantada) sao mantidas como quebra; o SIDRA marca zero verdadeiro com hifen.
- A PAM e publicada com atraso; a defasagem de {config.defasagem_publicacao_anos} ano(s) e uma escolha conservadora e configuravel.
- A taxa de quebra no teste pode diferir da do treino; compare precisao e revocacao com a prevalencia.
"""
    caminho = config.caminho("reports", "relatorio_final_modelo.md")
    caminho.write_text(texto, encoding="utf-8")
    return caminho
