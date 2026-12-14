import hashlib
import json
import math
import platform
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

from src import ErroValidacao
from src.features_sem_vazamento import COLUNA_ALVO, COLUNAS_HISTORICO, COLUNAS_PREDITORAS
from src.selecao_e_optuna import (
    MODELO_REFERENCIA,
    NIVEL_CONFIANCA,
    bootstrap_por_cluster,
    calcular_metricas_regressao,
    comparar_com_referencia,
    construir_pipeline,
    prever_com_retreino_anual,
    skill_score_mse,
)


def metricas_de_quebra(teste, previsto, limiar_quebra):
    referencia = teste["rendimento_media_3a"].to_numpy(dtype=float)
    observado = teste[COLUNA_ALVO].to_numpy(dtype=float)
    previsto = np.asarray(previsto, dtype=float)
    valido = np.isfinite(referencia) & np.isfinite(observado) & np.isfinite(previsto)
    real = observado[valido] < limiar_quebra * referencia[valido]
    alerta = previsto[valido] < limiar_quebra * referencia[valido]
    verdadeiro_positivo = int(np.sum(real & alerta))
    falso_positivo = int(np.sum(~real & alerta))
    falso_negativo = int(np.sum(real & ~alerta))
    verdadeiro_negativo = int(np.sum(~real & ~alerta))

    def razao(numerador, denominador):
        return float(numerador / denominador) if denominador > 0 else None

    precisao = razao(verdadeiro_positivo, verdadeiro_positivo + falso_positivo)
    revocacao = razao(verdadeiro_positivo, verdadeiro_positivo + falso_negativo)
    if precisao is not None and revocacao is not None and (precisao + revocacao) > 0:
        f1 = 2.0 * precisao * revocacao / (precisao + revocacao)
    else:
        f1 = None
    return {
        "limiar_quebra": float(limiar_quebra),
        "n_avaliados": int(valido.sum()),
        "prevalencia_quebra_real": razao(int(real.sum()), int(valido.sum())),
        "verdadeiro_positivo": verdadeiro_positivo,
        "falso_positivo": falso_positivo,
        "falso_negativo": falso_negativo,
        "verdadeiro_negativo": verdadeiro_negativo,
        "precisao": precisao,
        "revocacao": revocacao,
        "f1": f1,
    }


def metricas_de_alerta(observado, previsto, referencia, limiar_real, limiar_alerta):
    observado = np.asarray(observado, dtype=float)
    previsto = np.asarray(previsto, dtype=float)
    referencia = np.asarray(referencia, dtype=float)
    valido = np.isfinite(observado) & np.isfinite(previsto) & np.isfinite(referencia) & (referencia > 0)
    real = observado[valido] < limiar_real * referencia[valido]
    alerta = previsto[valido] < limiar_alerta * referencia[valido]
    verdadeiro_positivo = int(np.sum(real & alerta))
    falso_positivo = int(np.sum(~real & alerta))
    falso_negativo = int(np.sum(real & ~alerta))
    precisao = verdadeiro_positivo / (verdadeiro_positivo + falso_positivo) if (verdadeiro_positivo + falso_positivo) > 0 else np.nan
    revocacao = verdadeiro_positivo / (verdadeiro_positivo + falso_negativo) if (verdadeiro_positivo + falso_negativo) > 0 else np.nan
    soma = precisao + revocacao
    f1 = 2.0 * precisao * revocacao / soma if np.isfinite(soma) and soma > 0 else np.nan
    return {
        "limiar_alerta": float(limiar_alerta),
        "verdadeiro_positivo": verdadeiro_positivo,
        "falso_positivo": falso_positivo,
        "falso_negativo": falso_negativo,
        "precisao": float(precisao),
        "revocacao": float(revocacao),
        "f1": float(f1),
    }


def classificar_veredito(diferenca):
    inferior = diferenca.get("ic95_inferior")
    superior = diferenca.get("ic95_superior")
    if inferior is None or superior is None or not (np.isfinite(inferior) and np.isfinite(superior)):
        return "indeterminado"
    if superior < 0:
        return "supera_baseline"
    if inferior > 0:
        return "pior_que_baseline"
    return "equivalente_ao_baseline"


def metricas_de_ranking(observado, previsto, referencia, limiar_real):
    observado = np.asarray(observado, dtype=float)
    previsto = np.asarray(previsto, dtype=float)
    referencia = np.asarray(referencia, dtype=float)
    valido = np.isfinite(observado) & np.isfinite(previsto) & np.isfinite(referencia) & (referencia > 0)
    real = observado[valido] < limiar_real * referencia[valido]
    risco = -(previsto[valido] / referencia[valido])
    prevalencia = float(real.mean()) if real.size else np.nan
    if real.size == 0 or real.all() or not real.any():
        return {"prevalencia": prevalencia, "pr_auc": np.nan, "roc_auc": np.nan, "pr_auc_sobre_prevalencia": np.nan}
    pr_auc = float(average_precision_score(real, risco))
    return {
        "prevalencia": prevalencia,
        "pr_auc": pr_auc,
        "roc_auc": float(roc_auc_score(real, risco)),
        "pr_auc_sobre_prevalencia": pr_auc / prevalencia if prevalencia > 0 else np.nan,
    }


def intervalos_bootstrap_do_teste(residuos, config):
    saida = {}
    for rotulo, coluna_cluster in (("por_ano", "ano"), ("por_municipio_otimista", "codigo_municipio")):
        media_mae, mae_inf, mae_sup = bootstrap_por_cluster(
            residuos["erro_absoluto"], residuos[coluna_cluster], config.n_bootstrap, config.semente
        )
        media_mse, mse_inf, mse_sup = bootstrap_por_cluster(
            residuos["erro_quadratico"], residuos[coluna_cluster], config.n_bootstrap, config.semente
        )
        saida[rotulo] = {
            "mae_kgha": {"estimativa": media_mae, "ic95_inferior": mae_inf, "ic95_superior": mae_sup},
            "rmse_kgha": {
                "estimativa": math.sqrt(media_mse) if np.isfinite(media_mse) else None,
                "ic95_inferior": math.sqrt(mse_inf) if np.isfinite(mse_inf) else None,
                "ic95_superior": math.sqrt(mse_sup) if np.isfinite(mse_sup) else None,
            },
        }
    saida["mae_kgha"] = saida["por_ano"]["mae_kgha"]
    saida["rmse_kgha"] = saida["por_ano"]["rmse_kgha"]
    saida["nivel_confianca"] = NIVEL_CONFIANCA
    saida["observacao"] = (
        "O intervalo principal reamostra anos inteiros, pois seca e geada atingem todos os municipios no mesmo ano. "
        "Com poucos anos de teste ele e amplo; o intervalo por municipio e informativo e otimista."
    )
    return saida


def deriva_das_variaveis(treino_final, teste):
    linhas = []
    for coluna in COLUNAS_PREDITORAS:
        a = treino_final[coluna].dropna()
        b = teste[coluna].dropna()
        if len(a) < 20 or len(b) < 20 or a.nunique() < 2:
            continue
        estatistica = stats.ks_2samp(a, b)
        linhas.append(
            {
                "variavel": coluna,
                "ks_estatistica": float(estatistica.statistic),
                "media_treino_final": float(a.mean()),
                "media_teste": float(b.mean()),
            }
        )
    return pd.DataFrame(linhas).sort_values("ks_estatistica", ascending=False).reset_index(drop=True)


def treinar_e_avaliar_no_teste(resultado_selecao, treino, validacao, teste, config):
    desenvolvimento = pd.concat([treino, validacao], ignore_index=True)
    primeiro_ano_teste = int(teste["ano"].min())
    if int(desenvolvimento["ano"].max()) >= primeiro_ano_teste:
        raise ErroValidacao("Dados de desenvolvimento contem anos do periodo de teste.")
    todos = pd.concat([desenvolvimento, teste], ignore_index=True)
    anos_teste = sorted(int(a) for a in teste["ano"].unique())
    nome = resultado_selecao["modelo_escolhido"]
    referencia = resultado_selecao.get("modelo_referencia", MODELO_REFERENCIA)
    parametros = resultado_selecao["parametros_otimizados"]
    previsoes_modelo = prever_com_retreino_anual(todos, anos_teste, nome, parametros, config)
    previsoes_baseline = prever_com_retreino_anual(todos, anos_teste, referencia, None, config)
    previsoes_historico = prever_com_retreino_anual(todos, anos_teste, nome, parametros, config, COLUNAS_HISTORICO)
    ultimo_ano_treino_final = max(anos_teste) - config.defasagem_publicacao_anos
    treino_final = todos[todos["ano"] <= ultimo_ano_treino_final]
    teste = teste.reset_index(drop=True)
    juntos = previsoes_modelo.merge(
        previsoes_baseline[["codigo_municipio", "ano", "previsto", "erro_absoluto"]].rename(
            columns={"previsto": "previsto_baseline", "erro_absoluto": "erro_absoluto_baseline"}
        ),
        on=["codigo_municipio", "ano"],
    )
    residuos = juntos.rename(columns={"referencia": "rendimento_media_3a"}).copy()
    residuos["residuo"] = residuos["observado"] - residuos["previsto"]
    residuos["erro_quadratico_baseline"] = (residuos["observado"] - residuos["previsto_baseline"]) ** 2
    media_dif, dif_inf, dif_sup = bootstrap_por_cluster(
        residuos["erro_absoluto"] - residuos["erro_absoluto_baseline"],
        residuos["ano"],
        config.n_bootstrap,
        config.semente,
    )
    _, dif_inf_mun, dif_sup_mun = bootstrap_por_cluster(
        residuos["erro_absoluto"] - residuos["erro_absoluto_baseline"],
        residuos["codigo_municipio"],
        config.n_bootstrap,
        config.semente,
    )
    diferenca_por_ano = (residuos["erro_absoluto"] - residuos["erro_absoluto_baseline"]).groupby(residuos["ano"]).mean()
    diferenca_vs_baseline = {
        "estimativa": media_dif,
        "ic95_inferior": dif_inf,
        "ic95_superior": dif_sup,
        "ic_por_municipio_inferior_otimista": dif_inf_mun,
        "ic_por_municipio_superior_otimista": dif_sup_mun,
        "diferenca_por_ano": {int(a): float(v) for a, v in diferenca_por_ano.items()},
        "anos_em_que_supera": int((diferenca_por_ano < 0).sum()),
        "n_anos": int(len(diferenca_por_ano)),
        "skill_score_mse": skill_score_mse(residuos["erro_quadratico"], residuos["erro_quadratico_baseline"]),
    }
    metricas_modelo = calcular_metricas_regressao(residuos["observado"], residuos["previsto"], residuos["area_colhida_ha"])
    metricas_baseline = calcular_metricas_regressao(
        residuos["observado"], residuos["previsto_baseline"], residuos["area_colhida_ha"]
    )
    metricas_historico = calcular_metricas_regressao(
        previsoes_historico["observado"], previsoes_historico["previsto"], previsoes_historico["area_colhida_ha"]
    )
    comparacao_ablacao = comparar_com_referencia(
        pd.concat(
            [
                previsoes_historico.assign(modelo="somente_historico"),
                previsoes_modelo.assign(modelo="historico_mais_clima"),
            ],
            ignore_index=True,
        ),
        "somente_historico",
        config,
    )
    por_ano = []
    for ano, grupo in residuos.groupby("ano"):
        linha = calcular_metricas_regressao(grupo["observado"], grupo["previsto"])
        linha["ano"] = int(ano)
        linha["mae_baseline_kgha"] = float(grupo["erro_absoluto_baseline"].mean())
        por_ano.append(linha)
    por_disponibilidade = []
    for ausente, grupo in residuos.groupby("clima_ausente"):
        linha = calcular_metricas_regressao(grupo["observado"], grupo["previsto"])
        linha["clima_ausente"] = int(ausente)
        linha["mae_baseline_kgha"] = float(grupo["erro_absoluto_baseline"].mean())
        por_disponibilidade.append(linha)
    metricas_validacao = resultado_selecao["metricas_walk_forward"]
    linha_validacao = metricas_validacao[metricas_validacao["modelo"] == nome].iloc[0]
    comparacao_validacao_teste = {
        "rmse_validacao_kgha": float(linha_validacao["rmse_kgha"]),
        "rmse_teste_kgha": metricas_modelo["rmse_kgha"],
        "mae_validacao_kgha": float(linha_validacao["mae_kgha"]),
        "mae_teste_kgha": metricas_modelo["mae_kgha"],
        "razao_rmse_teste_sobre_validacao": metricas_modelo["rmse_kgha"] / float(linha_validacao["rmse_kgha"])
        if float(linha_validacao["rmse_kgha"]) > 0
        else np.nan,
    }
    ranking_modelo = metricas_de_ranking(
        residuos["observado"], residuos["previsto"], residuos["rendimento_media_3a"], config.limiar_quebra
    )
    return {
        "modelo": None,
        "nome_modelo": nome,
        "modelo_referencia": referencia,
        "parametros": parametros,
        "anos_treino_final": [int(treino_final["ano"].min()), int(treino_final["ano"].max())],
        "anos_teste": anos_teste,
        "n_treino_final": int(len(treino_final)),
        "n_teste": int(len(teste)),
        "protocolo_teste": "retreino anual expansivo: para cada ano de teste y, treina com anos ate y menos a defasagem",
        "metricas_teste": metricas_modelo,
        "metricas_teste_baseline": metricas_baseline,
        "metricas_teste_somente_historico": metricas_historico,
        "ablacao_clima_teste": comparacao_ablacao,
        "intervalos_bootstrap": intervalos_bootstrap_do_teste(residuos, config),
        "metricas_quebra_modelo": metricas_de_quebra(residuos.assign(**{COLUNA_ALVO: residuos["observado"]}), residuos["previsto"], config.limiar_quebra),
        "metricas_quebra_baseline": metricas_de_quebra(residuos.assign(**{COLUNA_ALVO: residuos["observado"]}), residuos["previsto_baseline"], config.limiar_quebra),
        "ranking_do_alerta": ranking_modelo,
        "metricas_por_ano": pd.DataFrame(por_ano),
        "metricas_por_disponibilidade_de_clima": pd.DataFrame(por_disponibilidade),
        "comparacao_validacao_teste": comparacao_validacao_teste,
        "deriva_das_variaveis": deriva_das_variaveis(treino_final, teste),
        "residuos": residuos,
        "treino_final": treino_final,
        "teste": teste,
        "diferenca_vs_baseline_teste": diferenca_vs_baseline,
        "veredito": classificar_veredito(diferenca_vs_baseline),
    }


def ajustar_modelo_final(resultado_selecao, resultado_teste, config):
    todos = pd.concat([resultado_teste["treino_final"]], ignore_index=True)
    modelo = construir_pipeline(
        resultado_teste["nome_modelo"], resultado_teste["parametros"], config.semente, config.alvo_modelagem
    )
    modelo.fit(todos[COLUNAS_PREDITORAS], todos[COLUNA_ALVO])
    return modelo


def sanear_para_json(objeto):
    if isinstance(objeto, dict):
        return {str(chave): sanear_para_json(valor) for chave, valor in objeto.items()}
    if isinstance(objeto, (list, tuple)):
        return [sanear_para_json(valor) for valor in objeto]
    if isinstance(objeto, pd.DataFrame):
        return sanear_para_json(objeto.to_dict(orient="records"))
    if isinstance(objeto, (np.integer,)):
        return int(objeto)
    if isinstance(objeto, (np.floating, float)):
        valor = float(objeto)
        return valor if math.isfinite(valor) else None
    if isinstance(objeto, np.bool_):
        return bool(objeto)
    return objeto


def calcular_hash_dos_dados(*quadros):
    resumo = hashlib.sha256()
    for quadro in quadros:
        ordenado = quadro.sort_values(["codigo_municipio", "ano"]).reset_index(drop=True)
        resumo.update(pd.util.hash_pandas_object(ordenado[["codigo_municipio", "ano", COLUNA_ALVO]], index=False).values.tobytes())
    return resumo.hexdigest()


def versoes_dos_pacotes():
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }


def registrar_avaliacao_no_teste(pasta, hash_dos_dados, config):
    arquivo = pasta / "registro_avaliacoes_teste.jsonl"
    anteriores = []
    if arquivo.exists():
        for linha in arquivo.read_text(encoding="utf-8").splitlines():
            if linha.strip():
                anteriores.append(json.loads(linha))
    mesmo_recorte = [r for r in anteriores if r.get("hash_dos_dados") == hash_dos_dados]
    entrada = {
        "momento_utc": datetime.now(timezone.utc).isoformat(),
        "hash_dos_dados": hash_dos_dados,
        "uf": config.uf,
        "cultura": config.cultura,
    }
    with open(arquivo, "a", encoding="utf-8") as saida:
        saida.write(json.dumps(entrada, ensure_ascii=False) + "\n")
    return {
        "avaliacoes_anteriores_no_teste_com_estes_dados": len(mesmo_recorte),
        "avaliacoes_anteriores_no_teste_total": len(anteriores),
        "aviso": (
            "Cada execucao consulta o teste. Se este numero for maior que zero e voce alterou decisoes de modelagem "
            "olhando o resultado do teste, o teste deixou de ser independente."
        ),
    }


def salvar_artefatos_do_modelo(resultado_selecao, resultado_teste, config, origem_clima):
    pasta = config.caminho("models")
    pasta.mkdir(parents=True, exist_ok=True)
    modelo_final = ajustar_modelo_final(resultado_selecao, resultado_teste, config)
    pacote = {
        "pipeline": modelo_final,
        "nome_modelo": resultado_teste["nome_modelo"],
        "colunas_preditoras": COLUNAS_PREDITORAS,
        "coluna_alvo": COLUNA_ALVO,
        "parametros": resultado_teste["parametros"],
        "configuracao": config.como_dicionario(),
        "origem_clima": origem_clima,
    }
    joblib.dump(pacote, pasta / "melhor_modelo_safra.joblib")
    hash_dos_dados = calcular_hash_dos_dados(resultado_teste["treino_final"], resultado_teste["teste"])
    registro_teste = registrar_avaliacao_no_teste(pasta, hash_dos_dados, config)
    resultado_teste["consultas_anteriores_ao_teste"] = registro_teste["avaliacoes_anteriores_no_teste_com_estes_dados"]
    conteudo = {
        "origem_clima": origem_clima,
        "aviso_clima_sintetico": origem_clima == "sintetico_apenas_teste",
        "cultura_experimental": config.cultura_experimental(),
        "configuracao": config.como_dicionario(),
        "versoes": versoes_dos_pacotes(),
        "hash_dos_dados": hash_dos_dados,
        "modelo_escolhido": resultado_selecao["modelo_escolhido"],
        "modelo_referencia": resultado_selecao["modelo_referencia"],
        "alvo_modelagem": config.alvo_modelagem,
        "colunas_preditoras": COLUNAS_PREDITORAS,
        "justificativa_escolha": resultado_selecao["justificativa"],
        "hiperparametros": resultado_teste["parametros"],
        "usou_hiperparametros_otimizados": resultado_selecao["usou_parametros_otimizados"],
        "resumo_otimizacao": resultado_selecao["resumo_otimizacao"],
        "metricas_walk_forward": resultado_selecao["metricas_walk_forward"],
        "ablacao_clima_validacao": resultado_selecao["ablacao_clima"]["comparacao"],
        "anos_validacao": resultado_selecao["anos_validacao"],
        "protocolo_teste": resultado_teste["protocolo_teste"],
        "anos_treino_final": resultado_teste["anos_treino_final"],
        "anos_teste": resultado_teste["anos_teste"],
        "metricas_teste": resultado_teste["metricas_teste"],
        "metricas_teste_baseline": resultado_teste["metricas_teste_baseline"],
        "metricas_teste_somente_historico": resultado_teste["metricas_teste_somente_historico"],
        "ablacao_clima_teste": resultado_teste["ablacao_clima_teste"],
        "comparacao_validacao_teste": resultado_teste["comparacao_validacao_teste"],
        "intervalos_bootstrap_teste": resultado_teste["intervalos_bootstrap"],
        "metricas_quebra_modelo": resultado_teste["metricas_quebra_modelo"],
        "metricas_quebra_baseline": resultado_teste["metricas_quebra_baseline"],
        "ranking_do_alerta": resultado_teste["ranking_do_alerta"],
        "metricas_teste_por_ano": resultado_teste["metricas_por_ano"],
        "metricas_teste_por_disponibilidade_de_clima": resultado_teste["metricas_por_disponibilidade_de_clima"],
        "deriva_das_variaveis": resultado_teste["deriva_das_variaveis"],
        "diferenca_erro_absoluto_vs_baseline_teste": resultado_teste["diferenca_vs_baseline_teste"],
        "veredito_vs_baseline": resultado_teste["veredito"],
        "curva_de_aprendizado": resultado_selecao["curva_aprendizado"],
        "registro_de_uso_do_teste": registro_teste,
    }
    caminho_json = pasta / "hiperparametros_e_metricas.json"
    caminho_json.write_text(
        json.dumps(sanear_para_json(conteudo), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return pasta / "melhor_modelo_safra.joblib", caminho_json
