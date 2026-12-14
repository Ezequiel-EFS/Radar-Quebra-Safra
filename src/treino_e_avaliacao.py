import json
import math

import joblib
import numpy as np
import pandas as pd

from src import ErroValidacao
from src.features_sem_vazamento import COLUNA_ALVO, COLUNAS_PREDITORAS
from src.selecao_e_optuna import (
    MODELO_REFERENCIA,
    NIVEL_CONFIANCA,
    bootstrap_por_cluster,
    calcular_metricas_regressao,
    construir_pipeline,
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


def intervalos_bootstrap_do_teste(residuos, config):
    saida = {}
    media_mae, mae_inf, mae_sup = bootstrap_por_cluster(
        residuos["erro_absoluto"], residuos["codigo_municipio"], config.n_bootstrap, config.semente
    )
    media_mse, mse_inf, mse_sup = bootstrap_por_cluster(
        residuos["erro_quadratico"], residuos["codigo_municipio"], config.n_bootstrap, config.semente
    )
    saida["mae_kgha"] = {"estimativa": media_mae, "ic95_inferior": mae_inf, "ic95_superior": mae_sup}
    saida["rmse_kgha"] = {
        "estimativa": math.sqrt(media_mse) if np.isfinite(media_mse) else None,
        "ic95_inferior": math.sqrt(mse_inf) if np.isfinite(mse_inf) else None,
        "ic95_superior": math.sqrt(mse_sup) if np.isfinite(mse_sup) else None,
    }
    saida["nivel_confianca"] = NIVEL_CONFIANCA
    return saida


def treinar_e_avaliar_no_teste(resultado_selecao, treino, validacao, teste, config):
    desenvolvimento = pd.concat([treino, validacao], ignore_index=True)
    primeiro_ano_teste = int(teste["ano"].min())
    if int(desenvolvimento["ano"].max()) >= primeiro_ano_teste:
        raise ErroValidacao("Dados de desenvolvimento contem anos do periodo de teste.")
    ultimo_ano_treino_final = primeiro_ano_teste - config.defasagem_publicacao_anos
    treino_final = desenvolvimento[desenvolvimento["ano"] <= ultimo_ano_treino_final]
    if treino_final.empty:
        raise ErroValidacao("Treino final vazio com a defasagem de publicacao configurada.")
    nome = resultado_selecao["modelo_escolhido"]
    parametros = resultado_selecao["parametros_otimizados"]
    modelo = construir_pipeline(nome, parametros, config.semente)
    modelo.fit(treino_final[COLUNAS_PREDITORAS], treino_final[COLUNA_ALVO])
    previsto = modelo.predict(teste[COLUNAS_PREDITORAS])
    baseline = construir_pipeline(MODELO_REFERENCIA)
    baseline.fit(treino_final[COLUNAS_PREDITORAS], treino_final[COLUNA_ALVO])
    previsto_baseline = baseline.predict(teste[COLUNAS_PREDITORAS])
    residuos = teste[["codigo_municipio", "ano", COLUNA_ALVO, "rendimento_media_3a"]].copy()
    residuos = residuos.rename(columns={COLUNA_ALVO: "observado"})
    residuos["previsto"] = previsto
    residuos["previsto_baseline"] = previsto_baseline
    residuos["residuo"] = residuos["observado"] - residuos["previsto"]
    residuos["erro_absoluto"] = residuos["residuo"].abs()
    residuos["erro_quadratico"] = residuos["residuo"] ** 2
    residuos["erro_absoluto_baseline"] = (residuos["observado"] - residuos["previsto_baseline"]).abs()
    media_dif, dif_inf, dif_sup = bootstrap_por_cluster(
        residuos["erro_absoluto"] - residuos["erro_absoluto_baseline"],
        residuos["codigo_municipio"],
        config.n_bootstrap,
        config.semente,
    )
    diferenca_vs_baseline = {"estimativa": media_dif, "ic95_inferior": dif_inf, "ic95_superior": dif_sup}
    metricas_modelo = calcular_metricas_regressao(residuos["observado"], residuos["previsto"])
    metricas_baseline = calcular_metricas_regressao(residuos["observado"], residuos["previsto_baseline"])
    por_ano = []
    for ano, grupo in residuos.groupby("ano"):
        linha = calcular_metricas_regressao(grupo["observado"], grupo["previsto"])
        linha["ano"] = int(ano)
        por_ano.append(linha)
    return {
        "modelo": modelo,
        "nome_modelo": nome,
        "parametros": parametros,
        "anos_treino_final": [int(treino_final["ano"].min()), int(treino_final["ano"].max())],
        "anos_teste": sorted(int(a) for a in teste["ano"].unique()),
        "n_treino_final": int(len(treino_final)),
        "n_teste": int(len(teste)),
        "metricas_teste": metricas_modelo,
        "metricas_teste_baseline": metricas_baseline,
        "intervalos_bootstrap": intervalos_bootstrap_do_teste(residuos, config),
        "metricas_quebra_modelo": metricas_de_quebra(teste, previsto, config.limiar_quebra),
        "metricas_quebra_baseline": metricas_de_quebra(teste, previsto_baseline, config.limiar_quebra),
        "metricas_por_ano": pd.DataFrame(por_ano),
        "residuos": residuos,
        "treino_final": treino_final,
        "teste": teste,
        "diferenca_vs_baseline_teste": diferenca_vs_baseline,
        "veredito": classificar_veredito(diferenca_vs_baseline),
    }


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


def salvar_artefatos_do_modelo(resultado_selecao, resultado_teste, config, origem_clima):
    pasta = config.caminho("models")
    pasta.mkdir(parents=True, exist_ok=True)
    pacote = {
        "pipeline": resultado_teste["modelo"],
        "nome_modelo": resultado_teste["nome_modelo"],
        "colunas_preditoras": COLUNAS_PREDITORAS,
        "coluna_alvo": COLUNA_ALVO,
        "parametros": resultado_teste["parametros"],
        "configuracao": config.como_dicionario(),
        "origem_clima": origem_clima,
    }
    joblib.dump(pacote, pasta / "melhor_modelo_safra.joblib")
    conteudo = {
        "origem_clima": origem_clima,
        "aviso_clima_sintetico": origem_clima == "sintetico_apenas_teste",
        "configuracao": config.como_dicionario(),
        "modelo_escolhido": resultado_selecao["modelo_escolhido"],
        "justificativa_escolha": resultado_selecao["justificativa"],
        "hiperparametros": resultado_teste["parametros"],
        "usou_hiperparametros_otimizados": resultado_selecao["usou_parametros_otimizados"],
        "rmse_walk_forward_padrao": resultado_selecao["rmse_walk_forward_padrao"],
        "rmse_walk_forward_otimizado": resultado_selecao["rmse_walk_forward_otimizado"],
        "metricas_walk_forward": resultado_selecao["metricas_walk_forward"],
        "anos_validacao": resultado_selecao["anos_validacao"],
        "anos_treino_final": resultado_teste["anos_treino_final"],
        "anos_teste": resultado_teste["anos_teste"],
        "metricas_teste": resultado_teste["metricas_teste"],
        "metricas_teste_baseline": resultado_teste["metricas_teste_baseline"],
        "intervalos_bootstrap_teste": resultado_teste["intervalos_bootstrap"],
        "metricas_quebra_modelo": resultado_teste["metricas_quebra_modelo"],
        "metricas_quebra_baseline": resultado_teste["metricas_quebra_baseline"],
        "metricas_teste_por_ano": resultado_teste["metricas_por_ano"],
        "diferenca_erro_absoluto_vs_baseline_teste": resultado_teste["diferenca_vs_baseline_teste"],
        "veredito_vs_baseline": resultado_teste["veredito"],
        "curva_de_aprendizado": resultado_selecao["curva_aprendizado"],
        "avaliacoes_no_teste_nesta_execucao": 1,
    }
    caminho_json = pasta / "hiperparametros_e_metricas.json"
    caminho_json.write_text(
        json.dumps(sanear_para_json(conteudo), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return pasta / "melhor_modelo_safra.joblib", caminho_json
