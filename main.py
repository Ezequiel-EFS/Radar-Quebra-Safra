import argparse
import sys
import time
import traceback
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src import CULTURAS_SIDRA, MODOS_CLIMA, Configuracao, ErroIngestao, ErroValidacao, ErroVazamento
from src.features_sem_vazamento import (
    dividir_cronologicamente,
    gerar_variaveis,
    montar_base_bruta,
    verificar_ausencia_de_vazamento,
)
from src.ingestao_api import baixar_municipios, baixar_pam, criar_sessao_http, obter_clima
from src.limpeza_e_pareamento import (
    agregar_clima_por_ciclo,
    associar_clima_a_municipios,
    calcular_pareamento,
    limpar_estacoes,
    limpar_municipios,
    limpar_pam,
    verificar_janela_climatica,
)
from src.relatorios_e_graficos import (
    gerar_eda_treino,
    gerar_relatorio_comparacao,
    gerar_relatorio_final,
    redigir_veredito,
)
from src.selecao_e_optuna import executar_selecao_e_otimizacao
from src.treino_e_avaliacao import salvar_artefatos_do_modelo, treinar_e_avaliar_no_teste

TOTAL_ETAPAS = 6


def configurar_saida_do_console():
    for fluxo in (sys.stdout, sys.stderr):
        try:
            fluxo.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def anunciar(numero, titulo):
    print(f"\n[ETAPA {numero}/{TOTAL_ETAPAS}] {titulo}", flush=True)


def ler_argumentos():
    leitor = argparse.ArgumentParser(description="Radar de Quebra de Safra por Clima")
    leitor.add_argument("--uf", default="PR")
    leitor.add_argument("--cultura", default="soja", choices=sorted(CULTURAS_SIDRA))
    leitor.add_argument("--ano-inicio", type=int, default=2003)
    leitor.add_argument("--ano-fim", type=int, default=2023)
    leitor.add_argument("--anos-validacao", type=int, default=4)
    leitor.add_argument("--anos-teste", type=int, default=3)
    leitor.add_argument("--defasagem-publicacao", type=int, default=2)
    leitor.add_argument("--ciclo-mes-inicio", type=int, default=None)
    leitor.add_argument("--ciclo-mes-fim", type=int, default=None)
    leitor.add_argument("--distancia-maxima-km", type=float, default=150.0)
    leitor.add_argument("--cobertura-minima", type=float, default=0.8)
    leitor.add_argument("--limiar-quebra", type=float, default=0.85)
    leitor.add_argument("--margem-equivalencia", type=float, default=0.05)
    leitor.add_argument("--alvo", default="razao", choices=["razao", "absoluto"])
    leitor.add_argument("--n-trials", type=int, default=25)
    leitor.add_argument("--n-bootstrap", type=int, default=1000)
    leitor.add_argument("--semente", type=int, default=42)
    leitor.add_argument("--modo-clima", default="auto", choices=list(MODOS_CLIMA))
    leitor.add_argument("--timeout-http", type=float, default=20.0)
    leitor.add_argument("--tentativas-http", type=int, default=3)
    leitor.add_argument("--forcar-download", action="store_true")
    leitor.add_argument("--raiz", default=str(RAIZ))
    return leitor.parse_args()


def montar_configuracao(argumentos):
    return Configuracao(
        uf=argumentos.uf.upper(),
        cultura=argumentos.cultura,
        ano_inicio=argumentos.ano_inicio,
        ano_fim=argumentos.ano_fim,
        anos_validacao=argumentos.anos_validacao,
        anos_teste=argumentos.anos_teste,
        defasagem_publicacao_anos=argumentos.defasagem_publicacao,
        ciclo_mes_inicio=argumentos.ciclo_mes_inicio,
        ciclo_mes_fim=argumentos.ciclo_mes_fim,
        distancia_maxima_km=argumentos.distancia_maxima_km,
        cobertura_minima=argumentos.cobertura_minima,
        limiar_quebra=argumentos.limiar_quebra,
        margem_equivalencia=argumentos.margem_equivalencia,
        alvo_modelagem=argumentos.alvo,
        n_trials=argumentos.n_trials,
        n_bootstrap=argumentos.n_bootstrap,
        semente=argumentos.semente,
        modo_clima=argumentos.modo_clima,
        timeout_http=argumentos.timeout_http,
        tentativas_http=argumentos.tentativas_http,
        forcar_download=argumentos.forcar_download,
        raiz=Path(argumentos.raiz).resolve(),
    ).validar()


def etapa_ingestao(config):
    anunciar(1, "Ingestao: IBGE Localidades/Malhas, SIDRA PAM e INMET")
    sessao = criar_sessao_http(config.tentativas_http)
    municipios, codigo_uf = baixar_municipios(sessao, config)
    print(f"    municipios com centroide: {len(municipios)}")
    pam_bruto = baixar_pam(sessao, config, codigo_uf)
    print(f"    registros brutos da PAM: {len(pam_bruto)}")
    clima, estacoes, origem_clima = obter_clima(sessao, config, limpar_municipios(municipios))
    print(f"    origem do clima: {origem_clima} ({len(clima)} registros diarios, {len(estacoes)} estacoes)")
    if origem_clima == "sintetico_apenas_teste":
        print("    [AVISO] clima SINTETICO: use apenas para validar o pipeline, nunca para conclusoes.")
    return municipios, pam_bruto, clima, estacoes, origem_clima


def etapa_limpeza_e_pareamento(config, municipios, pam_bruto, clima, estacoes):
    anunciar(2, "Limpeza, pareamento espacial e agregacao climatica por ciclo")
    municipios_limpos = limpar_municipios(municipios)
    estacoes_limpas = limpar_estacoes(estacoes)
    pam = limpar_pam(pam_bruto, config)
    print(f"    PAM limpo: {pam.attrs.get('diagnostico')}")
    pareamento = calcular_pareamento(municipios_limpos, estacoes_limpas, config)
    pareamento.to_parquet(config.caminho("data", "interim", "municipios_estacoes.parquet"), index=False)
    print(f"    pareamento: {pareamento['codigo_municipio'].nunique()} municipios com estacao em ate {config.distancia_maxima_km:.0f} km")
    clima_estacao_ano = agregar_clima_por_ciclo(clima, config)
    verificar_janela_climatica(clima_estacao_ano)
    clima_municipio = associar_clima_a_municipios(pareamento, clima_estacao_ano, config)
    print(f"    clima municipio-ano utilizavel: {len(clima_municipio)} linhas")
    if clima_municipio.empty:
        raise ErroValidacao("Nenhum par municipio-ano com cobertura climatica suficiente.")
    return pam, clima_municipio, municipios_limpos


def etapa_features_e_divisao(config, pam, clima_municipio, municipios_limpos):
    anunciar(3, "Variaveis sem vazamento e divisao cronologica")
    base_bruta = montar_base_bruta(pam, clima_municipio, municipios_limpos, config)
    base = gerar_variaveis(base_bruta, config)
    treino, validacao, teste = dividir_cronologicamente(base, config)
    anos_de_corte = sorted({int(treino["ano"].max()), int(teste["ano"].min()), int(base["ano"].max()) - 1})
    verificar_ausencia_de_vazamento(base_bruta, config, anos_de_corte)
    print(f"    teste de invariancia a dados futuros aprovado nos cortes {anos_de_corte}")
    base.to_parquet(config.caminho("data", "interim", "base_consolidada_temporal.parquet"), index=False)
    treino.to_parquet(config.caminho("data", "processed", "treino.parquet"), index=False)
    validacao.to_parquet(config.caminho("data", "processed", "validacao.parquet"), index=False)
    teste.to_parquet(config.caminho("data", "processed", "teste.parquet"), index=False)
    print(
        f"    treino {int(treino['ano'].min())}-{int(treino['ano'].max())} ({len(treino)}), "
        f"validacao {int(validacao['ano'].min())}-{int(validacao['ano'].max())} ({len(validacao)}), "
        f"teste {int(teste['ano'].min())}-{int(teste['ano'].max())} ({len(teste)})"
    )
    return treino, validacao, teste


def executar(config):
    inicio = time.time()
    config.criar_pastas()
    print(f"Radar de Quebra de Safra: cultura={config.cultura} uf={config.uf} anos={config.ano_inicio}-{config.ano_fim}")
    if config.cultura_experimental():
        print(
            f"[AVISO] cultura '{config.cultura}' e EXPERIMENTAL: a janela do ciclo e aproximada e a PAM mistura safras. "
            "Apenas soja no Parana esta com janela plausivel."
        )
    municipios, pam_bruto, clima, estacoes, origem_clima = etapa_ingestao(config)
    pam, clima_municipio, municipios_limpos = etapa_limpeza_e_pareamento(config, municipios, pam_bruto, clima, estacoes)
    treino, validacao, teste = etapa_features_e_divisao(config, pam, clima_municipio, municipios_limpos)

    anunciar(4, "Analise exploratoria (somente treino)")
    caminho_eda = gerar_eda_treino(treino, config, origem_clima)
    print(f"    relatorio: {caminho_eda}")

    anunciar(5, "Selecao de modelos e otimizacao com Optuna (sem acesso ao teste)")
    resultado_selecao = executar_selecao_e_otimizacao(treino, validacao, config)
    caminho_comparacao = gerar_relatorio_comparacao(resultado_selecao, config, origem_clima)
    print(f"    modelo escolhido: {resultado_selecao['modelo_escolhido']}")
    print(f"    relatorio: {caminho_comparacao}")

    anunciar(6, "Treino final e avaliacao unica no teste")
    resultado_teste = treinar_e_avaliar_no_teste(resultado_selecao, treino, validacao, teste, config)
    caminho_modelo, caminho_metricas = salvar_artefatos_do_modelo(resultado_selecao, resultado_teste, config, origem_clima)
    caminho_final = gerar_relatorio_final(resultado_selecao, resultado_teste, config, origem_clima)
    metricas = resultado_teste["metricas_teste"]
    print(f"    teste: MAE={metricas['mae_kgha']:.1f} kg/ha RMSE={metricas['rmse_kgha']:.1f} kg/ha")
    print(f"    modelo: {caminho_modelo}")
    print(f"    metricas: {caminho_metricas}")
    print(f"    relatorio: {caminho_final}")
    print(f"\n    MELHOR MODELO: {resultado_teste['nome_modelo']}")
    print(f"    VEREDITO: {redigir_veredito(resultado_teste, config, origem_clima).replace('**', '')}")
    print(f"    Graficos em: {config.caminho('reports', 'figures')}")
    print(f"\nConcluido em {time.time() - inicio:.1f} s.")


def principal():
    configurar_saida_do_console()
    try:
        config = montar_configuracao(ler_argumentos())
        executar(config)
    except ErroValidacao as erro:
        print(f"\n[ERRO DE VALIDACAO] {erro}", file=sys.stderr)
        return 2
    except ErroIngestao as erro:
        print(f"\n[ERRO DE INGESTAO] {erro}", file=sys.stderr)
        return 3
    except ErroVazamento as erro:
        print(f"\n[ERRO DE VAZAMENTO DE DADOS] {erro}", file=sys.stderr)
        return 4
    except KeyboardInterrupt:
        print("\nExecucao interrompida pelo usuario.", file=sys.stderr)
        return 130
    except Exception:
        print("\n[ERRO INESPERADO]", file=sys.stderr)
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(principal())
