import re
import json
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src import CULTURAS_SIDRA, ErroIngestao, ErroValidacao
from src.limpeza_e_pareamento import distancia_haversine_km, validar_colunas

URL_SIDRA = "https://apisidra.ibge.gov.br/values"
URL_LOCALIDADES = "https://servicodados.ibge.gov.br/api/v1/localidades"
URL_MALHAS = "https://servicodados.ibge.gov.br/api/v3/malhas/estados"
URL_INMET = "https://apitempo.inmet.gov.br"
URL_INMET_HISTORICO = "https://portal.inmet.gov.br/uploads/dadoshistoricos"

TABELA_PAM = "5457"
CLASSIFICACAO_PRODUTO = "782"
VARIAVEIS_PAM = "112,216,8331"
ANOS_POR_REQUISICAO = 6
FALHAS_CONSECUTIVAS_MAXIMAS_INMET = 3
MAXIMO_ESTACOES_API = 60

ALIAS_ESTACAO = {
    "codigo_estacao": ["CD_ESTACAO"],
    "latitude": ["VL_LATITUDE"],
    "longitude": ["VL_LONGITUDE"],
    "uf": ["SG_ESTADO", "UF"],
}
ALIAS_DIARIO = {
    "data": ["DT_MEDICAO"],
    "precipitacao_mm": ["CHUVA"],
    "temp_max_c": ["TEM_MAX"],
    "temp_min_c": ["TEM_MIN"],
}
COLUNAS_PADRAO_CLIMA = ["codigo_estacao", "data", "precipitacao_mm", "temp_max_c", "temp_min_c"]


def criar_sessao_http(tentativas):
    politica = Retry(
        total=tentativas,
        connect=tentativas,
        read=tentativas,
        status=tentativas,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET"]),
        raise_on_status=False,
    )
    adaptador = HTTPAdapter(max_retries=politica)
    sessao = requests.Session()
    sessao.mount("https://", adaptador)
    sessao.mount("http://", adaptador)
    sessao.headers.update({"User-Agent": "radar-quebra-safra/1.0", "Accept": "application/json"})
    return sessao


def requisitar_json(sessao, url, timeout, parametros=None, vazio_se_nao_encontrado=False):
    try:
        resposta = sessao.get(url, params=parametros, timeout=timeout)
        if vazio_se_nao_encontrado and resposta.status_code == 404:
            return []
        resposta.raise_for_status()
        return json.loads(resposta.content.decode("utf-8"))
    except (requests.RequestException, ValueError) as erro:
        raise ErroIngestao(f"Falha ao consultar {url}: {erro}") from erro


def ler_json_seguro(caminho):
    try:
        return json.loads(Path(caminho).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def obter_com_cache(caminho, funcao_download, forcar_download):
    caminho = Path(caminho)
    if caminho.exists() and not forcar_download:
        dados = ler_json_seguro(caminho)
        if dados is not None:
            return dados
    try:
        dados = funcao_download()
    except ErroIngestao as erro:
        dados_cache = ler_json_seguro(caminho) if caminho.exists() else None
        if dados_cache is not None:
            print(f"    [aviso] download falhou, usando cache local {caminho.name}: {erro}")
            return dados_cache
        raise
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(json.dumps(dados, ensure_ascii=False), encoding="utf-8")
    return dados


def centroide_de_geometria(geometria):
    tipo = geometria.get("type")
    coordenadas = geometria.get("coordinates")
    if tipo == "Polygon":
        poligonos = [coordenadas]
    elif tipo == "MultiPolygon":
        poligonos = coordenadas
    else:
        return np.nan, np.nan
    soma_area = 0.0
    soma_x = 0.0
    soma_y = 0.0
    todos_vertices = []
    for poligono in poligonos:
        anel = np.asarray(poligono[0], dtype=float)
        todos_vertices.append(anel)
        x = anel[:, 0]
        y = anel[:, 1]
        x_prox = np.roll(x, -1)
        y_prox = np.roll(y, -1)
        produto_cruzado = x * y_prox - x_prox * y
        area = produto_cruzado.sum() / 2.0
        if area == 0:
            continue
        centro_x = ((x + x_prox) * produto_cruzado).sum() / (6.0 * area)
        centro_y = ((y + y_prox) * produto_cruzado).sum() / (6.0 * area)
        peso = abs(area)
        soma_area += peso
        soma_x += peso * centro_x
        soma_y += peso * centro_y
    if soma_area > 0:
        return soma_x / soma_area, soma_y / soma_area
    if todos_vertices:
        vertices = np.vstack(todos_vertices)
        return float(vertices[:, 0].mean()), float(vertices[:, 1].mean())
    return np.nan, np.nan


def baixar_municipios(sessao, config):
    pasta = config.caminho("data", "raw", "ibge_localidades")
    uf = config.uf.upper()
    timeout = config.timeout_http
    forcar = config.forcar_download
    info_uf = obter_com_cache(
        pasta / f"estado_{uf}.json",
        lambda: requisitar_json(sessao, f"{URL_LOCALIDADES}/estados/{uf}", timeout),
        forcar,
    )
    if not isinstance(info_uf, dict) or "id" not in info_uf:
        raise ErroIngestao(f"Resposta inesperada do IBGE Localidades para a UF {uf}.")
    codigo_uf = str(info_uf["id"])
    lista = obter_com_cache(
        pasta / f"municipios_{uf}.json",
        lambda: requisitar_json(sessao, f"{URL_LOCALIDADES}/estados/{codigo_uf}/municipios", timeout),
        forcar,
    )
    malha = obter_com_cache(
        pasta / f"malha_municipios_{uf}.geojson",
        lambda: requisitar_json(
            sessao,
            f"{URL_MALHAS}/{codigo_uf}",
            timeout * 3,
            {"intrarregiao": "municipio", "formato": "application/vnd.geo+json", "qualidade": "minima"},
        ),
        forcar,
    )
    cadastro = pd.DataFrame(
        [{"codigo_municipio": str(item.get("id")), "nome_municipio": item.get("nome")} for item in lista]
    )
    centroides = []
    for feicao in malha.get("features", []):
        longitude, latitude = centroide_de_geometria(feicao.get("geometry", {}))
        centroides.append(
            {
                "codigo_municipio": str(feicao.get("properties", {}).get("codarea")),
                "latitude": latitude,
                "longitude": longitude,
            }
        )
    centroides = pd.DataFrame(centroides)
    validar_colunas(cadastro, ["codigo_municipio", "nome_municipio"], "IBGE Localidades")
    validar_colunas(centroides, ["codigo_municipio", "latitude", "longitude"], "IBGE Malhas")
    municipios = cadastro.merge(centroides, on="codigo_municipio", how="inner")
    municipios["uf"] = uf
    return municipios, codigo_uf


def baixar_pam(sessao, config, codigo_uf):
    pasta = config.caminho("data", "raw", "sidra_pam")
    produto = CULTURAS_SIDRA[config.cultura]["codigo"]
    anos = list(range(config.ano_inicio, config.ano_fim + 1))
    blocos = [anos[i : i + ANOS_POR_REQUISICAO] for i in range(0, len(anos), ANOS_POR_REQUISICAO)]
    quadros = []
    for bloco in blocos:
        periodo = ",".join(str(ano) for ano in bloco)
        url = (
            f"{URL_SIDRA}/t/{TABELA_PAM}/n6/in%20n3%20{codigo_uf}/v/{VARIAVEIS_PAM}"
            f"/p/{periodo}/c{CLASSIFICACAO_PRODUTO}/{produto}"
        )
        arquivo = pasta / f"pam_{config.cultura}_{config.uf.upper()}_{bloco[0]}_{bloco[-1]}.json"
        dados = obter_com_cache(
            arquivo,
            lambda url=url: requisitar_json(sessao, url, config.timeout_http * 3),
            config.forcar_download,
        )
        if not isinstance(dados, list) or len(dados) < 2:
            raise ErroIngestao(f"SIDRA retornou resposta vazia para os anos {bloco[0]}-{bloco[-1]}.")
        registros = pd.DataFrame(dados[1:])
        validar_colunas(registros, ["D1C", "D2C", "D3C", "V"], "SIDRA PAM")
        quadros.append(
            registros.rename(
                columns={"D1C": "codigo_municipio", "D2C": "codigo_variavel", "D3C": "ano", "V": "valor_texto"}
            )[["codigo_municipio", "codigo_variavel", "ano", "valor_texto"]]
        )
    return pd.concat(quadros, ignore_index=True)


def primeira_chave_existente(registro, alternativas):
    for chave in alternativas:
        if chave in registro:
            return registro[chave]
    return None


def listar_estacoes_inmet_api(sessao, timeout):
    dados = requisitar_json(sessao, f"{URL_INMET}/estacoes/T", timeout)
    if not isinstance(dados, list) or not dados:
        raise ErroIngestao("INMET retornou lista de estacoes vazia ou em formato inesperado.")
    linhas = []
    for registro in dados:
        linha = {destino: primeira_chave_existente(registro, origens) for destino, origens in ALIAS_ESTACAO.items()}
        linhas.append(linha)
    estacoes = pd.DataFrame(linhas)
    if estacoes["codigo_estacao"].isna().all():
        raise ErroIngestao("INMET: nao foi possivel identificar o codigo das estacoes na resposta.")
    return estacoes


def baixar_clima_inmet_api(sessao, config, municipios):
    pasta = config.caminho("data", "raw", "inmet_clima", "api_cache")
    estacoes = listar_estacoes_inmet_api(sessao, min(config.timeout_http, 15.0))
    estacoes["latitude"] = pd.to_numeric(estacoes["latitude"], errors="coerce")
    estacoes["longitude"] = pd.to_numeric(estacoes["longitude"], errors="coerce")
    estacoes = estacoes.dropna(subset=["codigo_estacao", "latitude", "longitude"]).drop_duplicates("codigo_estacao")
    distancias = distancia_haversine_km(
        municipios["latitude"].to_numpy()[:, None],
        municipios["longitude"].to_numpy()[:, None],
        estacoes["latitude"].to_numpy()[None, :],
        estacoes["longitude"].to_numpy()[None, :],
    ).min(axis=0)
    estacoes = estacoes.assign(distancia_minima_km=distancias)
    estacoes = estacoes[estacoes["distancia_minima_km"] <= config.distancia_maxima_km]
    estacoes = estacoes.sort_values("distancia_minima_km").head(MAXIMO_ESTACOES_API)
    if estacoes.empty:
        raise ErroIngestao("INMET: nenhuma estacao automatica proxima dos municipios da UF.")
    registros = []
    falhas_consecutivas = 0
    consultas_sem_dados = 0
    for codigo in estacoes["codigo_estacao"]:
        for ano in range(config.ano_inicio - 1, config.ano_fim + 1):
            url = f"{URL_INMET}/estacao/diaria/{ano}-01-01/{ano}-12-31/{codigo}"
            arquivo = pasta / f"diario_{codigo}_{ano}.json"
            try:
                dados = obter_com_cache(
                    arquivo,
                    lambda url=url: requisitar_json(sessao, url, config.timeout_http, None, True),
                    config.forcar_download,
                )
                falhas_consecutivas = 0
            except ErroIngestao as erro:
                falhas_consecutivas += 1
                if falhas_consecutivas >= FALHAS_CONSECUTIVAS_MAXIMAS_INMET:
                    raise ErroIngestao(
                        f"INMET API instavel: {falhas_consecutivas} falhas consecutivas. Ultimo erro: {erro}"
                    ) from erro
                continue
            if not isinstance(dados, list) or not dados:
                consultas_sem_dados += 1
                continue
            for item in dados:
                linha = {destino: primeira_chave_existente(item, origens) for destino, origens in ALIAS_DIARIO.items()}
                linha["codigo_estacao"] = codigo
                registros.append(linha)
    if not registros:
        raise ErroIngestao(
            f"INMET API respondeu, mas nenhum registro diario foi obtido ({consultas_sem_dados} consultas sem dados)."
        )
    clima = pd.DataFrame(registros)[COLUNAS_PADRAO_CLIMA]
    return clima, estacoes[["codigo_estacao", "latitude", "longitude"]]


DESLOCAMENTO_UTC_PARA_LOCAL_HORAS = 3
MINIMO_HORAS_CHUVA_POR_DIA = 20
MINIMO_HORAS_TEMPERATURA_POR_DIA = 18


def normalizar_texto(texto):
    sem_acento = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode("ascii")
    return sem_acento.upper().strip()


def ler_cabecalho_bdmep(caminho):
    metadados = {}
    with open(caminho, "r", encoding="latin-1") as arquivo:
        for _ in range(8):
            linha = arquivo.readline()
            if ";" not in linha:
                continue
            chave, _, valor = linha.partition(";")
            metadados[normalizar_texto(chave).rstrip(":")] = valor.strip().rstrip(";")
    return metadados


def ler_arquivo_bdmep(caminho):
    metadados = ler_cabecalho_bdmep(caminho)
    codigo = metadados.get("CODIGO (WMO)") or Path(caminho).stem.split("_")[3]
    try:
        latitude = float(metadados["LATITUDE"].replace(",", "."))
        longitude = float(metadados["LONGITUDE"].replace(",", "."))
    except (KeyError, ValueError) as erro:
        raise ErroIngestao(f"Arquivo INMET sem latitude/longitude validas: {caminho}") from erro
    horario = pd.read_csv(caminho, sep=";", skiprows=8, decimal=",", encoding="latin-1", na_values=["-9999", "-9999,0"])
    nomes = {coluna: normalizar_texto(coluna) for coluna in horario.columns}
    coluna_data = next((c for c, n in nomes.items() if n.startswith("DATA")), None)
    coluna_chuva = next((c for c, n in nomes.items() if "PRECIPITACAO" in n), None)
    colunas_tmax = [c for c, n in nomes.items() if "TEMPERATURA MAXIMA" in n]
    colunas_tmin = [c for c, n in nomes.items() if "TEMPERATURA MINIMA" in n]
    if coluna_data is None or coluna_chuva is None or not colunas_tmax or not colunas_tmin:
        raise ErroIngestao(f"Formato INMET nao reconhecido em {caminho}.")
    coluna_hora = next((c for c, n in nomes.items() if n.startswith("HORA")), None)
    data_texto = horario[coluna_data].astype(str).str.replace("/", "-")
    if coluna_hora is not None:
        hora_inteira = pd.to_numeric(
            horario[coluna_hora].astype(str).str.extract(r"(\d{1,2})")[0], errors="coerce"
        ).fillna(0)
    else:
        hora_inteira = pd.Series(0, index=horario.index)
    instante_utc = pd.to_datetime(data_texto, errors="coerce") + pd.to_timedelta(hora_inteira, unit="h")
    instante_local = instante_utc - pd.Timedelta(hours=DESLOCAMENTO_UTC_PARA_LOCAL_HORAS)
    quadro = pd.DataFrame(
        {
            "data": instante_local.dt.normalize(),
            "precipitacao_mm": pd.to_numeric(horario[coluna_chuva], errors="coerce"),
            "temp_max_c": pd.to_numeric(horario[colunas_tmax[0]], errors="coerce"),
            "temp_min_c": pd.to_numeric(horario[colunas_tmin[0]], errors="coerce"),
        }
    ).dropna(subset=["data"])
    agrupado = quadro.groupby("data")
    horas_chuva = agrupado["precipitacao_mm"].count()
    horas_temperatura = agrupado["temp_max_c"].count()
    diario = agrupado.agg(
        precipitacao_mm=("precipitacao_mm", lambda s: s.sum(min_count=1)),
        temp_max_c=("temp_max_c", "max"),
        temp_min_c=("temp_min_c", "min"),
    )
    diario.loc[horas_chuva < MINIMO_HORAS_CHUVA_POR_DIA, "precipitacao_mm"] = np.nan
    diario.loc[horas_temperatura < MINIMO_HORAS_TEMPERATURA_POR_DIA, ["temp_max_c", "temp_min_c"]] = np.nan
    diario = diario.reset_index()
    diario["codigo_estacao"] = codigo
    return diario[COLUNAS_PADRAO_CLIMA], {"codigo_estacao": codigo, "latitude": latitude, "longitude": longitude}


def baixar_historico_inmet_zip(sessao, config):
    pasta_zip = config.caminho("data", "raw", "inmet_clima", "zips")
    pasta_csv = config.caminho("data", "raw", "inmet_clima", "bdmep")
    pasta_zip.mkdir(parents=True, exist_ok=True)
    pasta_csv.mkdir(parents=True, exist_ok=True)
    marcador_uf = f"_{config.uf.upper()}_"
    extraidos = 0
    anos_sem_arquivo = []
    for ano in range(config.ano_inicio - 1, config.ano_fim + 1):
        destino = pasta_zip / f"{ano}.zip"
        if not (destino.exists() and zipfile.is_zipfile(destino)):
            url = f"{URL_INMET_HISTORICO}/{ano}.zip"
            parcial = destino.with_suffix(".part")
            try:
                with sessao.get(url, stream=True, timeout=(config.timeout_http, 120)) as resposta:
                    resposta.raise_for_status()
                    tamanho_mb = int(resposta.headers.get("Content-Length", 0)) / 1_000_000
                    print(f"    baixando historico INMET {ano} ({tamanho_mb:.0f} MB)...", flush=True)
                    with open(parcial, "wb") as arquivo:
                        for pedaco in resposta.iter_content(chunk_size=1_048_576):
                            arquivo.write(pedaco)
                parcial.replace(destino)
            except (requests.RequestException, OSError) as erro:
                if parcial.exists():
                    parcial.unlink()
                anos_sem_arquivo.append(ano)
                print(f"    [aviso] historico INMET {ano} indisponivel: {erro}")
                continue
        try:
            with zipfile.ZipFile(destino) as pacote:
                for membro in pacote.namelist():
                    nome = Path(membro).name
                    if nome.upper().startswith("INMET_") and marcador_uf in nome.upper() and nome.lower().endswith(".csv"):
                        alvo = pasta_csv / nome
                        if not alvo.exists():
                            alvo.write_bytes(pacote.read(membro))
                        extraidos += 1
        except (zipfile.BadZipFile, OSError) as erro:
            anos_sem_arquivo.append(ano)
            print(f"    [aviso] zip {ano} invalido, removendo: {erro}")
            destino.unlink(missing_ok=True)
    if extraidos == 0:
        raise ErroIngestao(
            "Historico INMET (zip anual) nao forneceu arquivos para a UF. Anos com falha: "
            f"{anos_sem_arquivo}. Baixe manualmente em portal.inmet.gov.br (Dados Historicos) e coloque os "
            "arquivos INMET_*.CSV em data/raw/inmet_clima/bdmep/."
        )
    return extraidos


def ano_do_arquivo_bdmep_esta_no_intervalo(nome, ano_minimo, ano_maximo):
    achado = re.search(r"_(\d{2})-(\d{2})-(\d{4})_A_", nome)
    if achado is None:
        return True
    return ano_minimo <= int(achado.group(3)) <= ano_maximo


def carregar_clima_local(config):
    pasta = config.caminho("data", "raw", "inmet_clima")
    if not pasta.exists():
        raise ErroIngestao(f"Pasta de clima local inexistente: {pasta}")
    arquivos_clima = sorted(pasta.glob("clima_diario*.csv"))
    arquivos_estacoes = sorted(pasta.glob("estacoes*.csv"))
    pastas_bdmep = [pasta, pasta / "bdmep"]
    marcador_uf = f"_{config.uf.upper()}_"
    arquivos_bdmep = sorted(
        arquivo
        for pasta_busca in pastas_bdmep
        if pasta_busca.exists()
        for arquivo in pasta_busca.iterdir()
        if arquivo.is_file()
        and arquivo.name.upper().startswith("INMET_")
        and arquivo.suffix.lower() == ".csv"
        and marcador_uf in arquivo.name.upper()
        and ano_do_arquivo_bdmep_esta_no_intervalo(arquivo.name, config.ano_inicio - 1, config.ano_fim)
    )
    quadros_clima = []
    quadros_estacoes = []
    if arquivos_clima and arquivos_estacoes:
        for arquivo in arquivos_clima:
            quadro = pd.read_csv(arquivo, dtype={"codigo_estacao": "string"})
            validar_colunas(quadro, COLUNAS_PADRAO_CLIMA, arquivo.name)
            quadros_clima.append(quadro[COLUNAS_PADRAO_CLIMA])
        for arquivo in arquivos_estacoes:
            quadro = pd.read_csv(arquivo, dtype={"codigo_estacao": "string"})
            validar_colunas(quadro, ["codigo_estacao", "latitude", "longitude"], arquivo.name)
            quadros_estacoes.append(quadro[["codigo_estacao", "latitude", "longitude"]])
    falhas_bdmep = []
    for arquivo in arquivos_bdmep:
        try:
            diario, estacao = ler_arquivo_bdmep(arquivo)
        except (ErroIngestao, ValueError, OSError, pd.errors.ParserError) as erro:
            falhas_bdmep.append(f"{arquivo.name}: {erro}")
            continue
        quadros_clima.append(diario)
        quadros_estacoes.append(pd.DataFrame([estacao]))
    if falhas_bdmep:
        print(f"    [aviso] {len(falhas_bdmep)} arquivo(s) INMET ignorados por formato invalido.")
    if not quadros_clima or not quadros_estacoes:
        raise ErroIngestao(
            "Nenhum dado climatico local utilizavel em data/raw/inmet_clima/. "
            "Forneca clima_diario*.csv + estacoes*.csv (esquema do README) ou arquivos INMET_*.CSV do BDMEP."
        )
    clima = pd.concat(quadros_clima, ignore_index=True)
    estacoes = pd.concat(quadros_estacoes, ignore_index=True).drop_duplicates("codigo_estacao")
    return clima, estacoes


def gerar_clima_sintetico_para_teste(config, municipios):
    gerador = np.random.default_rng(config.semente)
    quantidade = 12
    latitudes = gerador.uniform(municipios["latitude"].min() - 0.3, municipios["latitude"].max() + 0.3, quantidade)
    longitudes = gerador.uniform(municipios["longitude"].min() - 0.3, municipios["longitude"].max() + 0.3, quantidade)
    datas = pd.date_range(f"{config.ano_inicio - 1}-01-01", f"{config.ano_fim}-12-31", freq="D")
    dia_do_ano = datas.dayofyear.to_numpy()
    sazonal = np.sin(2.0 * np.pi * (dia_do_ano - 30) / 365.25)
    anos_unicos = np.unique(datas.year)
    quadros = []
    estacoes = []
    for indice in range(quantidade):
        codigo = f"SINT{indice:03d}"
        fator_ano = dict(zip(anos_unicos, gerador.uniform(0.6, 1.4, len(anos_unicos))))
        fator = datas.year.map(fator_ano).to_numpy(dtype=float)
        chove = gerador.random(len(datas)) < (0.30 + 0.12 * sazonal)
        chuva = np.where(chove, gerador.exponential(9.0, len(datas)) * fator, 0.0)
        tmax = 27.0 + 5.0 * sazonal + gerador.normal(0.0, 2.0, len(datas))
        tmin = tmax - 9.0 + gerador.normal(0.0, 1.0, len(datas))
        ausente = gerador.random(len(datas)) < 0.02
        quadro = pd.DataFrame(
            {
                "codigo_estacao": codigo,
                "data": datas,
                "precipitacao_mm": np.where(ausente, np.nan, chuva),
                "temp_max_c": np.where(ausente, np.nan, tmax),
                "temp_min_c": np.where(ausente, np.nan, tmin),
            }
        )
        quadros.append(quadro)
        estacoes.append({"codigo_estacao": codigo, "latitude": latitudes[indice], "longitude": longitudes[indice]})
    clima = pd.concat(quadros, ignore_index=True)
    estacoes = pd.DataFrame(estacoes)
    pasta = config.caminho("data", "raw", "inmet_clima", "_sintetico_teste")
    pasta.mkdir(parents=True, exist_ok=True)
    clima.to_csv(pasta / "clima_diario_sintetico.csv", index=False)
    estacoes.to_csv(pasta / "estacoes_sinteticas.csv", index=False)
    return clima, estacoes


def obter_clima(sessao, config, municipios):
    modo = config.modo_clima
    motivos = []
    if modo == "sintetico_teste":
        clima, estacoes = gerar_clima_sintetico_para_teste(config, municipios)
        return clima, estacoes, "sintetico_apenas_teste"
    if modo in ("auto", "api"):
        try:
            clima, estacoes = baixar_clima_inmet_api(sessao, config, municipios)
            return clima, estacoes, "inmet_api"
        except (ErroIngestao, ErroValidacao, KeyError, ValueError) as erro:
            motivos.append(f"API INMET: {erro}")
            print(f"    [aviso] API do INMET indisponivel ({erro}). Acionando fallback local.")
            if modo == "api":
                raise ErroIngestao(f"Modo 'api' solicitado e a API falhou: {erro}") from erro
    try:
        clima, estacoes = carregar_clima_local(config)
        return clima, estacoes, "inmet_local"
    except (ErroIngestao, ErroValidacao) as erro:
        motivos.append(f"Local: {erro}")
        if modo == "local":
            raise ErroIngestao(f"Modo 'local' solicitado: {erro}") from erro
    if modo in ("auto", "historico_zip"):
        try:
            print("    [aviso] tentando o historico anual do INMET (arquivos zip, podem ter centenas de MB por ano).")
            baixar_historico_inmet_zip(sessao, config)
            clima, estacoes = carregar_clima_local(config)
            return clima, estacoes, "inmet_historico_zip"
        except (ErroIngestao, ErroValidacao) as erro:
            motivos.append(f"Historico zip: {erro}")
    raise ErroIngestao(
        "Nao foi possivel obter dados meteorologicos do INMET. Detalhes: "
        + " | ".join(motivos)
        + ". Coloque arquivos em data/raw/inmet_clima/ ou use --modo-clima sintetico_teste apenas para teste tecnico."
    )
