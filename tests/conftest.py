import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import Configuracao
from src.limpeza_e_pareamento import COLUNAS_CLIMA


@pytest.fixture
def config(tmp_path):
    return Configuracao(ano_inicio=2003, ano_fim=2023, raiz=tmp_path, n_bootstrap=200, n_trials=2)


@pytest.fixture
def base_bruta():
    gerador = np.random.default_rng(7)
    linhas = []
    for indice in range(12):
        codigo = f"41{indice:05d}"
        nivel = 2000 + 100 * indice
        for ano in range(2003, 2024):
            rendimento = nivel + 60 * (ano - 2003) + gerador.normal(0, 150)
            linha = {
                "codigo_municipio": codigo,
                "ano": ano,
                "rendimento_kgha": float(rendimento),
                "area_colhida_ha": float(1000 + 10 * ano + indice),
                "area_plantada_ha": float(1010 + 10 * ano + indice),
                "latitude": -24.0 - 0.1 * indice,
                "longitude": -51.0 - 0.1 * indice,
                "distancia_estacao_km": 30.0,
                "cobertura_clima": 1.0,
                "estacao_reserva": 0,
            }
            for coluna in COLUNAS_CLIMA:
                linha[coluna] = float(gerador.normal(100, 10))
            linhas.append(linha)
    return pd.DataFrame(linhas)
