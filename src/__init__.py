from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

RAIZ_PROJETO = Path(__file__).resolve().parent.parent

CULTURAS_SIDRA = {
    "soja": {"codigo": "40124", "ciclo": (10, 3)},
    "milho": {"codigo": "40122", "ciclo": (10, 5)},
    "trigo": {"codigo": "40127", "ciclo": (5, 10)},
    "arroz": {"codigo": "40102", "ciclo": (10, 3)},
    "feijao": {"codigo": "40112", "ciclo": (10, 5)},
    "cana": {"codigo": "40106", "ciclo": (4, 3)},
}

CULTURAS_EXPERIMENTAIS = ("milho", "trigo", "arroz", "feijao", "cana")

MODOS_CLIMA = ("auto", "api", "local", "historico_zip", "sintetico_teste")


class ErroIngestao(RuntimeError):
    pass


class ErroValidacao(ValueError):
    pass


class ErroVazamento(AssertionError):
    pass


@dataclass(frozen=True)
class Configuracao:
    uf: str = "PR"
    cultura: str = "soja"
    ano_inicio: int = 2003
    ano_fim: int = 2023
    anos_validacao: int = 4
    anos_teste: int = 3
    defasagem_publicacao_anos: int = 2
    ciclo_mes_inicio: Optional[int] = None
    ciclo_mes_fim: Optional[int] = None
    distancia_maxima_km: float = 150.0
    cobertura_minima: float = 0.8
    limiar_quebra: float = 0.85
    margem_equivalencia: float = 0.05
    alvo_modelagem: str = "razao"
    n_trials: int = 25
    n_bootstrap: int = 1000
    semente: int = 42
    modo_clima: str = "auto"
    timeout_http: float = 20.0
    tentativas_http: int = 3
    forcar_download: bool = False
    raiz: Path = RAIZ_PROJETO

    def ciclo(self):
        padrao = CULTURAS_SIDRA[self.cultura]["ciclo"]
        inicio = self.ciclo_mes_inicio if self.ciclo_mes_inicio is not None else padrao[0]
        fim = self.ciclo_mes_fim if self.ciclo_mes_fim is not None else padrao[1]
        return int(inicio), int(fim)

    def cultura_experimental(self):
        return self.cultura in CULTURAS_EXPERIMENTAIS

    def validar(self):
        if self.cultura not in CULTURAS_SIDRA:
            raise ErroValidacao(
                f"Cultura '{self.cultura}' nao suportada. Opcoes: {sorted(CULTURAS_SIDRA)}"
            )
        if not (isinstance(self.uf, str) and len(self.uf) == 2 and self.uf.isalpha()):
            raise ErroValidacao(f"UF invalida: '{self.uf}'. Use a sigla com duas letras.")
        if self.modo_clima not in MODOS_CLIMA:
            raise ErroValidacao(f"modo_clima invalido: '{self.modo_clima}'. Opcoes: {MODOS_CLIMA}")
        inicio, fim = self.ciclo()
        if not (1 <= inicio <= 12 and 1 <= fim <= 12):
            raise ErroValidacao("Meses do ciclo devem estar entre 1 e 12.")
        if self.defasagem_publicacao_anos < 1:
            raise ErroValidacao("defasagem_publicacao_anos deve ser maior ou igual a 1.")
        if self.anos_teste < 1 or self.anos_validacao < 1:
            raise ErroValidacao("anos_teste e anos_validacao devem ser maiores ou iguais a 1.")
        if self.ano_fim < self.ano_inicio:
            raise ErroValidacao("ano_fim deve ser maior ou igual a ano_inicio.")
        anos_totais = self.ano_fim - self.ano_inicio + 1
        minimo = self.anos_teste + self.anos_validacao + self.defasagem_publicacao_anos + 6
        if anos_totais < minimo:
            raise ErroValidacao(
                f"Janela de {anos_totais} anos insuficiente. Minimo para estes parametros: {minimo}."
            )
        if not (0.0 < self.cobertura_minima <= 1.0):
            raise ErroValidacao("cobertura_minima deve estar em (0, 1].")
        if not (0.0 < self.limiar_quebra < 1.0):
            raise ErroValidacao("limiar_quebra deve estar em (0, 1).")
        if self.alvo_modelagem not in ("razao", "absoluto"):
            raise ErroValidacao("alvo_modelagem deve ser 'razao' ou 'absoluto'.")
        if not (0.0 < self.margem_equivalencia < 1.0):
            raise ErroValidacao("margem_equivalencia deve estar em (0, 1).")
        if self.distancia_maxima_km <= 0:
            raise ErroValidacao("distancia_maxima_km deve ser positiva.")
        return self

    def caminho(self, *partes):
        return Path(self.raiz).joinpath(*partes)

    def criar_pastas(self):
        pastas = [
            ("data", "raw", "sidra_pam"),
            ("data", "raw", "ibge_localidades"),
            ("data", "raw", "inmet_clima"),
            ("data", "interim"),
            ("data", "processed"),
            ("models",),
            ("reports", "figures"),
        ]
        for partes in pastas:
            self.caminho(*partes).mkdir(parents=True, exist_ok=True)

    def como_dicionario(self):
        dados = asdict(self)
        dados["raiz"] = str(self.raiz)
        return dados
