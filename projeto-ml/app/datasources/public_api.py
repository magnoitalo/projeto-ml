"""
Adapter para fontes de dados públicas.
Fontes suportadas: PRF (acidentes), IBGE, dados.gov.br
"""

import requests
import pandas as pd
from pathlib import Path

PRF_BASE_URL = "https://www.gov.br/prf/pt-br/acesso-a-informacao/dados-abertos/dados-abertos-acidentes"

# Caminho base do projeto (duas pastas acima deste arquivo)
BASE_DIR = Path(__file__).resolve().parent.parent.parent


def fetch_prf_accidents(year: int = 2023) -> pd.DataFrame:
    """
    Lê os dados de acidentes da PRF a partir do CSV local.
    Fonte: https://www.gov.br/prf/pt-br/acesso-a-informacao/dados-abertos
    Acesso: 2025-06-05  |  Licença: Dados Abertos (CC BY)

    O arquivo deve estar em: data/raw/datatran{year}.csv
    Download manual em: https://www.gov.br/prf/pt-br/acesso-a-informacao/dados-abertos/dados-abertos-acidentes
    """
    csv_path = BASE_DIR / "data" / "raw" / f"datatran{year}.csv"

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {csv_path}\n"
            f"Baixe o CSV de {year} em {PRF_BASE_URL} e salve em data/raw/datatran{year}.csv"
        )

    # Tenta utf-8 primeiro, depois latin-1 (encoding comum nos arquivos PRF)
    for encoding in ["utf-8", "latin-1", "cp1252"]:
        try:
            df = pd.read_csv(csv_path, sep=";", encoding=encoding, low_memory=False)
            print(f"✅ Dataset PRF {year} carregado: {len(df):,} registros | encoding: {encoding}")
            return df
        except UnicodeDecodeError:
            continue

    raise ValueError(f"Não foi possível ler {csv_path} — tente outro encoding.")


def fetch_ibge_municipios() -> pd.DataFrame:
    """
    Retorna lista de municípios brasileiros via API IBGE.
    Fonte: https://servicodados.ibge.gov.br/api/v1/localidades/municipios
    """
    url = "https://servicodados.ibge.gov.br/api/v1/localidades/municipios"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return pd.json_normalize(response.json())
