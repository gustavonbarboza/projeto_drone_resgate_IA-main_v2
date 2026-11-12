"""Baixa os modelos usados pelo projeto: o de embeddings (Hugging Face) e os dois de linguagem (Ollama).

Uso:
    python codigo/baixar_modelos.py
"""

import shutil
import subprocess

from configuracao import MODELO_EMBEDDINGS, MODELOS_LINGUAGEM
from modelos import listar_modelos_instalados


# Baixa (na primeira vez) e testa o modelo de embeddings do sentence-transformers.
def baixar_embeddings():
    from sentence_transformers import SentenceTransformer

    print(f"Baixando/carregando {MODELO_EMBEDDINGS} ...")
    modelo = SentenceTransformer(MODELO_EMBEDDINGS)
    dimensao = modelo.encode(["teste"]).shape[1]
    print(f"  ok: embeddings com {dimensao} dimensoes")


# Roda "ollama pull" para cada modelo de linguagem da configuracao.
def baixar_modelos_linguagem():
    if shutil.which("ollama") is None:
        print("Ollama nao encontrado. Instale em https://ollama.com/download e rode este script de novo.")
        return
    for apelido, nome in MODELOS_LINGUAGEM.items():
        print(f"Baixando modelo {apelido}: {nome} ...")
        subprocess.run(["ollama", "pull", nome], check=False)
    instalados = listar_modelos_instalados()
    if instalados is None:
        print("Os modelos foram baixados, mas o servidor nao respondeu. Rode: ollama serve")
    else:
        print("Modelos no Ollama:", ", ".join(instalados))


if __name__ == "__main__":
    baixar_embeddings()
    baixar_modelos_linguagem()
