"""Configuracao central do assistente: caminhos, modelos, limiares e parametros."""

from pathlib import Path

# ============================================================
# 1. CAMINHOS DO PROJETO
# ============================================================

PASTA_CODIGO = Path(__file__).resolve().parent
PASTA_PROJETO = PASTA_CODIGO.parent
CAMINHO_FAQ = PASTA_PROJETO / "corpus" / "faq.json"
CAMINHO_PERGUNTAS = PASTA_PROJETO / "perguntas_avaliacao.csv"
PASTA_RESULTADOS = PASTA_PROJETO / "resultados"

# ============================================================
# 2. MODELOS
# ============================================================

# Modelo de embeddings pre-treinado (sentence-transformers), multilingue, ~118 milhoes de parametros.
MODELO_EMBEDDINGS = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Dois modelos de linguagem locais (Ollama): um menor (SLM) e um maior.
MODELOS_LINGUAGEM = {
    "menor": "qwen2.5:1.5b",
    "maior": "llama3.2:3b",
}

# Endereco do servidor local do Ollama. Nada sai da maquina.
URL_OLLAMA = "http://localhost:11434"

# Mesmo prompt e temperatura 0 nos dois modelos, para a comparacao ser justa e repetivel.
TEMPERATURA = 0.0
SEMENTE_MODELO = 42
MAXIMO_TOKENS_RESPOSTA = 200
TEMPO_LIMITE_SEGUNDOS = 120

# ============================================================
# 3. BUSCA E GUARDA
# ============================================================

# Quantidade de documentos devolvidos pela busca (os 3 mais proximos).
QUANTIDADE_DOCUMENTOS = 3

# Metodo de busca usado pelo assistente no dia a dia: "embeddings" ou "tfidf".
METODO_BUSCA_PADRAO = "embeddings"

# Se a busca recebe a pergunta expandida pela rede. Medido em resultados/busca_resumo.csv:
# a rede sobe o acerto@3 do TF-IDF (10/13 -> 11/13), mas derruba o acerto@1 dos embeddings
# (10/13 -> 8/13), porque os termos acrescentados puxam o vetor para outros documentos.
# A guarda usa a pergunta expandida nos dois casos (fato termo_do_dominio).
EXPANDIR_PERGUNTA_NA_BUSCA = {
    "tfidf": True,
    "embeddings": False,
}

# Limiar escolhido a mao, ANTES do ajuste genetico, olhando so a escala de cada metodo.
# O fato documento_encontrado da guarda e "maior similaridade >= limiar".
LIMIARES_MANUAIS = {
    "tfidf": 0.20,
    "embeddings": 0.50,
}

# Limiar usado pelo assistente: valores encontrados pelo AG (copiados de resultados/ajuste_genetico.csv).
# Com eles a guarda acerta 14/15 nas duas buscas, contra 13/15 dos limiares manuais.
# Se a FAQ ou as perguntas mudarem, rode experimentos.py de novo e atualize estes numeros.
LIMIARES = {
    "tfidf": 0.069,
    "embeddings": 0.316,
}

# ============================================================
# 4. AJUSTE GENETICO (exigencia extra C)
# ============================================================

TAMANHO_POPULACAO = 20
NUMERO_GERACOES = 30
TAMANHO_TORNEIO = 3
TAXA_MUTACAO = 0.3
DESVIO_MUTACAO = 0.05
QUANTIDADE_ELITE = 2
SEMENTE_AG = 42
