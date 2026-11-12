"""Busca por similaridade (Aula 07): TF-IDF contra embeddings, cosseno e os 3 documentos mais proximos."""

import json
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from configuracao import CAMINHO_FAQ, EXPANDIR_PERGUNTA_NA_BUSCA, MODELO_EMBEDDINGS, QUANTIDADE_DOCUMENTOS
from rede_semantica import normalizar_texto

# Palavras vazias do portugues (ja normalizadas, sem acento). Sem retira-las, o TF-IDF
# aproxima perguntas e documentos so porque os dois tem "que", "o", "em"...
PALAVRAS_VAZIAS = [
    "a", "ao", "aos", "as", "ate", "com", "como", "da", "das", "de", "do", "dos", "e", "ela", "elas",
    "ele", "eles", "em", "entre", "era", "essa", "esse", "esta", "estao", "este", "eu", "foi", "ha",
    "isso", "isto", "ja", "la", "lhe", "mais", "mas", "me", "mesmo", "meu", "minha", "muito", "na",
    "nas", "nao", "no", "nos", "num", "numa", "o", "os", "ou", "para", "pela", "pelas", "pelo",
    "pelos", "por", "porque", "pra", "qual", "quais", "quando", "que", "quem", "se", "sem", "ser",
    "seu", "sua", "so", "sobre", "tambem", "te", "tem", "ter", "um", "uma", "umas", "uns", "voce",
    "vai", "posso", "pode", "faz", "fazer", "dar", "tudo", "cada", "depois", "antes", "sao",
]


# ============================================================
# 1. CORPUS E FUNCOES COMUNS
# ============================================================

# Le a FAQ (lista de documentos com id, titulo e texto) do arquivo JSON do corpus.
def carregar_faq(caminho=CAMINHO_FAQ):
    with open(caminho, encoding="utf-8") as arquivo:
        return json.load(arquivo)


# Junta titulo e texto: e esse conteudo que vira vetor e que entra no prompt.
def texto_do_documento(documento):
    return f"{documento['titulo']}. {documento['texto']}"


# Calcula o cosseno entre um vetor e cada linha da matriz: (A . B) / (|A| |B|), com 0 se algum for nulo.
def similaridade_cosseno(matriz, vetor):
    normas = np.linalg.norm(matriz, axis=1) * np.linalg.norm(vetor)
    produtos = matriz @ vetor
    return np.divide(produtos, normas, out=np.zeros_like(produtos, dtype=float), where=normas > 0)


# Escolhe o texto que vai para a busca: a pergunta expandida pela rede ou a original (ver configuracao).
def texto_para_busca(pergunta, texto_expandido, nome_busca):
    return texto_expandido if EXPANDIR_PERGUNTA_NA_BUSCA.get(nome_busca, True) else pergunta


# Ordena as similaridades e devolve os k documentos mais proximos como (id, similaridade).
def mais_proximos(similaridades, documentos, k=QUANTIDADE_DOCUMENTOS):
    ordem = np.argsort(-similaridades, kind="stable")[:k]
    return [(documentos[i]["id"], float(similaridades[i])) for i in ordem]


# ============================================================
# 2. BUSCA COM TF-IDF (conta palavras, nao baixa modelo)
# ============================================================

class BuscaTfidf:
    """Busca lexical: so acha o documento se a pergunta tiver as mesmas palavras."""

    nome = "tfidf"

    # Ajusta o vocabulario TF-IDF nos documentos da FAQ e guarda a matriz documento x termo.
    def __init__(self, documentos, remover_palavras_vazias=True):
        self.documentos = documentos
        self.vetorizador = TfidfVectorizer(
            preprocessor=normalizar_texto,
            stop_words=PALAVRAS_VAZIAS if remover_palavras_vazias else None,
        )
        textos = [texto_do_documento(d) for d in documentos]
        self.matriz = self.vetorizador.fit_transform(textos).toarray()

    # Transforma a pergunta em vetor TF-IDF e devolve os 3 documentos de maior cosseno.
    def buscar(self, pergunta, k=QUANTIDADE_DOCUMENTOS):
        if not normalizar_texto(pergunta):
            return []
        vetor = self.vetorizador.transform([pergunta]).toarray()[0]
        return mais_proximos(similaridade_cosseno(self.matriz, vetor), self.documentos, k)


# ============================================================
# 3. BUSCA COM EMBEDDINGS (representa o sentido da frase)
# ============================================================

class BuscaEmbeddings:
    """Busca semantica: um modelo pre-treinado transforma cada frase em um vetor de sentido."""

    nome = "embeddings"

    # Carrega o modelo de embeddings (baixa na primeira vez) e calcula o vetor de cada documento.
    def __init__(self, documentos, nome_modelo=MODELO_EMBEDDINGS):
        from sentence_transformers import SentenceTransformer  # importado aqui: so quem usa paga o tempo

        self.documentos = documentos
        inicio = perf_counter()
        self.modelo = SentenceTransformer(nome_modelo)
        self.tempo_carregamento = perf_counter() - inicio
        textos = [texto_do_documento(d) for d in documentos]
        self.matriz = self.modelo.encode(textos, convert_to_numpy=True)

    # Transforma a pergunta em embedding e devolve os 3 documentos de maior cosseno.
    def buscar(self, pergunta, k=QUANTIDADE_DOCUMENTOS):
        if not normalizar_texto(pergunta):
            return []
        vetor = self.modelo.encode([pergunta], convert_to_numpy=True)[0]
        return mais_proximos(similaridade_cosseno(self.matriz, vetor), self.documentos, k)


# ============================================================
# 4. FABRICA DE BUSCADORES
# ============================================================

# Cria o buscador pedido; se os embeddings nao carregarem (sem biblioteca ou sem internet), usa TF-IDF.
def criar_buscador(metodo, documentos):
    if metodo == "embeddings":
        try:
            return BuscaEmbeddings(documentos)
        except Exception as erro:  # o assistente nao pode quebrar por falta do modelo
            print(f"[aviso] embeddings indisponiveis ({type(erro).__name__}: {erro}). Usando TF-IDF.")
    return BuscaTfidf(documentos)
