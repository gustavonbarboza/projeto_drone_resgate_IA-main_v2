"""Rede semantica do dominio (Aula 06): sinonimos e heranca usados para expandir a pergunta."""

import re
import unicodedata

# ============================================================
# 1. RELACOES DA REDE
# ============================================================

# Cada relacao e uma tripla (termo, tipo_da_relacao, termo_relacionado).
# - "sinonimo_de": o usuario escreveu outra palavra para o mesmo conceito.
# - "e_um": heranca; o conceito filho herda o vocabulario do conceito pai.
# Os termos ja estao normalizados (minusculas e sem acento), como em normalizar_texto.
RELACOES = [
    # Sinonimos
    ("vant", "sinonimo_de", "drone"),
    ("aeronave", "sinonimo_de", "drone"),
    ("barro", "sinonimo_de", "lama"),
    ("conexao", "sinonimo_de", "sinal"),
    ("trajeto", "sinonimo_de", "caminho"),
    ("percurso", "sinonimo_de", "caminho"),
    ("rota", "sinonimo_de", "caminho"),
    ("pessoa ilhada", "sinonimo_de", "vitima"),
    ("enchente", "sinonimo_de", "area alagada"),
    ("inundacao", "sinonimo_de", "area alagada"),
    ("aterrissar", "sinonimo_de", "pousar"),
    ("rajada", "sinonimo_de", "vento"),
    ("busca em largura", "sinonimo_de", "bfs"),
    ("custo uniforme", "sinonimo_de", "ucs"),
    # Heranca (e_um)
    ("quadricoptero", "e_um", "drone"),
    ("lama", "e_um", "terreno"),
    ("agua rasa", "e_um", "terreno"),
    ("asfalto", "e_um", "terreno"),
    ("bfs", "e_um", "algoritmo de busca"),
    ("ucs", "e_um", "algoritmo de busca"),
    ("a estrela", "e_um", "algoritmo de busca"),
]


# ============================================================
# 2. FUNCOES DA REDE
# ============================================================

# Deixa o texto em minusculas, sem acentos e sem pontuacao, trocando "A*" por "a estrela".
def normalizar_texto(texto):
    if not texto:
        return ""
    texto = texto.lower().replace("a*", "a estrela")
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(letra for letra in texto if not unicodedata.combining(letra))
    texto = re.sub(r"[^a-z0-9]+", " ", texto)
    return texto.strip()


# Verifica se o termo aparece como palavra inteira no texto, aceitando plural com "s".
def contem_termo(texto_normalizado, termo):
    padrao = r"\b" + re.escape(termo) + r"s?\b"
    return re.search(padrao, texto_normalizado) is not None


# Acrescenta a pergunta os termos ligados pela rede e devolve o texto expandido e as relacoes usadas.
def expandir_pergunta(pergunta):
    texto = normalizar_texto(pergunta)
    termos_acrescentados = []
    relacoes_usadas = []

    mudou = True
    while mudou:  # repete para seguir cadeias, ex.: busca em largura -> bfs -> algoritmo de busca
        mudou = False
        for origem, tipo, destino in RELACOES:
            if contem_termo(texto, origem) and not contem_termo(texto, destino):
                texto = texto + " " + destino
                termos_acrescentados.append(destino)
                relacoes_usadas.append((origem, tipo, destino))
                mudou = True

    if termos_acrescentados:
        texto_expandido = pergunta.strip() + " " + " ".join(termos_acrescentados)
    else:
        texto_expandido = pergunta.strip()
    return texto_expandido, relacoes_usadas


# Escreve as relacoes usadas na expansao em uma linha legivel para o rastro.
def descrever_relacoes(relacoes_usadas):
    if not relacoes_usadas:
        return "nenhuma relacao da rede foi usada"
    return "; ".join(f"{origem} --{tipo}--> {destino}" for origem, tipo, destino in relacoes_usadas)
