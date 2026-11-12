"""Exigencia extra C (Unidade 8): algoritmo genetico que ajusta o limiar da busca.

Individuo = um limiar entre 0 e 1. Aptidao = quantas das 15 perguntas a guarda decide certo com esse limiar.
Desempate: entre limiares com os mesmos acertos, vence o que tem maior margem (fica mais longe das
similaridades das perguntas), porque um limiar colado em uma similaridade erra com qualquer mudanca pequena.
"""

import random

from configuracao import (DESVIO_MUTACAO, NUMERO_GERACOES, QUANTIDADE_ELITE, SEMENTE_AG,
                          TAMANHO_POPULACAO, TAMANHO_TORNEIO, TAXA_MUTACAO)
from busca import texto_para_busca
from guarda import avaliar_pergunta
from rede_semantica import expandir_pergunta


# Passa cada pergunta pela rede e pela busca uma unica vez e guarda a maior similaridade (o AG so muda o limiar).
def preparar_casos(perguntas, buscador):
    casos = []
    for item in perguntas:
        texto_expandido, _ = expandir_pergunta(item["pergunta"])
        encontrados = buscador.buscar(texto_para_busca(item["pergunta"], texto_expandido, buscador.nome))
        casos.append({
            "id": item["id"],
            "pergunta": item["pergunta"],
            "texto_expandido": texto_expandido,
            "maior_similaridade": encontrados[0][1] if encontrados else 0.0,
            "decisao_esperada": item["decisao_esperada"],
        })
    return casos


# Aptidao: numero de perguntas em que a decisao da guarda com este limiar e igual a decisao esperada.
def calcular_aptidao(limiar, casos):
    acertos = 0
    for caso in casos:
        decisao = avaliar_pergunta(caso["pergunta"], caso["texto_expandido"], caso["maior_similaridade"], limiar)["decisao"]
        acertos += decisao == caso["decisao_esperada"]
    return acertos


# Margem: menor distancia entre o limiar e a maior similaridade de alguma pergunta (criterio de desempate).
def calcular_margem(limiar, casos):
    return min(abs(caso["maior_similaridade"] - limiar) for caso in casos)


# Nota usada para comparar individuos: primeiro os acertos, depois a margem.
def avaliar_individuo(limiar, casos):
    return (calcular_aptidao(limiar, casos), calcular_margem(limiar, casos))


# Cria a populacao inicial com limiares sorteados uniformemente entre 0 e 1.
def criar_populacao(gerador, tamanho=TAMANHO_POPULACAO):
    return [gerador.random() for _ in range(tamanho)]


# Selecao por torneio: sorteia alguns individuos e devolve o de melhor nota.
def selecionar_por_torneio(populacao, notas, gerador, tamanho=TAMANHO_TORNEIO):
    competidores = gerador.sample(range(len(populacao)), tamanho)
    vencedor = max(competidores, key=lambda indice: notas[indice])
    return populacao[vencedor]


# Cruzamento aritmetico: o filho e uma media ponderada (peso sorteado) dos dois pais.
def cruzar(pai, mae, gerador):
    peso = gerador.random()
    return peso * pai + (1 - peso) * mae


# Mutacao gaussiana: com probabilidade TAXA_MUTACAO soma um ruido pequeno e mantem o limiar em [0, 1].
def mutar(limiar, gerador, taxa=TAXA_MUTACAO, desvio=DESVIO_MUTACAO):
    if gerador.random() < taxa:
        limiar += gerador.gauss(0, desvio)
    return min(1.0, max(0.0, limiar))


# Roda o AG (elitismo + torneio + cruzamento + mutacao) e devolve o melhor limiar e o historico por geracao.
def executar_algoritmo_genetico(casos, geracoes=NUMERO_GERACOES, semente=SEMENTE_AG):
    gerador = random.Random(semente)  # semente fixa: o resultado se repete a cada execucao
    populacao = criar_populacao(gerador)
    historico = []

    for geracao in range(geracoes + 1):
        notas = [avaliar_individuo(limiar, casos) for limiar in populacao]
        ordem = sorted(range(len(populacao)), key=lambda indice: notas[indice], reverse=True)
        melhor = ordem[0]
        historico.append({
            "geracao": geracao,
            "melhor_aptidao": notas[melhor][0],
            "aptidao_media": sum(nota[0] for nota in notas) / len(notas),
            "melhor_limiar": populacao[melhor],
            "melhor_margem": notas[melhor][1],
        })
        if geracao == geracoes:
            break

        nova_populacao = [populacao[indice] for indice in ordem[:QUANTIDADE_ELITE]]  # elitismo
        while len(nova_populacao) < len(populacao):
            pai = selecionar_por_torneio(populacao, notas, gerador)
            mae = selecionar_por_torneio(populacao, notas, gerador)
            nova_populacao.append(mutar(cruzar(pai, mae, gerador), gerador))
        populacao = nova_populacao

    return {
        "melhor_limiar": populacao[melhor],
        "melhor_aptidao": notas[melhor][0],
        "margem": notas[melhor][1],
        "historico": historico,
    }
