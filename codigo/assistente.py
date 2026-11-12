"""Assistente de suporte do drone de resgate: rede -> busca -> guarda -> prompt -> modelo local -> resposta com fonte.

Uso:
    python codigo/assistente.py "Qual o custo de passar pelo barro?"
    python codigo/assistente.py "pergunta" --modelo ambos --busca tfidf
    python codigo/assistente.py            (modo interativo; digite 'sair' para encerrar)
"""

import argparse

from busca import carregar_faq, criar_buscador, texto_para_busca
from configuracao import LIMIARES, METODO_BUSCA_PADRAO, MODELOS_LINGUAGEM
from guarda import avaliar_pergunta, explicar_rastro, mensagem_da_decisao
from modelos import chamar_modelo, ids_citados, montar_prompt
from rede_semantica import descrever_relacoes, expandir_pergunta


class Assistente:
    """Junta as pecas do sistema na ordem da arquitetura do projeto (secao 3 do enunciado)."""

    # Carrega a FAQ, cria (ou reaproveita) o buscador e define o limiar ligado ao fato documento_encontrado.
    def __init__(self, metodo_busca=METODO_BUSCA_PADRAO, limiar=None, buscador=None):
        self.documentos = carregar_faq()
        self.documentos_por_id = {d["id"]: d for d in self.documentos}
        self.buscador = buscador or criar_buscador(metodo_busca, self.documentos)
        self.limiar = limiar if limiar is not None else LIMIARES[self.buscador.nome]

    # Passa uma pergunta pela rede, pela busca e pela guarda, sem chamar modelo de linguagem.
    def analisar(self, pergunta):
        pergunta = pergunta or ""
        texto_expandido, relacoes = expandir_pergunta(pergunta)
        encontrados = self.buscador.buscar(texto_para_busca(pergunta, texto_expandido, self.buscador.nome))
        maior_similaridade = encontrados[0][1] if encontrados else 0.0
        avaliacao = avaliar_pergunta(pergunta, texto_expandido, maior_similaridade, self.limiar)
        return {
            "pergunta": pergunta,
            "texto_expandido": texto_expandido,
            "relacoes": relacoes,
            "encontrados": encontrados,
            "avaliacao": avaliacao,
            "decisao": avaliacao["decisao"],
        }

    # Responde a pergunta: se a guarda liberar, monta o prompt e chama cada modelo pedido.
    def responder(self, pergunta, apelidos_modelos=("menor",)):
        analise = self.analisar(pergunta)
        analise["respostas"] = []
        analise["prompt"] = None
        if analise["decisao"] != "responder":
            analise["mensagem"] = mensagem_da_decisao(analise["avaliacao"])
            return analise  # recusou ou encaminhou: o modelo nem e chamado

        documentos = [self.documentos_por_id[id_doc] for id_doc, _ in analise["encontrados"]]
        analise["prompt"] = montar_prompt(analise["pergunta"], documentos)
        for apelido in apelidos_modelos:
            resultado = chamar_modelo(MODELOS_LINGUAGEM[apelido], analise["prompt"])
            resultado["apelido"] = apelido
            resultado["fontes_citadas"] = ids_citados(resultado["texto"])
            if resultado["erro"]:  # o modelo falhou: devolve o documento mais proximo, como na Aula 06
                melhor = documentos[0]
                resultado["texto"] = f"(modelo indisponivel: {resultado['erro']}) Trecho da base [{melhor['id']}]: {melhor['texto']}"
            analise["respostas"].append(resultado)
        analise["mensagem"] = ""
        return analise


# Mostra no terminal cada etapa: expansao, documentos achados, rastro da guarda e respostas.
def imprimir_resultado(resultado, mostrar_prompt=False):
    print("\n" + "=" * 70)
    print(f"Pergunta: {resultado['pergunta']!r}")
    print(f"Rede semantica: {descrever_relacoes(resultado['relacoes'])}")
    print(f"Pergunta expandida: {resultado['texto_expandido']}")
    print("Documentos mais proximos:")
    for id_doc, similaridade in resultado["encontrados"]:
        print(f"  [{id_doc}] similaridade {similaridade:.3f}")
    print("-" * 70)
    print(explicar_rastro(resultado["avaliacao"]))
    print("-" * 70)
    if resultado["mensagem"]:
        print(f"Resposta da guarda: {resultado['mensagem']}")
    if mostrar_prompt and resultado["prompt"]:
        print("Prompt enviado:\n" + resultado["prompt"])
        print("-" * 70)
    for resposta in resultado["respostas"]:
        fontes = ", ".join(resposta["fontes_citadas"]) or "nenhuma"
        print(f"Modelo {resposta['apelido']} ({resposta['modelo']}) em {resposta['tempo']:.2f} s | fontes citadas: {fontes}")
        print(f"  {resposta['texto']}")


# Le os argumentos da linha de comando e roda uma pergunta ou o modo interativo.
def main():
    parser = argparse.ArgumentParser(description="Assistente de suporte do drone de resgate (RAG local)")
    parser.add_argument("pergunta", nargs="?", help="pergunta; sem ela abre o modo interativo")
    parser.add_argument("--busca", choices=["embeddings", "tfidf"], default=METODO_BUSCA_PADRAO)
    parser.add_argument("--modelo", choices=["menor", "maior", "ambos", "nenhum"], default="menor")
    parser.add_argument("--limiar", type=float, default=None, help="sobrescreve o limiar da configuracao")
    parser.add_argument("--mostrar-prompt", action="store_true")
    argumentos = parser.parse_args()

    apelidos = {"menor": ("menor",), "maior": ("maior",), "ambos": ("menor", "maior"), "nenhum": ()}[argumentos.modelo]
    assistente = Assistente(argumentos.busca, argumentos.limiar)
    print(f"Busca: {assistente.buscador.nome} | limiar: {assistente.limiar:.3f} | modelos: {', '.join(apelidos) or 'nenhum'}")

    if argumentos.pergunta is not None:
        imprimir_resultado(assistente.responder(argumentos.pergunta, apelidos), argumentos.mostrar_prompt)
        return

    while True:
        try:
            pergunta = input("\nPergunta (ou 'sair'): ")
        except (EOFError, KeyboardInterrupt):
            break
        if pergunta.strip().lower() == "sair":
            break
        imprimir_resultado(assistente.responder(pergunta, apelidos), argumentos.mostrar_prompt)


if __name__ == "__main__":
    main()
