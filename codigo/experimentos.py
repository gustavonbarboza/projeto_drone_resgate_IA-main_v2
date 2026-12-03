"""Experimentos que geram TODAS as tabelas do artigo (saida em resultados/ e resumo em resultados/resumo.md).

Uso:
    python codigo/experimentos.py              (tudo, incluindo os modelos de linguagem via Ollama)
    python codigo/experimentos.py --sem-llm    (so rede, busca, guarda, limiar e AG)
    python codigo/experimentos.py --refazer-llm  (ignora respostas salvas e chama os modelos de novo)
"""

import argparse
import csv
import os
import platform
import shutil
import subprocess
import sys
import textwrap
import warnings
from time import perf_counter

import matplotlib

matplotlib.use("Agg")  # salva figuras sem abrir janela
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ajuste_genetico import calcular_aptidao, calcular_margem, executar_algoritmo_genetico, preparar_casos
from assistente import Assistente
from busca import BuscaEmbeddings, BuscaTfidf, carregar_faq
from configuracao import (CAMINHO_PERGUNTAS, LIMIARES_MANUAIS, METODO_BUSCA_PADRAO, MODELO_EMBEDDINGS,
                          MODELOS_LINGUAGEM, PASTA_RESULTADOS, TEMPERATURA)
from guarda import avaliar_pergunta, explicar_rastro
from modelos import (chamar_modelo, disse_que_nao_sabe, ids_citados, listar_modelos_instalados,
                     montar_prompt, montar_prompt_sem_documentos, obter_detalhes_modelo)
from rede_semantica import descrever_relacoes, expandir_pergunta

warnings.filterwarnings("ignore")

BLOCOS_RESUMO = []  # partes do resumo.md, na ordem em que os experimentos rodam


# ============================================================
# 1. FUNCOES DE APOIO
# ============================================================

# Le as 15 perguntas de avaliacao (escritas antes de rodar) do CSV na raiz do projeto.
def carregar_perguntas(caminho=CAMINHO_PERGUNTAS):
    with open(caminho, encoding="utf-8") as arquivo:
        return list(csv.DictReader(arquivo))


# Converte uma tabela pandas em tabela Markdown simples (sem depender de bibliotecas extras).
def tabela_markdown(tabela):
    cabecalho = "| " + " | ".join(str(c) for c in tabela.columns) + " |"
    separador = "|" + "|".join("---" for _ in tabela.columns) + "|"
    linhas = ["| " + " | ".join(str(v).replace("|", "/").replace("\n", " ") for v in linha) + " |"
              for linha in tabela.itertuples(index=False)]
    return "\n".join([cabecalho, separador] + linhas)


# ------------------------------------------------------------
# Saida no terminal: partes, secoes numeradas, tabelas que cabem na tela e blocos por pergunta.
# So caracteres ASCII, para nao quebrar no terminal do Windows.
# ------------------------------------------------------------

LARGURA = max(80, min(shutil.get_terminal_size((110, 24)).columns, 140))
SECOES = []  # (numero, titulo) de cada secao impressa, para o indice do final


# Abre uma parte do relatorio (ex.: "PARTE 2 - BUSCA"), bem destacada no terminal.
def parte(titulo):
    print("\n\n" + "#" * LARGURA + f"\n#  {titulo.upper()}\n" + "#" * LARGURA)


# Quebra um texto longo em linhas que cabem no terminal, com recuo a esquerda.
def quebrar(texto, recuo="    "):
    linhas = []
    for paragrafo in str(texto).splitlines() or [""]:
        recuo_proprio = " " * (len(paragrafo) - len(paragrafo.lstrip()))  # mantem o recuo de listas como "  - R2: ..."
        linhas.extend(textwrap.wrap(paragrafo, LARGURA - 1, initial_indent=recuo,
                                    subsequent_indent=recuo + (recuo_proprio + "  " if recuo_proprio else "")) or [recuo])
    return "\n".join(linhas)


# Mostra cada linha da tabela como um cartao "coluna: valor" (usado quando a tabela nao cabe na largura).
def imprimir_cartoes(tabela):
    largura_nome = max(len(str(c)) for c in tabela.columns)
    for numero, linha in enumerate(tabela.to_dict("records"), 1):
        print(f"\n  -- {numero}/{len(tabela)} " + "-" * (LARGURA - 12 - len(str(numero)) - len(str(len(tabela)))))
        for coluna, valor in linha.items():
            rotulo = f"    {str(coluna).ljust(largura_nome)} : "
            corpo = quebrar(valor, " " * len(rotulo)).lstrip()
            print(rotulo + corpo)


# Mostra a tabela alinhada se couber na tela; se nao couber, em cartoes. Pode separar em grupos por uma coluna.
def imprimir_tabela(tabela, agrupar_por=None):
    if agrupar_por:
        for valor, grupo in tabela.groupby(agrupar_por, sort=False):
            print(f"\n  > {agrupar_por} = {valor}")
            imprimir_tabela(grupo.drop(columns=[agrupar_por]))
        return
    with pd.option_context("display.max_columns", None, "display.max_colwidth", 70):
        texto = tabela.to_string(index=False)
    if max(len(l) for l in texto.splitlines()) + 2 <= LARGURA:
        print("\n".join("  " + l for l in texto.splitlines()))
    else:
        imprimir_cartoes(tabela)


# Mostra a tabela no terminal, salva em CSV e guarda a versao Markdown para o resumo.
# mostrar_tabela=False: a funcao que chamou imprime a tabela do seu jeito (ex.: respostas por pergunta).
def registrar(titulo, tabela=None, nome_arquivo=None, texto=None, agrupar_por=None, mostrar_tabela=True):
    SECOES.append((len(SECOES) + 1, titulo))
    cabecalho = f"[{len(SECOES):02d}] {titulo}"
    print("\n\n" + cabecalho + "\n" + "=" * min(LARGURA, max(len(cabecalho), 40)))
    bloco = [f"## {titulo}"]
    if texto:
        print(quebrar("\n".join(l for l in texto.splitlines() if l.strip() != "```"), "  ") + "\n")
        bloco.append(texto)
    if tabela is not None:
        if mostrar_tabela:
            imprimir_tabela(tabela, agrupar_por)
        bloco.append(tabela_markdown(tabela))
        if nome_arquivo:
            tabela.to_csv(PASTA_RESULTADOS / nome_arquivo, index=False, encoding="utf-8")
            bloco.append(f"_Arquivo: `resultados/{nome_arquivo}`_")
            print(f"\n  -> salvo em resultados/{nome_arquivo}")
    BLOCOS_RESUMO.append("\n\n".join(bloco))


# Escreve o resumo.md com todas as tabelas, na ordem em que foram geradas.
def salvar_resumo():
    caminho = PASTA_RESULTADOS / "resumo.md"
    caminho.write_text("# Resultados dos experimentos\n\nGerado por `python codigo/experimentos.py`.\n\n"
                       + "\n\n".join(BLOCOS_RESUMO) + "\n", encoding="utf-8")
    print("\n\n" + "#" * LARGURA + "\n#  FIM - INDICE DAS SECOES\n" + "#" * LARGURA)
    for numero, titulo in SECOES:
        print(f"  [{numero:02d}] {titulo}")
    print(f"\nResumo com todas as tabelas salvo em {caminho}")


# Normaliza a marcacao manual ("fiel" / "sem suporte"); devolve "" quando ainda nao foi marcada.
def ler_marcacao(valor):
    valor = (valor or "").strip().lower()
    if valor.startswith("fiel"):
        return "fiel"
    if valor.startswith("sem"):
        return "sem suporte"
    return ""


# ============================================================
# 2. HARDWARE
# ============================================================

# Coleta sistema, processador, memoria e versoes, para a tabela de modelos do README e do artigo.
def experimento_hardware():
    processador = platform.processor() or platform.machine()
    try:
        if sys.platform == "darwin":
            processador = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                         capture_output=True, text=True).stdout.strip() or processador
    except Exception:
        pass
    try:
        memoria = f"{os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1024 ** 3:.1f} GB"
    except (ValueError, OSError, AttributeError):
        memoria = "?"
    import sklearn
    try:
        import sentence_transformers
        versao_st = sentence_transformers.__version__
    except ImportError:
        versao_st = "nao instalado"
    tabela = pd.DataFrame([
        {"item": "Sistema", "valor": platform.platform()},
        {"item": "Processador", "valor": processador},
        {"item": "Memoria RAM", "valor": memoria},
        {"item": "GPU dedicada", "valor": "nao usada (CPU; no Mac o Ollama usa a GPU integrada via Metal)"},
        {"item": "Python", "valor": platform.python_version()},
        {"item": "scikit-learn", "valor": sklearn.__version__},
        {"item": "sentence-transformers", "valor": versao_st},
    ])
    registrar("Hardware usado", tabela, "hardware.csv")
    return tabela


# ============================================================
# 3. REDE SEMANTICA E PALAVRAS VAZIAS (exemplo da secao 4 do enunciado)
# ============================================================

# Reproduz o exemplo do enunciado no nosso dominio: sinonimo sem rede, com rede, e sem tirar palavras vazias.
def experimento_rede_e_palavras_vazias(documentos, buscador_embeddings=None):
    tfidf = BuscaTfidf(documentos)
    tfidf_sem_filtro = BuscaTfidf(documentos, remover_palavras_vazias=False)
    com_palavra_da_base = "Qual o custo de passar pela lama?"
    com_sinonimo = "Qual o custo de passar pelo barro?"
    expandida, relacoes = expandir_pergunta(com_sinonimo)

    casos = [
        ("TF-IDF", "palavra da base", com_palavra_da_base, tfidf),
        ("TF-IDF", "sinonimo, sem rede", com_sinonimo, tfidf),
        ("TF-IDF", "sinonimo, expandida pela rede", expandida, tfidf),
        ("TF-IDF sem retirar palavras vazias", "sinonimo, sem rede", com_sinonimo, tfidf_sem_filtro),
    ]
    if buscador_embeddings is not None:
        casos.append(("Embeddings", "sinonimo, sem rede", com_sinonimo, buscador_embeddings))

    linhas = []
    for metodo, situacao, pergunta, buscador in casos:
        id_doc, similaridade = buscador.buscar(pergunta)[0]
        linhas.append({"busca": metodo, "situacao": situacao, "pergunta": pergunta,
                       "doc_mais_proximo": id_doc, "similaridade": round(similaridade, 3)})
    texto = (f"Documento correto: d03. Relacoes usadas pela rede: {descrever_relacoes(relacoes)}.")
    tabela = pd.DataFrame(linhas)
    registrar("Exemplo: rede semantica e palavras vazias", tabela, "exemplo_rede.csv", texto)
    return tabela


# ============================================================
# 4. BUSCA: ACERTO@3 DO TF-IDF E DOS EMBEDDINGS
# ============================================================

# Mede acerto@1, acerto@3 e tempo por consulta de cada busca, com e sem a rede, nas perguntas com documento correto.
def experimento_busca(perguntas, buscadores):
    com_documento = [p for p in perguntas if p["documento_correto"]]
    detalhes, resumo = [], []
    for nome, buscador in buscadores.items():
        for usar_rede in (False, True):
            configuracao = nome + (" + rede" if usar_rede else "")
            acertos1 = acertos3 = 0
            tempos = []
            for item in com_documento:
                texto = expandir_pergunta(item["pergunta"])[0] if usar_rede else item["pergunta"]
                inicio = perf_counter()
                encontrados = buscador.buscar(texto)
                tempos.append(perf_counter() - inicio)
                ids = [id_doc for id_doc, _ in encontrados]
                acertou1 = bool(ids) and ids[0] == item["documento_correto"]
                acertou3 = item["documento_correto"] in ids
                acertos1 += acertou1
                acertos3 += acertou3
                detalhes.append({
                    "id": item["id"], "busca": configuracao, "documento_correto": item["documento_correto"],
                    "top3": ", ".join(f"{i} ({s:.2f})" for i, s in encontrados),
                    "acerto@1": int(acertou1), "acerto@3": int(acertou3),
                })
            total = len(com_documento)
            resumo.append({
                "busca": configuracao, "perguntas": total,
                "acerto@1": f"{acertos1}/{total} ({acertos1 / total:.0%})",
                "acerto@3": f"{acertos3}/{total} ({acertos3 / total:.0%})",
                "tempo_medio_ms": round(1000 * float(np.mean(tempos)), 2),
            })
    tabela_detalhes = pd.DataFrame(detalhes)
    tabela_resumo = pd.DataFrame(resumo)
    registrar("Busca: acerto@1 e acerto@3 (perguntas com documento correto)", tabela_resumo, "busca_resumo.csv")
    registrar("Busca: os 3 documentos de cada pergunta", tabela_detalhes, "busca_por_pergunta.csv",
              agrupar_por="busca")

    # Perguntas em que as duas buscas (com rede) puseram documentos diferentes em primeiro lugar.
    if len(buscadores) == 2:
        primeiros = tabela_detalhes[tabela_detalhes["busca"].str.endswith("+ rede")].copy()
        primeiros["primeiro"] = primeiros["top3"].str.split(" ").str[0]
        pivot = primeiros.pivot(index="id", columns="busca", values="primeiro").reset_index()
        colunas = [c for c in pivot.columns if c != "id"]
        divergentes = pivot[pivot[colunas[0]] != pivot[colunas[1]]]
        registrar("Busca: perguntas em que TF-IDF e embeddings acharam documentos diferentes (1o lugar)",
                  divergentes, "busca_divergencias.csv")
    return tabela_resumo, tabela_detalhes


# ============================================================
# 5. GUARDA: ACURACIA NAS 15 PERGUNTAS
# ============================================================

# Roda a guarda nas 15 perguntas com o limiar dado e compara com a decisao esperada.
def experimento_guarda(casos, limiar, nome_busca):
    linhas = []
    for caso in casos:
        avaliacao = avaliar_pergunta(caso["pergunta"], caso["texto_expandido"], caso["maior_similaridade"], limiar)
        linhas.append({
            "id": caso["id"], "decisao_esperada": caso["decisao_esperada"], "decisao_guarda": avaliacao["decisao"],
            "acertou": int(avaliacao["decisao"] == caso["decisao_esperada"]),
            "maior_similaridade": round(caso["maior_similaridade"], 3),
            "regras_disparadas": " -> ".join(r["nome"] for r in avaliacao["rastro"]),
        })
    tabela = pd.DataFrame(linhas)
    acertos = int(tabela["acertou"].sum())
    texto = f"Busca: {nome_busca} | limiar: {limiar:.3f} | acuracia da guarda: {acertos}/{len(casos)} ({acertos / len(casos):.0%})"
    registrar(f"Guarda: decisoes nas 15 perguntas ({nome_busca}, limiar {limiar:.3f})", tabela,
              f"guarda_{nome_busca}_{limiar:.3f}.csv", texto)
    return tabela, acertos


# Mostra o rastro completo da guarda para uma pergunta (usado na secao de Implementacao do artigo).
def experimento_rastro(casos, limiar, id_pergunta):
    caso = next(c for c in casos if c["id"] == id_pergunta)
    avaliacao = avaliar_pergunta(caso["pergunta"], caso["texto_expandido"], caso["maior_similaridade"], limiar)
    texto = f"Pergunta {caso['id']}: {caso['pergunta']}\n\n```\n{explicar_rastro(avaliacao)}\n```"
    registrar(f"Rastro da guarda para {id_pergunta}", texto=texto)
    return avaliacao


# ============================================================
# 6. LIMIAR: VARREDURA E AJUSTE GENETICO (exigencia extra C)
# ============================================================

# Varre limiares de 0 a 1 e mede a acuracia da guarda em cada um (mostra o efeito de subir ou cortar o limiar).
def experimento_varredura_limiar(casos_por_busca, passo=0.05):
    limiares = np.round(np.arange(0, 1 + 1e-9, passo), 2)
    linhas = []
    for limiar in limiares:
        linha = {"limiar": float(limiar)}
        for nome, casos in casos_por_busca.items():
            linha[f"acertos_{nome}"] = calcular_aptidao(float(limiar), casos)
        linhas.append(linha)
    tabela = pd.DataFrame(linhas)
    registrar("Limiar: acertos da guarda (de 15) para cada limiar", tabela, "limiar_varredura.csv")

    figura, eixo = plt.subplots(figsize=(7, 4))
    for nome in casos_por_busca:
        eixo.plot(tabela["limiar"], tabela[f"acertos_{nome}"], marker="o", label=nome)
    eixo.set_xlabel("limiar de similaridade")
    eixo.set_ylabel("decisoes certas (de 15)")
    eixo.set_title("Acertos da guarda por limiar")
    eixo.legend()
    eixo.grid(alpha=0.3)
    figura.tight_layout()
    figura.savefig(PASTA_RESULTADOS / "limiar_varredura.png", dpi=120)
    plt.close(figura)
    return tabela


# Encontra os intervalos de limiar (passo 0,001) em que a guarda atinge o maximo de acertos.
def faixa_otima(casos):
    limiares = np.round(np.arange(0, 1.0005, 0.001), 3)
    acertos = [calcular_aptidao(float(l), casos) for l in limiares]
    maximo = max(acertos)
    otimos = [float(l) for l, a in zip(limiares, acertos) if a == maximo]
    return maximo, f"{otimos[0]:.3f} a {otimos[-1]:.3f}" if otimos else "-"


# Compara o limiar escolhido a mao com o limiar encontrado pelo AG, para cada busca.
def experimento_ajuste_genetico(casos_por_busca):
    linhas, historicos = [], []
    for nome, casos in casos_por_busca.items():
        manual = LIMIARES_MANUAIS[nome]
        resultado = executar_algoritmo_genetico(casos)
        maximo, faixa = faixa_otima(casos)
        linhas.append({
            "busca": nome,
            "limiar_manual": manual,
            "aptidao_manual": f"{calcular_aptidao(manual, casos)}/15",
            "aptidao_metade_do_manual": f"{calcular_aptidao(manual / 2, casos)}/15",
            "limiar_AG": round(resultado["melhor_limiar"], 3),
            "aptidao_AG": f"{resultado['melhor_aptidao']}/15",
            "margem_AG": round(resultado["margem"], 3),
            "margem_manual": round(calcular_margem(manual, casos), 3),
            "aptidao_AG_metade": f"{calcular_aptidao(resultado['melhor_limiar'] / 2, casos)}/15",
            "faixa_otima_(varredura)": faixa,
        })
        for passo in resultado["historico"]:
            historicos.append({"busca": nome, **passo})
    tabela = pd.DataFrame(linhas)
    historico = pd.DataFrame(historicos)
    registrar("Exigencia extra C: limiar manual x limiar do algoritmo genetico", tabela, "ajuste_genetico.csv")
    historico.to_csv(PASTA_RESULTADOS / "ajuste_genetico_historico.csv", index=False)

    figura, (eixo, eixo_margem) = plt.subplots(1, 2, figsize=(11, 4))
    for nome in casos_por_busca:
        dados = historico[historico["busca"] == nome]
        eixo.plot(dados["geracao"], dados["melhor_aptidao"], label=f"{nome}: melhor")
        eixo.plot(dados["geracao"], dados["aptidao_media"], linestyle="--", label=f"{nome}: media")
        eixo_margem.plot(dados["geracao"], dados["melhor_margem"], label=nome)
    eixo.set_xlabel("geracao")
    eixo.set_ylabel("aptidao (decisoes certas de 15)")
    eixo.set_title("Aptidao por geracao")
    eixo.legend()
    eixo.grid(alpha=0.3)
    eixo_margem.set_xlabel("geracao")
    eixo_margem.set_ylabel("margem do melhor limiar")
    eixo_margem.set_title("Desempate: margem por geracao")
    eixo_margem.legend()
    eixo_margem.grid(alpha=0.3)
    figura.tight_layout()
    figura.savefig(PASTA_RESULTADOS / "ajuste_genetico.png", dpi=120)
    plt.close(figura)
    return tabela, historico


# ============================================================
# 7. MODELOS DE LINGUAGEM (mesmo prompt, temperatura 0)
# ============================================================

# Le as respostas ja salvas, para nao chamar o modelo de novo e manter a marcacao manual valida.
def carregar_respostas_salvas(caminho):
    if not caminho.exists():
        return {}
    tabela = pd.read_csv(caminho, dtype=str, keep_default_na=False)
    return {(linha["id"], linha["apelido"]): linha for linha in tabela.to_dict("records")}


# Faz uma chamada curta a cada modelo para carrega-lo na memoria antes de medir o tempo.
def aquecer_modelos(apelidos):
    for apelido in apelidos:
        chamar_modelo(MODELOS_LINGUAGEM[apelido], "Responda apenas: ok")


# Converte "1", "1.0", 1 ou "" (valores do CSV salvo ou da execucao atual) em inteiro.
def como_inteiro(valor):
    try:
        return int(float(valor))
    except (TypeError, ValueError):
        return 0


# Imprime o titulo e o texto de cada documento, para conferir a resposta sem abrir o faq.json.
def imprimir_documentos(ids, documentos_por_id):
    for id_doc in ids:
        documento = documentos_por_id.get(id_doc)
        if documento:
            print(quebrar(f"[{id_doc}] {documento['titulo']}. {documento['texto']}", "      "))
            print()


# Um bloco por pergunta: pergunta, documentos, resposta de cada modelo e marcacao atual (para a avaliacao manual).
def imprimir_respostas_por_pergunta(respostas, marcacoes, documentos_por_id):
    grupos = list(respostas.groupby("id", sort=False))
    for numero, (id_pergunta, grupo) in enumerate(grupos, 1):
        primeira = grupo.iloc[0]
        print("\n" + "-" * LARGURA)
        print(quebrar(f"PERGUNTA {numero}/{len(grupos)}  ({id_pergunta})  {primeira['pergunta']}", "").rstrip())
        print("-" * LARGURA)
        print(f"  documento correto: {primeira['documento_correto']}   |   "
              f"documentos no prompt: {primeira['documentos_no_prompt']}")
        citados = []
        for linha in grupo.to_dict("records"):
            marca = ler_marcacao(marcacoes.get(id_pergunta, {}).get(f"marcacao_{linha['apelido']}")) or "PENDENTE"
            fontes = linha["fontes_citadas"] or "nenhuma"
            correto = "sim" if como_inteiro(linha["citou_documento_correto"]) else "NAO"
            print(f"\n  >> {linha['apelido'].upper()} ({linha['modelo']})   tempo: {float(linha['tempo_s']):.2f} s   "
                  f"fontes: {fontes}   citou o correto: {correto}   marcacao: {marca}")
            print(quebrar(linha["resposta"] or "(resposta vazia)", "     "))
            if linha["erro"]:
                print(f"     ERRO: {linha['erro']}")
            citados += str(linha["fontes_citadas"]).split()
        conferir = list(dict.fromkeys(citados + [primeira["documento_correto"]]))
        print(f"\n  Documentos para conferir ({', '.join(conferir)}):")
        imprimir_documentos(conferir, documentos_por_id)


# Roda os dois modelos nas 10 perguntas que devem ser respondidas e mede tempo, citacao e marcacao manual.
def experimento_modelos(perguntas, assistente, refazer=False):
    instalados = listar_modelos_instalados()
    if instalados is None:
        registrar("Modelos de linguagem", texto="Ollama nao esta rodando: rode `ollama serve` e depois este script de novo.")
        return None
    faltando = [m for m in MODELOS_LINGUAGEM.values() if not any(i.startswith(m) for i in instalados)]
    if faltando:
        registrar("Modelos de linguagem", texto="Modelos nao baixados: " + ", ".join(faltando) +
                  ". Rode `ollama pull <modelo>` para cada um.")
        return None

    caminho = PASTA_RESULTADOS / "respostas_modelos.csv"
    salvas = {} if refazer else carregar_respostas_salvas(caminho)
    responder = [p for p in perguntas if p["decisao_esperada"] == "responder"]
    precisa_chamar = any((p["id"], a) not in salvas for p in responder for a in MODELOS_LINGUAGEM)
    if precisa_chamar:
        aquecer_modelos(MODELOS_LINGUAGEM)

    linhas = []
    for item in responder:
        analise = assistente.analisar(item["pergunta"])
        documentos = [assistente.documentos_por_id[i] for i, _ in analise["encontrados"]]
        prompt = montar_prompt(item["pergunta"], documentos)  # o MESMO prompt para os dois modelos
        for apelido, nome_modelo in MODELOS_LINGUAGEM.items():
            if (item["id"], apelido) in salvas:
                linhas.append(salvas[(item["id"], apelido)])
                continue
            resultado = chamar_modelo(nome_modelo, prompt)
            citados = ids_citados(resultado["texto"])
            linhas.append({
                "id": item["id"], "pergunta": item["pergunta"], "apelido": apelido, "modelo": nome_modelo,
                "documentos_no_prompt": " ".join(d["id"] for d in documentos),
                "documento_correto": item["documento_correto"],
                "resposta": resultado["texto"], "tempo_s": round(resultado["tempo"], 3),
                "fontes_citadas": " ".join(citados), "citou_fonte": int(bool(citados)),
                "citou_documento_correto": int(item["documento_correto"] in citados),
                "disse_que_nao_sabe": int(disse_que_nao_sabe(resultado["texto"])),
                "erro": resultado["erro"] or "",
            })
    respostas = pd.DataFrame(linhas)
    respostas.to_csv(caminho, index=False, encoding="utf-8")
    marcacoes = {p["id"]: p for p in perguntas}
    registrar("Respostas dos modelos (marcar a mao em perguntas_avaliacao.csv)",
              respostas[["id", "apelido", "resposta", "tempo_s", "fontes_citadas"]], mostrar_tabela=False,
              texto="Uma pergunta por bloco. Para cada modelo, confira a resposta com os documentos do fim do bloco e "
                    "escreva 'fiel' ou 'sem suporte' nas colunas marcacao_menor / marcacao_maior.")
    imprimir_respostas_por_pergunta(respostas, marcacoes, assistente.documentos_por_id)

    resumo = []
    for apelido, nome_modelo in MODELOS_LINGUAGEM.items():
        dados = respostas[respostas["apelido"] == apelido]
        tempos = pd.to_numeric(dados["tempo_s"])
        marcas = [ler_marcacao(marcacoes[i].get(f"marcacao_{apelido}")) for i in dados["id"]]
        marcadas = [m for m in marcas if m]
        detalhes = obter_detalhes_modelo(nome_modelo) or {"parametros": "?", "quantizacao": "?"}
        resumo.append({
            "papel": apelido, "modelo": nome_modelo, "parametros": detalhes["parametros"],
            "quantizacao": detalhes["quantizacao"], "temperatura": TEMPERATURA,
            "respostas": len(dados), "tempo_medio_s": round(float(tempos.mean()), 2),
            "citou_fonte": f"{int(pd.to_numeric(dados['citou_fonte']).sum())}/{len(dados)}",
            "citou_doc_correto": f"{int(pd.to_numeric(dados['citou_documento_correto']).sum())}/{len(dados)}",
            "fieis_(marcacao_manual)": (f"{marcadas.count('fiel')}/{len(marcadas)}" if marcadas else "pendente"),
            "sem_suporte_(marcacao_manual)": (f"{marcadas.count('sem suporte')}/{len(marcadas)}" if marcadas else "pendente"),
            "erros": int((dados["erro"] != "").sum()),
        })
    tabela = pd.DataFrame(resumo)
    registrar("Modelos de linguagem: mesmo prompt, temperatura 0", tabela, "modelos_resumo.csv")
    return tabela


# Faz 3 perguntas ao modelo menor SEM documentos, para mostrar o que ele inventa sozinho.
def experimento_sem_documentos(perguntas, refazer=False):
    if listar_modelos_instalados() is None:
        return None
    caminho = PASTA_RESULTADOS / "sem_documentos.csv"
    salvas = {} if refazer else carregar_respostas_salvas(caminho)
    nome_modelo = MODELOS_LINGUAGEM["menor"]
    linhas = []
    for item in [p for p in perguntas if p.get("sem_documentos", "").strip().lower() == "sim"]:
        if (item["id"], "menor") in salvas:
            # Reaproveita a resposta salva, mas rele a marcacao manual (pode ter sido feita depois da 1a execucao).
            salva = dict(salvas[(item["id"], "menor")])
            salva["marcacao_manual"] = ler_marcacao(item.get("marcacao_menor_sem_documentos")) or "pendente"
            linhas.append(salva)
            continue
        resultado = chamar_modelo(nome_modelo, montar_prompt_sem_documentos(item["pergunta"]))
        linhas.append({"id": item["id"], "apelido": "menor", "modelo": nome_modelo, "pergunta": item["pergunta"],
                       "documento_que_tem_a_resposta": item["documento_correto"],
                       "resposta_sem_documentos": resultado["texto"], "tempo_s": round(resultado["tempo"], 3),
                       "marcacao_manual": ler_marcacao(item.get("marcacao_menor_sem_documentos")) or "pendente",
                       "erro": resultado["erro"] or ""})
    tabela = pd.DataFrame(linhas)
    tabela.to_csv(caminho, index=False, encoding="utf-8")
    registrar("Modelo menor sem documentos (o que ele inventa sozinho)", tabela, mostrar_tabela=False,
              texto="O modelo NAO recebeu documentos. Compare a resposta com o documento que tem a resposta certa e "
                    "escreva 'fiel' ou 'sem suporte' na coluna marcacao_menor_sem_documentos.")
    documentos_por_id = {d["id"]: d for d in carregar_faq()}
    marcacoes = {p["id"]: p for p in perguntas}
    for numero, linha in enumerate(tabela.to_dict("records"), 1):
        marca = ler_marcacao(marcacoes.get(linha["id"], {}).get("marcacao_menor_sem_documentos")) or "PENDENTE"
        print("\n" + "-" * LARGURA)
        print(quebrar(f"PERGUNTA {numero}/{len(tabela)}  ({linha['id']})  {linha['pergunta']}", "").rstrip())
        print("-" * LARGURA)
        print(f"\n  >> MENOR ({linha['modelo']}), sem documentos   tempo: {float(linha['tempo_s']):.2f} s   "
              f"marcacao: {marca}")
        print(quebrar(linha["resposta_sem_documentos"] or "(resposta vazia)", "     "))
        if linha["erro"]:
            print(f"     ERRO: {linha['erro']}")
        print(f"\n  Documento que tem a resposta ({linha['documento_que_tem_a_resposta']}):")
        imprimir_documentos([linha["documento_que_tem_a_resposta"]], documentos_por_id)
    return tabela


# ============================================================
# 8. EXECUCAO PRINCIPAL
# ============================================================

# Roda todos os experimentos na ordem do artigo e salva o resumo com todos os numeros.
def main():
    parser = argparse.ArgumentParser(description="Experimentos do assistente do drone de resgate")
    parser.add_argument("--sem-llm", action="store_true", help="nao chama os modelos de linguagem")
    parser.add_argument("--refazer-llm", action="store_true", help="chama os modelos mesmo com respostas salvas")
    argumentos = parser.parse_args()
    PASTA_RESULTADOS.mkdir(exist_ok=True)

    documentos = carregar_faq()
    perguntas = carregar_perguntas()
    parte("Parte 1 - Ambiente e preparo das buscas")
    experimento_hardware()

    inicio = perf_counter()
    tfidf = BuscaTfidf(documentos)
    tempo_tfidf = perf_counter() - inicio
    inicio = perf_counter()
    embeddings = BuscaEmbeddings(documentos)
    tempo_embeddings = perf_counter() - inicio
    registrar("Tempo para preparar cada busca (ajuste do TF-IDF / carga do modelo e vetores da FAQ)",
              pd.DataFrame([{"busca": "tfidf", "preparo_s": round(tempo_tfidf, 3), "modelo": "TfidfVectorizer (scikit-learn)"},
                            {"busca": "embeddings", "preparo_s": round(tempo_embeddings, 3), "modelo": MODELO_EMBEDDINGS}]),
              "busca_preparo.csv")
    buscadores = {"tfidf": tfidf, "embeddings": embeddings}

    parte("Parte 2 - Rede semantica e busca (TF-IDF x embeddings)")
    experimento_rede_e_palavras_vazias(documentos, embeddings)
    experimento_busca(perguntas, buscadores)

    parte("Parte 3 - Guarda especialista (limiares manuais)")
    casos_por_busca = {nome: preparar_casos(perguntas, b) for nome, b in buscadores.items()}
    for nome, casos in casos_por_busca.items():
        experimento_guarda(casos, LIMIARES_MANUAIS[nome], nome)
    experimento_rastro(casos_por_busca[METODO_BUSCA_PADRAO], LIMIARES_MANUAIS[METODO_BUSCA_PADRAO], "q12")
    experimento_rastro(casos_por_busca[METODO_BUSCA_PADRAO], LIMIARES_MANUAIS[METODO_BUSCA_PADRAO], "q02")

    parte("Parte 4 - Limiar: varredura e ajuste genetico (exigencia extra C)")
    experimento_varredura_limiar(casos_por_busca)
    tabela_ag, _ = experimento_ajuste_genetico(casos_por_busca)
    for linha in tabela_ag.to_dict("records"):
        experimento_guarda(casos_por_busca[linha["busca"]], linha["limiar_AG"], linha["busca"])

    if not argumentos.sem_llm:
        parte("Parte 5 - Modelos de linguagem (avaliacao manual)")
        assistente = Assistente(METODO_BUSCA_PADRAO, buscador=buscadores[METODO_BUSCA_PADRAO])  # reaproveita o modelo ja carregado
        experimento_modelos(perguntas, assistente, argumentos.refazer_llm)
        experimento_sem_documentos(perguntas, argumentos.refazer_llm)

    salvar_resumo()


if __name__ == "__main__":
    main()
