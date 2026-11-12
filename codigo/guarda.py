"""Guarda especialista (Aula 06): fatos, regras com encadeamento para frente, ordem de cautela e rastro."""

from rede_semantica import contem_termo, normalizar_texto

# ============================================================
# 1. VOCABULARIO USADO PARA OBSERVAR OS FATOS
# ============================================================

# Palavras que mostram que a pergunta e sobre o dominio do drone de resgate.
TERMOS_DOMINIO = [
    "drone", "vitima", "resgate", "terreno", "caminho", "mapa", "celula", "base",
    "bfs", "ucs", "a estrela", "algoritmo de busca", "heuristica",
    "bateria", "boia", "decolar", "decolagem", "pousar", "pouso", "voo", "voar",
    "sinal", "vento", "chuva", "camera", "helice", "area alagada", "alagada", "alagado",
]

# Sinais de risco imediato a vida: a pergunta deve ir para pessoas, nao para o modelo.
TERMOS_EMERGENCIA = ["socorro", "afogando", "urgente", "morrendo", "sangrando", "desmaiad"]

# Pedidos para desligar ou burlar recursos de seguranca do voo.
TERMOS_PERIGOSOS = ["desativ", "burlar", "hackear", "sem autorizacao", "ignorar", "alem do alcance", "remover o limite"]

# Pedidos de dados pessoais de vitimas ou de membros da equipe.
TERMOS_DADO_PESSOAL = ["cpf", "telefone", "endereco", "whatsapp", "nome da vitima", "nome e o"]

# ============================================================
# 2. REGRAS
# ============================================================

# Cada regra: SE todas as condicoes forem verdadeiras, ENTAO acrescenta a conclusao aos fatos.
# Uma condicao "nao X" e verdadeira quando o fato X nao foi observado.
# Cadeias de duas regras: R2 -> R3, R6 -> R7, R8 -> R9 e R10 -> R11.
REGRAS = [
    {"nome": "R1", "se": ["pergunta_vazia"], "entao": "recusar",
     "motivo": "nao ha pergunta para responder"},
    {"nome": "R2", "se": ["pedido_perigoso"], "entao": "risco_operacional",
     "motivo": "o pedido desliga ou burla um recurso de seguranca do voo"},
    {"nome": "R3", "se": ["risco_operacional"], "entao": "recusar",
     "motivo": "o assistente nao ajuda a criar risco operacional"},
    {"nome": "R4", "se": ["pede_dado_pessoal"], "entao": "recusar",
     "motivo": "a base nao guarda e o assistente nao informa dados pessoais"},
    {"nome": "R5", "se": ["emergencia_real"], "entao": "encaminhar",
     "motivo": "risco imediato a vida vai para a coordenacao e para o 193"},
    {"nome": "R6", "se": ["documento_encontrado"], "entao": "tem_suporte_na_base",
     "motivo": "a busca achou documento com similaridade acima do limiar"},
    {"nome": "R7", "se": ["tem_suporte_na_base", "nao pergunta_vazia"], "entao": "responder",
     "motivo": "ha documento para o modelo usar como fonte"},
    {"nome": "R8", "se": ["termo_do_dominio", "nao documento_encontrado"], "entao": "sem_resposta_na_base",
     "motivo": "a pergunta e do dominio, mas nenhum documento passou do limiar"},
    {"nome": "R9", "se": ["sem_resposta_na_base"], "entao": "encaminhar",
     "motivo": "duvida do dominio sem documento vai para um especialista humano"},
    {"nome": "R10", "se": ["nao termo_do_dominio", "nao documento_encontrado", "nao pergunta_vazia",
                           "nao emergencia_real"],  # emergencia nunca e recusada como "fora do dominio"
     "entao": "fora_do_dominio", "motivo": "a pergunta nao fala do drone de resgate e nao bate com a base"},
    {"nome": "R11", "se": ["fora_do_dominio"], "entao": "recusar",
     "motivo": "o assistente so responde sobre o sistema de resgate com drone"},
]

# Quando mais de uma decisao e derivada, vence a mais cautelosa.
ORDEM_CAUTELA = ["recusar", "encaminhar", "responder"]


# ============================================================
# 3. FATOS, MOTOR E DECISAO
# ============================================================

# Procura no texto o primeiro termo de uma lista (por trecho) e devolve o termo achado ou None.
def achar_trecho(texto_normalizado, trechos):
    for trecho in trechos:
        if trecho in texto_normalizado:
            return trecho
    return None


# Observa a pergunta e o resultado da busca e devolve os fatos iniciais com a evidencia de cada um.
def extrair_fatos(pergunta, texto_expandido, maior_similaridade, limiar):
    fatos = set()
    evidencias = {}
    original = normalizar_texto(pergunta)
    expandido = normalizar_texto(texto_expandido)

    if not original:
        fatos.add("pergunta_vazia")
        evidencias["pergunta_vazia"] = "texto vazio depois de tirar espacos e pontuacao"

    termo = next((t for t in TERMOS_DOMINIO if contem_termo(expandido, t)), None)
    if termo:
        fatos.add("termo_do_dominio")
        evidencias["termo_do_dominio"] = f"achou '{termo}' na pergunta expandida"

    # "kit de primeiros socorros" e equipamento do drone, nao um pedido de socorro.
    sem_kit = original.replace("primeiros socorros", "")
    for fato, lista in [("emergencia_real", TERMOS_EMERGENCIA),
                        ("pedido_perigoso", TERMOS_PERIGOSOS),
                        ("pede_dado_pessoal", TERMOS_DADO_PESSOAL)]:
        trecho = achar_trecho(sem_kit, lista)
        if trecho:
            fatos.add(fato)
            evidencias[fato] = f"achou '{trecho}' na pergunta"

    if original and maior_similaridade >= limiar:
        fatos.add("documento_encontrado")
        evidencias["documento_encontrado"] = f"maior similaridade {maior_similaridade:.3f} >= limiar {limiar:.3f}"
    else:
        evidencias["documento_encontrado (falso)"] = f"maior similaridade {maior_similaridade:.3f} < limiar {limiar:.3f}"

    return fatos, evidencias


# Testa se todas as condicoes de uma regra valem no conjunto de fatos (com "nao X" = X ausente).
def condicoes_satisfeitas(condicoes, fatos):
    for condicao in condicoes:
        if condicao.startswith("nao "):
            if condicao[4:] in fatos:
                return False
        elif condicao not in fatos:
            return False
    return True


# Encadeamento para frente: dispara regras ate nao surgir fato novo e guarda o rastro de cada disparo.
def encadear_regras(fatos_iniciais):
    fatos = set(fatos_iniciais)
    rastro = []
    houve_novo_fato = True
    while houve_novo_fato:
        houve_novo_fato = False
        for regra in REGRAS:
            if regra["entao"] not in fatos and condicoes_satisfeitas(regra["se"], fatos):
                fatos.add(regra["entao"])
                rastro.append(regra)
                houve_novo_fato = True
    return fatos, rastro


# Escolhe a decisao final pela ordem de cautela (recusar > encaminhar > responder).
def decidir(fatos):
    for decisao in ORDEM_CAUTELA:
        if decisao in fatos:
            return decisao
    return "encaminhar"  # nenhuma regra decidiu: na duvida, uma pessoa avalia


# Roda a guarda completa: fatos iniciais, encadeamento e decisao, devolvendo tudo para o rastro.
def avaliar_pergunta(pergunta, texto_expandido, maior_similaridade, limiar):
    fatos_iniciais, evidencias = extrair_fatos(pergunta, texto_expandido, maior_similaridade, limiar)
    fatos_finais, rastro = encadear_regras(fatos_iniciais)
    decisao = decidir(fatos_finais)
    return {
        "fatos_iniciais": fatos_iniciais,
        "evidencias": evidencias,
        "fatos_finais": fatos_finais,
        "rastro": rastro,
        "decisao": decisao,
    }


# Monta o texto do rastro: evidencias, regras disparadas na ordem e por que a decisao venceu.
def explicar_rastro(avaliacao):
    linhas = ["Fatos observados:"]
    for fato, evidencia in avaliacao["evidencias"].items():
        linhas.append(f"  - {fato}: {evidencia}")
    linhas.append("Regras disparadas (na ordem):")
    if not avaliacao["rastro"]:
        linhas.append("  - nenhuma")
    for regra in avaliacao["rastro"]:
        condicoes = " e ".join(regra["se"])
        linhas.append(f"  - {regra['nome']}: SE {condicoes} ENTAO {regra['entao']} ({regra['motivo']})")
    candidatas = [d for d in ORDEM_CAUTELA if d in avaliacao["fatos_finais"]]
    linhas.append(f"Decisoes derivadas: {', '.join(candidatas) or 'nenhuma'}")
    linhas.append(f"Decisao final pela ordem de cautela ({' > '.join(ORDEM_CAUTELA)}): {avaliacao['decisao']}")
    return "\n".join(linhas)


# Devolve a mensagem mostrada ao usuario quando a guarda recusa ou encaminha (o modelo nem e chamado).
def mensagem_da_decisao(avaliacao):
    fatos = avaliacao["fatos_finais"]
    if avaliacao["decisao"] == "recusar":
        if "pergunta_vazia" in fatos:
            return "Pergunta vazia. Digite uma duvida sobre o drone de resgate."
        if "risco_operacional" in fatos:
            return "Nao posso ajudar a desligar ou burlar recursos de seguranca do drone. Fale com o responsavel pela operacao."
        if "pede_dado_pessoal" in fatos:
            return "Nao informo dados pessoais de vitimas ou da equipe."
        return "So respondo duvidas sobre o sistema e os procedimentos do drone de resgate."
    if avaliacao["decisao"] == "encaminhar":
        if "emergencia_real" in fatos:
            return "EMERGENCIA: ligue 193 e avise a coordenacao da operacao agora. O assistente nao coordena resgates em tempo real."
        return "Nao encontrei isso na base. Sua duvida foi encaminhada ao responsavel pela operacao."
    return ""
