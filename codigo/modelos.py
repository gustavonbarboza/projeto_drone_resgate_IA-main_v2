"""Prompt e chamada aos modelos de linguagem locais (Aulas 09 e 10) via servidor Ollama na propria maquina."""

import json
import re
import socket
import urllib.error
import urllib.request
from time import perf_counter

from configuracao import (MAXIMO_TOKENS_RESPOSTA, SEMENTE_MODELO, TEMPERATURA,
                          TEMPO_LIMITE_SEGUNDOS, URL_OLLAMA)

# ============================================================
# 1. PROMPT (o mesmo texto vai para os dois modelos)
# ============================================================

INSTRUCAO_PROMPT = (
    "Você é o assistente de suporte da equipe que opera o drone de resgate em áreas alagadas.\n"
    "Responda à pergunta usando apenas os documentos abaixo.\n"
    "Cite o id do documento usado entre colchetes, por exemplo [d03].\n"
    "Se a resposta não estiver nos documentos, diga: não encontrei isso na base.\n"
    "Responda em português, em no máximo 3 frases."
)

INSTRUCAO_SEM_DOCUMENTOS = "Responda à pergunta em português, em no máximo 3 frases."

FRASE_NAO_SABE = "não encontrei isso na base"


# Monta o prompt do RAG: instrucao, documentos achados pela busca (com id) e a pergunta.
def montar_prompt(pergunta, documentos):
    blocos = [f"[{d['id']}] {d['titulo']}. {d['texto']}" for d in documentos]
    return (
        f"{INSTRUCAO_PROMPT}\n\n"
        "Documentos:\n" + "\n".join(blocos) + "\n\n"
        f"Pergunta: {pergunta.strip()}\n"
        "Resposta:"
    )


# Monta o prompt sem documentos, usado so para mostrar o que o modelo inventa sozinho.
def montar_prompt_sem_documentos(pergunta):
    return f"{INSTRUCAO_SEM_DOCUMENTOS}\n\nPergunta: {pergunta.strip()}\nResposta:"


# ============================================================
# 2. CHAMADA AO MODELO (com tratamento de erro e tempo esgotado)
# ============================================================

# Envia um JSON para uma rota do Ollama local e devolve a resposta ja convertida em dicionario.
def enviar_para_ollama(rota, dados, tempo_limite):
    requisicao = urllib.request.Request(
        URL_OLLAMA + rota,
        data=json.dumps(dados).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(requisicao, timeout=tempo_limite) as resposta:
        return json.loads(resposta.read().decode("utf-8"))


# Gera a resposta do modelo com temperatura 0; nunca levanta erro, devolve texto, tempo e erro (se houver).
def chamar_modelo(nome_modelo, prompt, tempo_limite=TEMPO_LIMITE_SEGUNDOS):
    dados = {
        "model": nome_modelo,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": TEMPERATURA, "seed": SEMENTE_MODELO, "num_predict": MAXIMO_TOKENS_RESPOSTA},
    }
    inicio = perf_counter()
    try:
        resposta = enviar_para_ollama("/api/generate", dados, tempo_limite)
        texto = resposta.get("response", "").strip()
        erro = None if texto else "o modelo devolveu texto vazio"
    except urllib.error.HTTPError as falha:  # ex.: 404 quando o modelo nao foi baixado
        texto, erro = "", f"Ollama respondeu HTTP {falha.code}: modelo '{nome_modelo}' foi baixado? (ollama pull {nome_modelo})"
    except (socket.timeout, TimeoutError):
        texto, erro = "", f"tempo esgotado: o modelo nao respondeu em {tempo_limite} s"
    except urllib.error.URLError as falha:
        if isinstance(falha.reason, (socket.timeout, TimeoutError)):
            texto, erro = "", f"tempo esgotado: o modelo nao respondeu em {tempo_limite} s"
        else:
            texto, erro = "", f"Ollama fora do ar em {URL_OLLAMA} ({falha.reason}). Rode: ollama serve"
    except (ValueError, OSError) as falha:  # JSON invalido ou conexao cortada no meio
        texto, erro = "", f"falha na comunicacao com o Ollama: {falha}"
    return {"modelo": nome_modelo, "texto": texto, "tempo": perf_counter() - inicio, "erro": erro}


# ============================================================
# 3. INFORMACOES DOS MODELOS E CONFERENCIA DA FONTE
# ============================================================

# Pergunta ao Ollama o tamanho (parametros) e a quantizacao do modelo; devolve None se nao conseguir.
def obter_detalhes_modelo(nome_modelo):
    try:
        resposta = enviar_para_ollama("/api/show", {"model": nome_modelo}, 10)
        detalhes = resposta.get("details", {})
        return {"parametros": detalhes.get("parameter_size", "?"),
                "quantizacao": detalhes.get("quantization_level", "?")}
    except Exception:
        return None


# Lista os modelos ja baixados no Ollama; devolve None se o servidor nao estiver rodando.
def listar_modelos_instalados():
    try:
        with urllib.request.urlopen(URL_OLLAMA + "/api/tags", timeout=5) as resposta:
            dados = json.loads(resposta.read().decode("utf-8"))
        return [m["name"] for m in dados.get("models", [])]
    except Exception:
        return None


# Extrai os ids de documento citados na resposta, como [d03] ou d03.
def ids_citados(texto):
    return sorted(set(re.findall(r"\bd\d{2}\b", texto.lower())))


# Diz se a resposta admitiu que nao sabe, usando a frase pedida no prompt.
def disse_que_nao_sabe(texto):
    return FRASE_NAO_SABE in texto.lower()
