"""Corrective RAG: avaliar a qualidade da recuperação e agir quando ela é ruim.

RAG ingênuo confia sempre no que recuperou e responde, mesmo quando o acervo não
tem a resposta (e aí o modelo alucina). O Corrective RAG (Yan et al., 2024) coloca
um AVALIADOR de recuperação no meio: ele classifica os trechos recuperados como
CONFIANTE, AMBÍGUO ou FRACO e dispara uma correção quando não está seguro.

Aqui, offline e determinístico:
- avaliador: confiança = melhor similaridade (cosseno) da recuperação.
- CONFIANTE  -> responde com o topo.
- AMBÍGUO    -> REESCREVE a consulta (expansão por sinônimos) e busca de novo.
- FRACO      -> ABSTÉM ("sem base suficiente no acervo"). É o que evita a alucinação.

O ponto: o ingênuo erra com confiança em pergunta fora do acervo; o corretivo sabe
quando NÃO sabe.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Sinônimos para a reescrita da consulta (expansão para o vocabulário do acervo).
SINONIMOS = {
    "autorizacao": "consentimento",
    "permissao": "consentimento",
    "salvar a vida": "protecao da vida",
    "pesquisa academica": "estudos por orgao de pesquisa",
    "avisar": "informacoes transparencia",
}

CONFIANTE, AMBIGUO, FRACO = "CONFIANTE", "AMBIGUO", "FRACO"


def _norm(t: str) -> str:
    t = unicodedata.normalize("NFKD", t.lower())
    return "".join(c for c in t if not unicodedata.combining(c))


@dataclass
class Resposta:
    rotulo: str            # id do dispositivo, ou "ABSTENCAO"
    confianca: float
    estado: str            # CONFIANTE / AMBIGUO / FRACO
    corrigido: bool        # houve reescrita?


class Retriever:
    def __init__(self, docs: list[dict]) -> None:
        self.docs = docs
        self._vec = TfidfVectorizer(ngram_range=(1, 2), strip_accents="unicode")
        self._mat = self._vec.fit_transform(f"{d['rotulo']} {d['texto']}" for d in docs)

    def top(self, query: str) -> tuple[str, float]:
        sims = cosine_similarity(self._vec.transform([query]), self._mat).ravel()
        i = int(sims.argmax())
        return self.docs[i]["id"], float(sims[i])


def expandir(query: str) -> tuple[str, bool]:
    """Reescreve a consulta SUBSTITUINDO o termo do usuário pelo do acervo.

    Substituir (em vez de anexar) evita diluir o sinal entre muitos tokens.
    Retorna (consulta_reescrita, houve_mudanca).
    """
    q = _norm(query)
    mudou = False
    for k, v in SINONIMOS.items():
        if k in q:
            q = q.replace(k, v)
            mudou = True
    return q, mudou


def naive_rag(retriever: Retriever, query: str) -> Resposta:
    """Sempre responde com o topo, sem avaliar a qualidade."""
    rid, score = retriever.top(query)
    return Resposta(rid, score, CONFIANTE, corrigido=False)


def corrective_rag(retriever: Retriever, query: str,
                   tau_hi: float = 0.30, tau_lo: float = 0.20) -> Resposta:
    """Avalia a recuperação e corrige (reescreve) ou abstém quando insegura."""
    rid, score = retriever.top(query)
    if score >= tau_hi:
        return Resposta(rid, score, CONFIANTE, corrigido=False)
    # ambíguo ou fraco: tenta corrigir reescrevendo a consulta
    q2, mudou = expandir(query)
    if mudou:
        rid2, score2 = retriever.top(q2)
        if score2 > score:
            rid, score = rid2, score2
        if score >= tau_hi:
            return Resposta(rid, score, AMBIGUO, corrigido=True)
    if score < tau_lo:
        return Resposta("ABSTENCAO", score, FRACO, corrigido=mudou)
    return Resposta(rid, score, AMBIGUO, corrigido=mudou)
