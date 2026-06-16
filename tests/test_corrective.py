"""A tese do Corrective RAG vira invariante: ele sabe quando NÃO sabe."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from corrective import Retriever, corrective_rag, expandir, naive_rag  # noqa: E402

docs = json.loads((ROOT / "data" / "lei_lgpd.json").read_text(encoding="utf-8"))["nodes"]
queries = json.loads((ROOT / "data" / "consultas.json").read_text(encoding="utf-8"))
r = Retriever(docs)


def _acerta(resp, item):
    return resp.rotulo == item["gold"]


def test_ingenuo_nunca_abstem():
    """O RAG ingênuo sempre responde algo, mesmo sem base."""
    assert all(naive_rag(r, it["q"]).rotulo != "ABSTENCAO" for it in queries)


def test_corretivo_abstem_fora_do_acervo():
    """Em pergunta fora do acervo, o corretivo abstém (não inventa)."""
    fora = [it for it in queries if it["tipo"] == "fora_do_acervo"]
    assert fora and all(corrective_rag(r, it["q"]).rotulo == "ABSTENCAO" for it in fora)


def test_corretivo_zera_resposta_falsa_fora_do_acervo():
    """O ingênuo dá respostas falsas fora do acervo; o corretivo, zero."""
    fora = [it for it in queries if it["tipo"] == "fora_do_acervo"]
    falsas_naive = sum(naive_rag(r, it["q"]).rotulo != "ABSTENCAO" for it in fora)
    falsas_corr = sum(corrective_rag(r, it["q"]).rotulo != "ABSTENCAO" for it in fora)
    assert falsas_naive == len(fora)
    assert falsas_corr == 0


def test_correcao_recupera_dificeis():
    """A reescrita recupera pelo menos uma consulta difícil que o ingênuo erra."""
    dificeis = [it for it in queries if it["tipo"] == "dificil"]
    ganhos = sum(corrective_rag(r, it["q"]).corrigido and _acerta(corrective_rag(r, it["q"]), it)
                 and not _acerta(naive_rag(r, it["q"]), it) for it in dificeis)
    assert ganhos >= 1


def test_corretivo_acerta_mais_no_total():
    naive_ok = sum(_acerta(naive_rag(r, it["q"]), it) for it in queries)
    corr_ok = sum(_acerta(corrective_rag(r, it["q"]), it) for it in queries)
    assert corr_ok > naive_ok


def test_expandir_substitui_sinonimo():
    q2, mudou = expandir("posso tratar sem autorização?")
    assert mudou and "consentimento" in q2 and "autorizacao" not in q2
