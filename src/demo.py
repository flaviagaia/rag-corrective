"""Demo: RAG ingênuo vs Corrective RAG (~1s).

    python src/demo.py
"""

from __future__ import annotations

import json
from pathlib import Path

from corrective import Retriever, corrective_rag, naive_rag

ROOT = Path(__file__).parent.parent


def acerta(resp, item) -> bool:
    return resp.rotulo == item["gold"]


def main() -> None:
    docs = json.loads((ROOT / "data" / "lei_lgpd.json").read_text(encoding="utf-8"))["nodes"]
    queries = json.loads((ROOT / "data" / "consultas.json").read_text(encoding="utf-8"))
    r = Retriever(docs)

    tipos = ["respondivel", "dificil", "fora_do_acervo"]
    acc = {"naive": {t: [0, 0] for t in tipos}, "corrective": {t: [0, 0] for t in tipos}}
    falsa_resposta = {"naive": 0, "corrective": 0}  # respondeu algo fora do acervo

    print("=" * 74)
    print("Corrective RAG: avaliar a recuperação antes de responder (LGPD)")
    print("=" * 74)
    for item in queries:
        n = naive_rag(r, item["q"])
        c = corrective_rag(r, item["q"])
        for nome, resp in (("naive", n), ("corrective", c)):
            acc[nome][item["tipo"]][0] += acerta(resp, item)
            acc[nome][item["tipo"]][1] += 1
            if item["tipo"] == "fora_do_acervo" and resp.rotulo != "ABSTENCAO":
                falsa_resposta[nome] += 1
        marca = {"naive": "✓" if acerta(n, item) else "✗", "corr": "✓" if acerta(c, item) else "✗"}
        print(f"\n[{item['tipo']}] {item['q']}")
        print(f"   ingênuo {marca['naive']}: {n.rotulo} (conf {n.confianca:.2f})")
        print(f"   corretivo {marca['corr']}: {c.rotulo} ({c.estado}"
              f"{', reescrito' if c.corrigido else ''}, conf {c.confianca:.2f})")

    print("\n" + "=" * 74)
    print(f"{'tipo':<18}{'ingênuo':>14}{'corretivo':>14}")
    for t in tipos:
        print(f"{t:<18}{acc['naive'][t][0]}/{acc['naive'][t][1]:<12}"
              f"{acc['corrective'][t][0]}/{acc['corrective'][t][1]}")
    print(f"\nRespostas erradas em pergunta FORA do acervo (risco de alucinação): "
          f"ingênuo {falsa_resposta['naive']}, corretivo {falsa_resposta['corrective']}.")
    print("O corretivo recupera as difíceis reescrevendo, e abstém no que não tem base.")


if __name__ == "__main__":
    main()
