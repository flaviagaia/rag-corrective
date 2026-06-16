# Corrective RAG — saber quando NÃO sabe

[🇧🇷 Português](#-português) · [🇺🇸 English](#-english)

Python 3.10+ · scikit-learn · 100% offline, sem API key · MIT License

Dados públicos: LGPD (Lei nº 13.709/2018), arts. 6º e 7º.

> **Em uma frase:** o RAG comum confia no que recuperou e responde sempre, mesmo
> quando o acervo não tem a resposta (e aí o modelo inventa). O Corrective RAG avalia
> a recuperação antes: se está confiante, responde; se está fraca, reescreve a
> consulta ou **abstém**. No experimento, o ingênuo deu **3 respostas erradas com
> confiança** em perguntas fora do acervo; o corretivo, **zero**.

---

## 🇧🇷 Português

### O problema
RAG ingênuo sempre pega o trecho mais parecido e responde. Em duas situações isso
quebra: quando a pergunta está **fora do acervo** (ele devolve um trecho irrelevante
e o LLM alucina em cima dele) e quando há **descasamento de vocabulário** (a pergunta
usa palavras diferentes das do documento e o trecho certo nem aparece).

### Como funciona (o técnico)
O Corrective RAG (Yan et al., 2024) coloca um **avaliador de recuperação** no meio:

```
recupera -> confiança = melhor similaridade
  CONFIANTE (>= τ_hi)            -> responde com o topo
  AMBÍGUO / FRACO (< τ_hi)       -> REESCREVE a consulta (expansão por sinônimos) e busca de novo
     se ficou confiante          -> responde
     se continua fraca (< τ_lo)  -> ABSTÉM ("sem base suficiente no acervo")
```

A abstenção é o que separa o corretivo do ingênuo: ele prefere dizer "não encontrei"
a inventar. Limiares (τ_hi, τ_lo) são hiperparâmetros (dialogam com o optuna-rag-tuning).

### Resultado real deste repositório
9 consultas: respondíveis, difíceis (descasamento de vocabulário) e fora do acervo.

| tipo de consulta | RAG ingênuo | Corrective RAG |
| ---------------- | ----------- | -------------- |
| respondível | 2/3 | 2/3 |
| difícil (reescrita) | 1/3 | **2/3** |
| fora do acervo | 0/3 | **3/3 (abstém)** |
| **respostas falsas fora do acervo** | **3** | **0** |

O corretivo recupera consultas difíceis reescrevendo (ex.: "sem pedir autorização" →
"consentimento", achando o Art. 7º, I) e, no que não tem base, abstém em vez de
alucinar. Numa das difíceis ele também abstém em vez de chutar: prudência > palpite.

### Como explicar em 30 segundos
O RAG comum é o aluno que responde toda questão, mesmo as que não estudou, e às vezes
acerta por sorte e às vezes inventa. O Corrective RAG é o aluno que, quando não tem
certeza, ou reformula a pergunta para si mesmo, ou escreve "não sei" em vez de chutar.

### Execução
```
pip install -r requirements.txt
python src/demo.py        # ingênuo vs corretivo, com a tabela por tipo
pytest tests/ -v          # 6 testes
```

### Estrutura
```
data/lei_lgpd.json   # acervo (arts. 6º e 7º)
data/consultas.json  # consultas: respondível / difícil / fora do acervo
src/corrective.py    # avaliador de recuperação + reescrita + abstenção
src/demo.py          # ingênuo vs corretivo
tests/               # um invariante por lição (inclui "abstém fora do acervo")
```

### Limitações honestas
Avaliador por limiar de similaridade e reescrita por mapa de sinônimos; no método
original, o avaliador é um classificador treinado e a correção pode incluir busca na
web e refinamento de conhecimento. Os limiares dependem do corpus. O objetivo é
isolar o comportamento central: **detectar recuperação ruim e não responder no vácuo.**

### Referências científicas (crédito aos autores)
- Yan, S. et al. (2024). Corrective Retrieval Augmented Generation. arXiv:2401.15884.
- Lewis et al. (2020). Retrieval-Augmented Generation. NeurIPS. · Gao et al. (2024). RAG: A Survey.
- LGPD (Lei nº 13.709/2018): ato oficial de domínio público (Planalto/gov.br).

Reimplementação didática e offline; crédito às autoras e aos autores originais.

---

## 🇺🇸 English

**In one line:** a naive RAG always answers from the closest chunk, even when the
corpus has no answer (and the LLM hallucinates). Corrective RAG evaluates retrieval
first: if confident, answer; if weak, rewrite the query or **abstain**. Here the naive
system gave 3 confident wrong answers on out-of-corpus questions; corrective gave 0.

### How it works
A retrieval evaluator (Yan et al., 2024) labels the top similarity as confident /
ambiguous / weak; weak triggers a query rewrite (synonym expansion) and, if still
weak, abstention. Thresholds are hyperparameters.

### Real result
| query type | naive RAG | Corrective RAG |
| ---------- | --------- | -------------- |
| answerable | 2/3 | 2/3 |
| hard (rewrite) | 1/3 | 2/3 |
| out-of-corpus | 0/3 | 3/3 (abstains) |
| **false answers out-of-corpus** | **3** | **0** |

### Running
```
pip install -r requirements.txt
python src/demo.py
pytest tests/ -v          # 6 tests
```

### References
Yan et al. (2024), Corrective RAG; Lewis et al. (2020), RAG; Gao et al. (2024), survey.

---

Part of my LinkedIn series on RAG efficiency → [Flávia Gaia](https://www.linkedin.com/in/flavia-gaia/)
