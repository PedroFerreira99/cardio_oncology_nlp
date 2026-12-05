# Avaliação da anonimização

Este pacote implementa a avaliação quantitativa do teu componente de
anonimização, para preencher a Secção 5.7 da tese (OB4).

## O que está aqui

    reports/                 20 relatórios sintéticos + gold standard (.ann)
      report_01.txt   ...    → texto do relatório
      report_01.ann   ...    → anotações PHI (formato brat)
      ... (20 pares)
    gold/                    Cópia dos .ann (para referência isolada)
    generate_corpus.py       Script que gerou o corpus (não precisas de correr)
    evaluate_deid.py         Script de avaliação — CORRES ISTO
    summary.json             Estatísticas do corpus gerado

## Sumário do corpus

    20 relatórios de cardio-oncologia em inglês (5 templates × 4 variantes)
    400 anotações PHI no total, distribuídas por 9 categorias:

        DATE         96   (múltiplas datas por relatório — admissão, exames, etc.)
        DOCTOR       76   (Attending + Referring, várias menções cada)
        HOSPITAL     44   (nomes de instituições, várias menções)
        AGE          40   (idades explícitas)
        PATIENT      36   (nomes de pacientes)
        PHONE        36   (telefones formatados)
        PROFESSION   32   (profissões específicas)
        LOCATION     20   (cidade, estado)
        ID           20   (MRN — números de processo)

## Passos

### 1. Colocar tudo na raiz do projecto

Copia o conteúdo desta pasta para uma pasta `deid_eval/` na raiz do teu
projecto:

    C:\Users\pedro\PycharmProjects\cardio_oncology_nlp_vfim\
      deid_eval/
        reports/
        gold/
        evaluate_deid.py
        ...

### 2. Correr a avaliação

Na raiz do projecto, com o venv activado:

    python deid_eval\evaluate_deid.py --data deid_eval\reports --output deid_eval\results

### 3. O que vais ver

O script vai carregar o RoBERTa i2b2 (pode demorar 1-2 min a arrancar),
correr sobre os 20 relatórios (~5-10 min em CPU), e imprimir uma tabela
com precision/recall/F1 por categoria + micro-agregado.

Grava em `deid_eval/results/`:

    results_summary.json     Métricas completas em JSON
    per_category.csv         Recall por categoria (para tabela na tese)
    false_negatives.tsv      PHI que escapou — CADA UMA com contexto
    category_mismatches.tsv  PHI detectada mas com label errado
    false_positives.tsv      Falsos positivos (over-detection)

### 4. Envia-me o output

Manda-me:
1. Cola-me o output da consola (as tabelas)
2. Se puder ser, envia-me também o `results_summary.json` e o
   `false_negatives.tsv`

Com isto escrevo a Secção 5.7 completa, incluindo análise crítica dos
false negatives e da limitação estrutural do HOSPITAL não ser detectado.

## Nota importante — limitações que este teste vai revelar

O teu anonimizador tem `PHI_LABELS = {"NAME", "DATE", "AGE", "LOCATION",
"ID", "CONTACT", "PROFESSION"}`. Duas coisas importantes a saber antes
de correres:

1. **NÃO detecta HOSPITAL** — a categoria não está no filtro. O RoBERTa
   internamente pode detectar (é treinado em i2b2 que tem HOSPITAL),
   mas o filtro descarta-o. Vais ver 44 false negatives por causa disto.
   Isto é uma **descoberta útil** — permite escrever "the current filter
   should be extended to include HOSPITAL, which the underlying model
   detects but the pipeline discards" e é próxima follow-up trivial.

2. **NAME é único** — colapsa PATIENT e DOCTOR. O gold distingue, mas
   ambos os tipos são creditados quando o sistema devolve "NAME". Isto
   é o comportamento correcto do teu sistema; não é limitação a corrigir.

3. **CONTACT = PHONE** — o teu sistema chama CONTACT ao que o gold chama
   PHONE. Mapeado no script; sem impacto nas métricas.

## Se o script falhar

Erros mais prováveis e como resolver:

**`ModuleNotFoundError: No module named 'src'`** — não estás a correr
a partir da raiz do projecto. `cd` para a raiz e corre com o caminho
completo `python deid_eval\evaluate_deid.py`.

**Erro no RoBERTa a carregar** — provavelmente o modelo não está em
cache. A primeira execução descarrega da HuggingFace (~500 MB).
Verifica que tens ligação à internet nesse primeiro run.

**AttributeError sobre `_roberta_detect`** — o `roberta_anonymizer.py`
foi editado e as funções internas mudaram de nome. Envia-me o ficheiro
actual e ajusto o import.
