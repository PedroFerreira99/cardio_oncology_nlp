# Final held-out NER evaluation

Esta pasta prepara e executa a avaliação final de NER sem alterar os adapters do projeto.

## Metodologia

O MACCROBAT é dividido ao nível do documento:

- 140 documentos: treino
- 30 documentos: validação / seleção do melhor checkpoint
- 30 documentos: teste final
- seed: 42

O conjunto de teste não entra no treino nem na seleção do checkpoint da execução final.

**Nota metodológica importante:** o mesmo corpus MACCROBAT já foi usado nos experimentos
exploratórios anteriores da dissertação. Por isso, o texto da tese deve dizer que o conjunto
é *held out from the final training and model-selection procedure*, e não afirmar que estes
documentos nunca participaram em qualquer experiência exploratória anterior. Uma avaliação
completamente externa exigiria um corpus adicional.

Os thresholds ficam congelados nos valores já usados durante o desenvolvimento:

- GLiNER-BioMed zero-shot: 0.40
- GLiNER-BioMed adapted: 0.40
- d4data/biomedical-ner-all: 0.70
- Ensemble threshold: 0.40

Não alterar estes valores depois de observar os resultados do test set.

## 1. Preparar o split

Na raiz do projeto:

```powershell
python chapter4_experiments/prepare_ner_final_split.py --data data/maccrobat --output chapter4_experiments/ner_final_data
```

Verificar:

```powershell
python chapter4_experiments/verify_ner_final_split.py --split chapter4_experiments/ner_final_data/split_docs_final.json --data data/maccrobat
```

## 2. Treinar novamente o GLiNER adaptado

O script de treino atual aceita caminhos separados de treino e avaliação. Para esta execução,
`validation.json` é passado no argumento legado `--test-data`, mas é usado pelo Trainer
como `eval_dataset` para seleção do melhor checkpoint.

```powershell
python -m training.finetune_gliner `
  --data data/maccrobat `
  --output models/gliner-cardio-oncology-final `
  --epochs 5 `
  --batch-size 4 `
  --lr 5e-6 `
  --train-data chapter4_experiments/ner_final_data/train.json `
  --test-data chapter4_experiments/ner_final_data/validation.json
```

O modelo final deverá ficar em:

```text
models/gliner-cardio-oncology-final/final
```

## 3. Executar o teste final UMA VEZ

```powershell
python chapter4_experiments/chapter4_ner_final_evaluation.py `
  --data data/maccrobat `
  --split chapter4_experiments/ner_final_data/split_docs_final.json `
  --model-path models/gliner-cardio-oncology-final/final `
  --output-dir chapter4_results/ner_final/heldout
```

São avaliadas as mesmas cinco configurações:

1. Regex baseline
2. d4data/biomedical-ner-all
3. GLiNER-BioMed zero-shot
4. GLiNER-BioMed adapted
5. Ensemble adapted + d4data

O script calcula:

- exact Precision / Recall / F1
- relaxed-overlap Precision / Recall / F1
- métricas por categoria
- 95% bootstrap confidence intervals ao nível do documento
- falsos positivos e falsos negativos do ensemble
- complementaridade entre o modelo adaptado e o transformer geral
- tabelas LaTeX para o Chapter 4

## Depois do teste final

Não afinar modelos, thresholds, mapping ou ensemble com base nos 30 documentos de teste.
Se aparecer um erro de implementação do próprio evaluator, pode ser corrigido e documentado;
não usar os resultados para alterar o comportamento dos modelos.

Envia ao ChatGPT:

- `chapter4_ner_final_summary.txt`
- `overall_exact.csv`
- `overall_overlap.csv`
- `per_type_exact_ensemble.csv`
- `per_type_overlap_ensemble.csv`
- `bootstrap_95ci.csv`
- `false_negatives_ensemble_overlap.csv`
- `false_positives_ensemble_overlap.csv`
- `model_complementarity_overlap.csv`

e a secção NER do Chapter 4 pode ser fechada com os resultados finais.
