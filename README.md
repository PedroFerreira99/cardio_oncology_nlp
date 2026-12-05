# Cardio-Oncology NLP Pipeline v2.0

Sistema de extracção, anonimização, NER, RE e exportação estruturada
de relatórios clínicos de cardio-oncologia.

## Arquitectura (Clean Architecture)

```
src/
├── domain/                          # Camada de domínio — zero dependências externas
│   ├── entities/
│   │   ├── clinical.py              # ClinicalEntity, ClinicalRelation, StructuredReport
│   │   └── pipeline.py             # PipelineState (estado partilhado LangGraph)
│   └── ports/
│       └── __init__.py             # AnonymizerPort, NERPort, REPort, LLMPort (interfaces)
│
├── adapters/                        # Implementações das interfaces
│   ├── anonymizers/
│   │   └── roberta_anonymizer.py   # obi/deid_roberta_i2b2 + regex + age bucketing
│   ├── ner/
│   │   ├── gliner_ner.py           # GLiNER-BioMed (PRIMARY — NAACL 2024)
│   │   ├── biomedical_ner.py       # d4data/biomedical-ner-all (comparison)
│   │   └── regex_ner.py            # rule-based baseline
│   ├── re/
│   │   └── glirel_re.py            # GLiREL zero-shot RE (ACL 2025) + rule-based
│   └── llm/
│       └── ollama_adapter.py       # Ollama local (free, private)
│
└── pipeline/
    ├── nodes/nodes.py              # Node functions (use ports, not adapters directly)
    └── graph.py                    # LangGraph + dependency injection
```

## Stack Tecnológico (2025)

| Componente | Tecnologia | Referência |
|---|---|---|
| Orquestração | LangGraph | Enterprise-grade, stateful |
| De-identificação | obi/deid_roberta_i2b2 | i2b2 2014, F1~0.92 |
| NER | **GLiNER-BioMed** (Ihor/gliner-biomed-base-v1.0) | arXiv 2504.00676, 2025 |
| RE | **GLiREL** (jackboyla/glirel-large-v0) | arXiv 2501.03172, ACL 2025 |
| RE fallback | Rule-based (cardio-oncology) | Domain knowledge |
| LLM | Ollama/Llama3.1 | Local, free, private |
| Validação | Pydantic v2 | Type-safe schemas |
| API | FastAPI | Async, OpenAPI |

## Instalação

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux/Mac

pip install -r requirements.txt
python -m spacy download en_core_web_sm
cp .env.example .env
```

## Uso

```bash
# Pipeline completo (GLiNER + GLiREL + Ollama)
python example.py

# Comparar abordagens NER
python example.py --ner regex
python example.py --ner transformer
python example.py --ner gliner

# Gerar caso sintético
python example.py --synthetic

# Avaliação no MACCROBAT
python -m evaluation.run_evaluation --data data/maccrobat --max-docs 20
python -m evaluation.run_evaluation --data data/maccrobat --output evaluation/results

# API REST
uvicorn src.api.main:app --reload
# Docs: http://localhost:8000/docs
```

## Substituir um modelo (Clean Architecture)

Para trocar o GLiNER por outro modelo NER:

```python
# 1. Cria src/adapters/ner/my_model.py
from src.domain.ports import NERPort
from src.domain.entities.clinical import ClinicalEntity

class MyModelAdapter(NERPort):
    def extract(self, text: str) -> list[ClinicalEntity]:
        # implementação
        ...

# 2. Passa ao pipeline — nada mais muda
from src.pipeline.graph import run_pipeline
state = run_pipeline(text=..., patient_id=...,
    anonymizer=RoBERTaAnonymizer(),
    ner=MyModelAdapter(),        # <-- só aqui
    re=GLiRELAdapter(),
    llm=OllamaAdapter())
```

## Avaliação MACCROBAT

Dataset: 200 relatórios clínicos com anotações manuais (brat standoff).
Métricas: Precision, Recall, F1 por abordagem e por tipo de entidade.

Resultados anteriores (20 docs, partial matching):
| Approach | Precision | Recall | F1 |
|---|---|---|---|
| Regex | 0.667 | 0.016 | 0.032 |
| d4data Transformer | 0.695 | 0.306 | 0.425 |
| **GLiNER-BioMed** | TBD | TBD | TBD |

## Fine-tuning para uso hospitalar (F1 > 0.70)

O fine-tuning adapta o GLiNER-BioMed ao domínio específico de cardio-oncologia,
melhorando significativamente a performance face ao modo zero-shot.

### 1. Prepara os dados
```bash
python -m training.prepare_data --data data/maccrobat --output training/data
```

### 2. Fine-tune (5-10 épocas, ~2h em CPU, ~20min em GPU)
```bash
python -m training.finetune_gliner --data data/maccrobat --epochs 5
```

### 3. Avalia todas as abordagens (inclui fine-tuned e ensemble)
```bash
python -m evaluation.run_evaluation --data data/maccrobat --output evaluation/results
```

### 4. Usa o modelo fine-tuned no pipeline
```bash
python example.py --ner finetuned
python example.py --ner ensemble   # melhor qualidade: finetuned + d4data
```

### Progressão de performance esperada
| Abordagem | F1 (200 docs MACCROBAT) |
|---|---|
| Regex | 0.012 |
| GLiNER zero-shot | 0.348 |
| d4data zero-shot | 0.541 |
| **GLiNER fine-tuned** | **~0.65-0.75** |
| **Ensemble (finetuned + d4data)** | **~0.70-0.80** |
