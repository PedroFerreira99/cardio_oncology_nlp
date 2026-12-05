"""
training/finetune_gliner.py
----------------------------
Fine-tunes GLiNER-BioMed no MACCROBAT. Compatível com gliner 0.2.26+
Detecta automaticamente a API disponível na versão instalada.

Uso:
    python -m training.finetune_gliner --data data/maccrobat --epochs 5
    python -m training.finetune_gliner --data data/maccrobat --epochs 1 --batch-size 2
"""

import os
import json
import inspect
import argparse
from pathlib import Path
from loguru import logger

os.environ["TOKENIZERS_PARALLELISM"] = "true"


def _get_collator(model):
    from gliner.data_processing import collator as col_module
    for name in ["SpanDataCollator", "UniEncoderSpanDataCollator",
                 "TokenDataCollator", "UniEncoderTokenDataCollator"]:
        if hasattr(col_module, name):
            logger.info(f"Collator: {name}")
            return getattr(col_module, name)(
                config=model.config,
                data_processor=model.data_processor,
                prepare_labels=True,
            )
    raise ImportError(f"No compatible collator. Available: {[x for x in dir(col_module) if 'Collator' in x]}")


def _build_training_args(output_dir, lr, batch_size, epochs, device, n_train):
    from gliner.training import TrainingArguments
    params = inspect.signature(TrainingArguments.__init__).parameters

    kwargs = dict(
        output_dir=str(output_dir),
        learning_rate=lr,
        weight_decay=0.01,
        lr_scheduler_type="linear",
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        save_strategy="epoch",
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,  # menor loss = melhor
        dataloader_num_workers=0,
        use_cpu=(device == "cpu"),
        report_to="none",
        logging_steps=50,
    )

    # evaluation_strategy → eval_strategy (transformers 4.46+)
    if "eval_strategy" in params:
        kwargs["eval_strategy"] = "epoch"
    elif "evaluation_strategy" in params:
        kwargs["evaluation_strategy"] = "epoch"

    # warmup_ratio → warmup_steps (gliner 0.2.26+)
    if "warmup_steps" in params:
        kwargs["warmup_steps"] = max(1, int(0.1 * epochs * n_train // batch_size))
    elif "warmup_ratio" in params:
        kwargs["warmup_ratio"] = 0.1

    # others_lr (nem sempre existe)
    if "others_lr" in params:
        kwargs["others_lr"] = 1e-5
        kwargs["others_weight_decay"] = 0.01

    return TrainingArguments(**kwargs)


def _build_trainer(model, args, train_ds, test_ds, collator):
    from gliner.training import Trainer
    params = inspect.signature(Trainer.__init__).parameters

    kwargs = dict(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        data_collator=collator,
    )

    tok = model.data_processor.transformer_tokenizer
    if "tokenizer" in params:
        kwargs["tokenizer"] = tok
    elif "processing_class" in params:
        kwargs["processing_class"] = tok

    return Trainer(**kwargs)


def finetune_gliner(
    data_dir:        str,
    output_dir:      str   = "models/gliner-cardio-oncology",
    base_model:      str   = "Ihor/gliner-biomed-base-v1.0",
    num_epochs:      int   = 5,
    batch_size:      int   = 4,
    learning_rate:   float = 5e-6,
    train_data_path: str   = None,
    test_data_path:  str   = None,
):
    import torch
    from gliner import GLiNER

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Dados ──────────────────────────────────────────────────────────────
    train_path = Path(train_data_path or "training/data/train.json")
    test_path  = Path(test_data_path  or "training/data/test.json")

    if not train_path.exists():
        from training.prepare_data import prepare_splits
        prepare_splits(data_dir=data_dir, output_dir="training/data")

    train_data = json.loads(train_path.read_text(encoding="utf-8"))
    test_data  = json.loads(test_path.read_text(encoding="utf-8"))

    # Filtra frases sem entidades — causam tensors de dimensão 0 no collator
    train_data = [d for d in train_data if d.get("ner")]
    test_data  = [d for d in test_data  if d.get("ner")]
    logger.info(f"Train: {len(train_data)} | Test: {len(test_data)} (com entidades)")

    # ── Modelo ─────────────────────────────────────────────────────────────
    logger.info(f"A carregar: {base_model}")
    model = GLiNER.from_pretrained(base_model)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")

    # ── Dataset ────────────────────────────────────────────────────────────
    dataset_loaded = False
    for module_path in [
        "gliner.data_processing",
        "gliner.data_processing.dataset",
        "gliner.data_processing.datasets",
    ]:
        try:
            import importlib
            mod = importlib.import_module(module_path)
            GLiNERDataset = getattr(mod, "GLiNERDataset")
            train_ds = GLiNERDataset(train_data, model.config, model.data_processor)
            test_ds  = GLiNERDataset(test_data,  model.config, model.data_processor)
            logger.info(f"GLiNERDataset from {module_path}")
            dataset_loaded = True
            break
        except Exception:
            continue

    if not dataset_loaded:
        train_ds, test_ds = train_data, test_data
        logger.info("Raw data (lista de dicts)")

    # ── Collator + Training args + Trainer ────────────────────────────────
    collator      = _get_collator(model)
    training_args = _build_training_args(
        output_dir, learning_rate, batch_size, num_epochs, device, len(train_data)
    )
    trainer = _build_trainer(model, training_args, train_ds, test_ds, collator)

    # ── Treino ─────────────────────────────────────────────────────────────
    steps = num_epochs * len(train_data) // batch_size
    logger.info(f"Iniciando fine-tuning: {num_epochs} épocas, ~{steps} steps")
    logger.info("Tempo estimado: ~2-4h em CPU, ~20-30min em GPU")
    trainer.train()

    # ── Guarda ─────────────────────────────────────────────────────────────
    final_path = output_dir / "final"
    model.save_pretrained(str(final_path))
    logger.success(f"Modelo guardado: {final_path}")

    try:
        results = trainer.evaluate()
        logger.info(f"Resultados: {results}")
        (output_dir / "metrics.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
    except Exception as e:
        logger.warning(f"Avaliação final falhou: {e}")

    return str(final_path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data",       required=True)
    p.add_argument("--output",     default="models/gliner-cardio-oncology")
    p.add_argument("--base-model", default="Ihor/gliner-biomed-base-v1.0")
    p.add_argument("--epochs",     type=int,   default=5)
    p.add_argument("--batch-size", type=int,   default=4)
    p.add_argument("--lr",         type=float, default=5e-6)
    p.add_argument("--train-data", default=None)
    p.add_argument("--test-data",  default=None)
    args = p.parse_args()

    finetune_gliner(
        data_dir=args.data, output_dir=args.output,
        base_model=args.base_model, num_epochs=args.epochs,
        batch_size=args.batch_size, learning_rate=args.lr,
        train_data_path=args.train_data, test_data_path=args.test_data,
    )