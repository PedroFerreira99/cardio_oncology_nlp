# run_reeval.ps1
# Orquestra a reexecução completa: split → verificar → fine-tuning → avaliar
# Corre a partir da raiz do projecto (cardio_oncology_nlp_vfim).

$ErrorActionPreference = "Stop"

function Header($msg) {
    Write-Host ""
    Write-Host ("═" * 66) -ForegroundColor Cyan
    Write-Host "  $msg" -ForegroundColor Cyan
    Write-Host ("═" * 66) -ForegroundColor Cyan
    Write-Host ""
}

function Ok($msg)   { Write-Host "  OK — $msg" -ForegroundColor Green }
function Info($msg) { Write-Host "  $msg" -ForegroundColor Yellow }

# ── Pré-condições ──────────────────────────────────────────────────────────
if (-not (Test-Path "training/prepare_data.py")) {
    Write-Host "ERRO: corre este script a partir da raiz do projecto." -ForegroundColor Red
    Write-Host "      Espera encontrar training/prepare_data.py aqui."
    exit 1
}
if (-not (Test-Path "verify_split.py")) {
    Write-Host "ERRO: verify_split.py não encontrado na raiz." -ForegroundColor Red
    exit 1
}
if (-not (Test-Path "eval_holdout.py")) {
    Write-Host "ERRO: eval_holdout.py não encontrado na raiz." -ForegroundColor Red
    exit 1
}

# ── 1/4 — Regenerar splits ─────────────────────────────────────────────────
Header "1/4  Regenerar splits (nível do documento)"
python -m training.prepare_data --data data/maccrobat --output training/data
if ($LASTEXITCODE -ne 0) { Write-Host "ERRO em prepare_data" -ForegroundColor Red; exit 1 }
Ok "splits gerados"

# ── 2/4 — Verificar integridade ────────────────────────────────────────────
Header "2/4  Verificar integridade do split"
python verify_split.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERRO: split falhou a verificação." -ForegroundColor Red
    Write-Host "      Verifica se o patch em training/prepare_data.py foi aplicado."
    exit 1
}
Ok "split validado"

# ── 3/4 — Fine-tuning ──────────────────────────────────────────────────────
Header "3/4  Fine-tuning GLiNER-BioMed (5 épocas)"
Info "(~20 min em GPU / ~2h em CPU)"
python -m training.finetune_gliner --data data/maccrobat --epochs 5
if ($LASTEXITCODE -ne 0) { Write-Host "ERRO em finetune_gliner" -ForegroundColor Red; exit 1 }
Ok "modelo fine-tuned guardado em models/gliner-cardio-oncology/"

# ── 4/4 — Avaliação sobre holdout ──────────────────────────────────────────
Header "4/4  Avaliação apenas sobre documentos de teste"
python eval_holdout.py --data data/maccrobat --split training/data/split_docs.json --output evaluation/results_holdout
if ($LASTEXITCODE -ne 0) { Write-Host "ERRO em eval_holdout" -ForegroundColor Red; exit 1 }
Ok "avaliação concluída"

# ── Fim ────────────────────────────────────────────────────────────────────
Header "PRONTO"
Write-Host "  Resultados em: evaluation/results_holdout/"                     -ForegroundColor Green
Write-Host "  CSV global:    evaluation/results_holdout/results_global.csv"   -ForegroundColor Green
Write-Host "  CSV por tipo:  evaluation/results_holdout/results_per_label.csv" -ForegroundColor Green
Write-Host ""
Write-Host "  Próximo passo: envia o output das últimas 30 linhas ao Claude" -ForegroundColor Yellow
Write-Host "                 para actualizar as tabelas e o texto da tese."   -ForegroundColor Yellow
