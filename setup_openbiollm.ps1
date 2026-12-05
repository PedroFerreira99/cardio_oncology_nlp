# setup_openbiollm.ps1
# Configura o OpenBioLLM-8B no Ollama para uso no pipeline cardio-oncologia
# Executa com: .\setup_openbiollm.ps1

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Setup OpenBioLLM-8B para Cardio-Oncologia" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

# Passo 1 — Cria o Modelfile com o template correcto do Llama-3
Write-Host "`n[1/3] A criar Modelfile..." -ForegroundColor Yellow

$modelfile = @"
FROM hf.co/QuantFactory/OpenBioLLM-Llama3-8B-GGUF:Q4_K_M

TEMPLATE """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
{{ .System }}<|eot_id|><|start_header_id|>user<|end_header_id|>
{{ .Prompt }}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""

PARAMETER temperature 0.3
PARAMETER num_predict 1024
PARAMETER stop "<|eot_id|>"
"@

$modelfile | Out-File -FilePath "Modelfile" -Encoding utf8
Write-Host "   Modelfile criado." -ForegroundColor Green

# Passo 2 — Regista o modelo no Ollama
Write-Host "`n[2/3] A registar modelo no Ollama..." -ForegroundColor Yellow
ollama create openbiollm -f Modelfile

if ($LASTEXITCODE -eq 0) {
    Write-Host "   Modelo registado com sucesso." -ForegroundColor Green
} else {
    Write-Host "   Erro ao registar modelo." -ForegroundColor Red
    exit 1
}

# Passo 3 — Actualiza o .env
Write-Host "`n[3/3] A actualizar .env..." -ForegroundColor Yellow

$envPath = ".env"

if (Test-Path $envPath) {
    $content = Get-Content $envPath
    $content = $content -replace "OLLAMA_MODEL=.*", "OLLAMA_MODEL=openbiollm"
    $content | Set-Content $envPath -Encoding utf8
    Write-Host "   .env actualizado." -ForegroundColor Green
} else {
    # Cria .env se nao existir
    @"
OLLAMA_MODEL=openbiollm
OLLAMA_URL=http://localhost:11434
LOG_LEVEL=INFO
"@ | Out-File -FilePath $envPath -Encoding utf8
    Write-Host "   .env criado." -ForegroundColor Green
}

# Passo 4 — Testa o modelo
Write-Host "`n[Teste] A testar o modelo..." -ForegroundColor Yellow

$testResult = python -c "
import requests
try:
    r = requests.post('http://localhost:11434/api/chat', json={
        'model': 'openbiollm',
        'messages': [
            {'role': 'system', 'content': 'You are a cardio-oncology physician.'},
            {'role': 'user', 'content': 'In one sentence, what is cardiotoxicity?'}
        ],
        'stream': False,
        'options': {'num_predict': 100}
    }, timeout=120)
    print(r.json()['message']['content'])
except Exception as e:
    print(f'ERRO: {e}')
"

Write-Host "   Resposta: $testResult" -ForegroundColor White

Write-Host "`n========================================" -ForegroundColor Cyan
Write-Host "  Setup completo!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Para usar no pipeline:" -ForegroundColor White
Write-Host "   python example.py --synthetic" -ForegroundColor Yellow
Write-Host ""
