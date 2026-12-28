# Barber Visagism — Protótipo de Visagismo Subtrativo com IA

Analisa geometria facial e zonas de densidade da barba via **MediaPipe FaceLandmarker + OpenCV (CIELAB e textura)**, gera um plano de visagismo (via Gemini) e renderiza **3 opções visuais de corte/barba** com validação automática contra geração de pelo em pele limpa (*bare skin guard*).

## Motores suportados
- `qwen` (padrão): **Qwen-Image-Edit 2511 (4-bit local, Apache 2.0)**
- `flux`: **FLUX.1 Kontext [dev] (4-bit local)**
- `both`: gera comparativo lado a lado (`compare.html`) entre Qwen e FLUX
- `gemini`: **Gemini Image API (cloud)**

## Uso rápido

```powershell
$env:GEMINI_API_KEY="SUA_CHAVE_AQUI"

# A partir de uma foto (motor local Qwen):
python barber_prototype.py caminho\da\foto.jpg

# Capturando direto da webcam:
python barber_prototype.py --webcam

# Apenas métricas e plano (sem renderizar imagens):
python barber_prototype.py caminho\da\foto.jpg --skip-render

# Comparativo Qwen vs FLUX reutilizando o plano salvo:
python barber_prototype.py caminho\da\foto.jpg --engine both --reuse-plan
```

Os relatórios HTML e imagens geradas são salvos localmente em `output/barber_report/`.
