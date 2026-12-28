# Simulador de Corte de Cabelo e Barba com IA

Analisa uma foto do rosto (ou imagem da webcam) e gera **3 sugestões realistas de corte de cabelo e estilo de barba**, respeitando onde a barba realmente cresce na pessoa — sem "inventar" barba em áreas de pele limpa.

## O que o projeto faz
1. Mede o formato do rosto e mapeia onde há barba cheia, rala ou pele limpa.
2. Sugere 3 estilos de corte e barba pensados para o formato do rosto.
3. Gera as prévias visuais e monta uma página HTML para comparar o antes e depois.

## Modelos de imagem suportados
- `qwen` (padrão): roda localmente na placa de vídeo (gratuito e uso comercial livre).
- `flux`: alternativa local de alta qualidade.
- `both`: gera uma tela comparando Qwen e FLUX lado a lado.
- `gemini`: geração na nuvem via API do Google.

## Como usar

```powershell
$env:GEMINI_API_KEY="SUA_CHAVE_AQUI"

# Gerar 3 sugestões a partir de uma foto:
python barber_prototype.py caminho\da\foto.jpg

# Tirar foto direto da webcam:
python barber_prototype.py --webcam

# Gerar apenas a análise e o plano (sem renderizar imagens):
python barber_prototype.py caminho\da\foto.jpg --skip-render

# Comparar os dois modelos locais lado a lado:
python barber_prototype.py caminho\da\foto.jpg --engine both --reuse-plan
```

Os resultados (imagens e páginas HTML) são salvos localmente em `output/barber_report/`.
