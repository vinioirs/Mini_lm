# 🚀 MiniLM Training no Google Colab

Este diretório contém os recursos necessários para treinar modelos MiniLM utilizando a infraestrutura gratuita do Google Colab (GPU T4 com 16GB VRAM) ou localmente.

## 📦 Versões Disponíveis

### 1. Stable (v6.1) 🛡️
- **Arquivo:** `MiniLM_Colab_Trainer.ipynb`
- **Arquitetura:** Transformer Clássico (FastMiniLM).
- **Foco:** Estabilidade, compatibilidade total e validação garantida.
- **Link:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/seu-usuario/seu-repo/blob/main/Colab_Training/MiniLM_Colab_Trainer.ipynb)

## 📄 Arquivos Auxiliares

- `MiniLM_Colab_Trainer.ipynb`: O notebook principal de treinamento.
- `console_chat.py`: Chat via terminal para testar modelos rapidamente.
- `extract_model.py`: Utilitário para extrair pesos de checkpoints `.ckpt`.
- `extract_vocab.py`: Utilitário para recuperar vocabulário de checkpoints interrompidos.
- `fix_checkpoint_bias.py`: Correção de chaves legadas (se necessário).

## ☁️ Guia Rápido: Google Colab

O Colab oferece GPUs Tesla T4 gratuitas, permitindo treinar modelos maiores e mais rápidos do que muitas GPUs locais.

### 1. Preparação
1. Tenha seu dataset em um arquivo `.txt` ou `.json` único.
2. Acesse [Google Colab](https://colab.research.google.com/).
3. Faça upload do arquivo `MiniLM_Colab_Trainer.ipynb`.

### 2. Configuração do Hardware
**IMPORTANTE:** Antes de rodar, vá em:
`Ambiente de execução` > `Alterar tipo de ambiente de execução` > Selecione **T4 GPU**.

### 3. Google Drive
O notebook montará seu Google Drive para salvar checkpoints automaticamente.
- Crie uma pasta `MiniLM_Project` no seu Drive.
- Coloque seu dataset lá.
- Os modelos serão salvos em `MiniLM_Project/models`.

### 4. Execução
Execute as células sequencialmente. O notebook gerencia:
- Instalação de dependências.
- Carregamento/Tokenização do dataset.
- Treinamento com Mixed Precision (AMP).
- Salvamento automático de checkpoints.

---

## 🏠 Execução Local (PC/Workstation)

Você também pode rodar este notebook localmente (Jupyter Lab/VS Code) para aproveitar o mesmo código de treinamento robusto. O notebook possui **fallback automático** para diferentes hardwares:

### Suporte de Hardware
| Hardware | Tecnologia | Status | Notas |
|----------|------------|--------|-------|
| **NVIDIA** | CUDA | ✅ Nativo | Melhor performance (Mixed Precision). |
| **AMD (Linux)** | ROCm | ✅ Nativo | Detectado como "CUDA". |
| **AMD (Windows)** | DirectML | ⚠️ Fallback | Requer `pip install torch-directml`. |
| **Apple (Mac)** | MPS | ✅ Nativo | M1/M2/M3 suportados. |
| **CPU** | - | 🐢 Lento | Apenas para testes de debug. |

### Como rodar localmente com AMD (Windows)
1. Instale o ambiente:
   ```bash
   pip install torch torch-directml jupyterlab
   ```
2. Abra o notebook:
   ```bash
   jupyter lab MiniLM_Colab_Trainer.ipynb
   ```
3. O script detectará `DirectML` automaticamente e usará sua GPU (ex: RX 6600).

## 💬 Testando o Modelo (Chat Console)

Você pode conversar com seu modelo treinado diretamente pelo terminal, sem precisar da GUI completa:

```bash
python console_chat.py --model "models/minilm_v6_colab_ep10.ckpt"
```

Parâmetros opcionais:
- `--temp`: Temperatura (padrão 0.8)
- `--topk`: Amostragem Top-K (padrão 40)

---

## 🛠️ Solução de Problemas

### Checkpoint incompleto?
Se o Colab desconectar antes de salvar o modelo final, use o script de extração:
```bash
python extract_vocab.py "caminho/do/ultimo_checkpoint.ckpt"
```
Isso gera o arquivo `_vocab.pt` necessário para carregar o modelo na GUI Desktop.

### Erro de chaves ("bias")?
Modelos antigos podem precisar de correção:
```bash
python fix_checkpoint_bias.py "modelo.ckpt"
```

