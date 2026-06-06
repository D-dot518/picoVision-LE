# picoVision-LE

Um detector de objetos compacto e rápido, projetado para implantação INT8 em CPUs de baixo consumo (x86 SSE4.2, ARM NEONv7). **LE** significa *Low End* — construído para rodar eficientemente em hardware antigo sem abrir mão da precisão. Aceita qualquer dataset no formato COCO — as classes são detectadas automaticamente a partir do arquivo JSON de anotações.

> **Desempenho** — usando o modelo INT8 ncnn com o motor de inferência incluído, o picoVision-LE alcança cerca de **20 ms por frame** em um **RK3328** (ARM Cortex-A53) e em um **Intel Core i3 (2ª geração)**. Nota: o mAP no COCO não foi medido pois o treinamento foi realizado em uma RTX 3050 de 6 GB, que tem memória insuficiente para o dataset COCO completo. A precisão em datasets personalizados é sólida para um modelo desse tamanho.

## Arquitetura

- **Backbone**: 4 estágios convolucionais, stride 16, canais `[16, 32, 48, 96]`
- **Head**: Head desacoplado com três ramos — classificação, regressão (l/t/r/b) e objetividade (objectness)
- **Estilo de detecção**: Anchor-free, amostragem de centro estilo FCOS
- **Funções de perda**: Focal loss sigmoidal (classificação) · GIoU (regressão) · BCE (objectness)
- **Treinamento**: Dois estágios — pré-treinamento FP32 seguido de QAT (Treinamento Consciente de Quantização)
- **Implantação**: Exportado para ncnn via PNNX para inferência INT8 eficiente em CPU
- **Compute alvo**: ~40 MOps com entrada 320×320

## Requisitos

Instale as dependências Python:

```bash
pip install -r requirements.txt
```

O pipeline de exportação também requer o binário **pnnx**. Baixe-o na [página de releases do PNNX](https://github.com/pnnx/pnnx/releases) e adicione ao seu `PATH`.

## Formato do Dataset

O projeto utiliza o formato padrão de anotações COCO. Estrutura de diretórios esperada:

```
SUA_PASTA_DE_DATASET/
  train/
    _annotations.coco.json
    imagem1.jpg
    imagem2.jpg
    ...
  valid/
    _annotations.coco.json
    imagem1.jpg
    ...
  test/          (opcional)
    _annotations.coco.json
    ...
```

As classes são **detectadas automaticamente** a partir de `train/_annotations.coco.json` no momento da importação. As categorias são ordenadas por `id` do COCO e mapeadas para índices contíguos começando em 0. Não é necessário editar nenhuma lista de classes manualmente.

Ferramentas como Roboflow, CVAT e Label Studio exportam neste formato diretamente.

## Configuração

Abra o arquivo `config.py` e defina a pasta do seu dataset:

```python
DATA_ROOT = Path("./SUA_PASTA_DE_DATASET")
```

Essa é a única alteração necessária. Todo o restante — nomes de classes, número de classes, mapeamento de IDs de categoria — é derivado automaticamente do JSON do COCO.

Configurações opcionais que você pode querer ajustar:

| Configuração | Padrão | Descrição |
|---|---|---|
| `INPUT_CHANNELS` | `3` | `3` para RGB, `1` para escala de cinza |
| `BATCH_SIZE` | `32` | Reduza se ficar sem memória GPU |
| `EPOCHS_FP` | `80` | Épocas de pré-treinamento FP32 |
| `EPOCHS_QAT` | `15` | Épocas de ajuste fino QAT |
| `DEVICE` | `"cuda"` | `"cpu"` se não tiver GPU |
| `CONF_THRESHOLD` | `0.30` | Limiar de confiança das detecções |
| `NMS_IOU_THRESHOLD` | `0.5` | Limiar de IoU para NMS |

## Treinamento

Execute o pipeline completo de dois estágios (FP32 → QAT):

```bash
python train.py
```

**Opções:**

```bash
# Apenas pré-treinamento FP32 (sem QAT)
python train.py --skip-qat

# Pular estágio FP32 e ir direto para QAT a partir de um checkpoint existente
python train.py --resume-fp runs/checkpoints/fp_best.pt
```

Os checkpoints são salvos em `runs/checkpoints/`:
- `fp_best.pt` — melhor modelo FP32 (pela perda de validação)
- `fp_epoch_NNN.pt` — checkpoint após cada época FP32
- `qat_best.pt` — melhor modelo QAT
- `qat_epoch_NNN.pt` — checkpoint após cada época QAT

## Exportação para ncnn

Após o treinamento, exporte o modelo para o formato ncnn:

```bash
python export_pnnx.py
```

Isso produz em `runs/export/`:
- `detector_fp32.pt` + `detector_fp32.ncnn.param` + `detector_fp32.ncnn.bin` — modelo FP32
- `detector_qat.pt` + `detector_qat.ncnn.param` + `detector_qat.ncnn.bin` — modelo QAT (melhor qualidade)
- `classes.json` — nomes das classes e metadados do modelo (usado pelos scripts de inferência)

**Opções:**

```bash
python export_pnnx.py --skip-qat           # somente FP32
python export_pnnx.py --fp-ckpt caminho/para/fp_best.pt
python export_pnnx.py --qat-ckpt caminho/para/qat_best.pt
```

### Quantização INT8 (opcional, para máximo desempenho em CPU)

Após a exportação PNNX, use as ferramentas de calibração do ncnn para produzir um modelo INT8:

```bash
# 1. Crie uma lista de imagens de calibração (~100 imagens representativas do treino)
find SUA_PASTA_DE_DATASET/train -name "*.jpg" | shuf | head -100 > lista_calibracao.txt

# 2. Gere a tabela de calibração
ncnn2table runs/export/detector_qat.ncnn.param \
           runs/export/detector_qat.ncnn.bin \
           lista_calibracao.txt runs/export/detector.table \
           mean=[0,0,0] norm=[0.003922,0.003922,0.003922] \
           shape=[320,320,3] pixel=RGB thread=4 method=kl

# 3. Quantize para INT8
ncnn2int8 runs/export/detector_qat.ncnn.param \
          runs/export/detector_qat.ncnn.bin \
          runs/export/detector_int8.param \
          runs/export/detector_int8.bin \
          runs/export/detector.table
```

## Inferência

### Diagnóstico PyTorch (verificar se o treinamento funcionou)

Testa o modelo PyTorch original diretamente — sem ncnn, sem quantização. Use isso primeiro para confirmar que o modelo aprendeu corretamente antes de passar pela cadeia de exportação.

```bash
python diagnose.py --image caminho/para/imagem.jpg
python diagnose.py --image caminho/para/imagem.jpg --ckpt runs/checkpoints/fp_best.pt --no-qat
python diagnose.py --image caminho/para/imagem.jpg --ckpt runs/checkpoints/qat_best.pt
```

Se as detecções parecerem corretas aqui mas não após a exportação, o problema está na cadeia de implantação. Se parecerem erradas aqui, corrija o treinamento primeiro.

### Inferência ncnn (teste standalone)

Testa o modelo ncnn exportado em diversas fontes de entrada:

```bash
# Imagem única
python test_model.py --image caminho/para/imagem.jpg --show

# Pasta de imagens
python test_model.py --dir caminho/para/pasta --save saida/

# Arquivo de vídeo
python test_model.py --video caminho/para/video.mp4 --show --save saida/

# Stream RTSP
python test_model.py --rtsp rtsp://usuario:senha@ip/stream --show

# Webcam
python test_model.py --webcam --show
```

**Opções:**

```bash
--param   Caminho para o arquivo .ncnn.param (padrão: runs/export/detector_qat.ncnn.param)
--bin     Caminho para o arquivo .ncnn.bin   (padrão: runs/export/detector_qat.ncnn.bin)
--conf    Limiar de confiança (padrão: 0.30)
--iou     Limiar de IoU para NMS (padrão: 0.5)
--threads Número de threads de CPU (padrão: 4)
--show    Abre uma janela de visualização
--save    Salva a saída anotada nesta pasta
```

Os nomes das classes são carregados automaticamente de `classes.json` na mesma pasta do arquivo `.param`.

### Motor de produção (com threads)

`ncnn_engine.py` fornece um pool de workers thread-safe para inferência concorrente em aplicações multi-thread. Expõe `_frcnn_infer(frame)`, que envia um frame e retorna as detecções:

```python
from ncnn_engine import _frcnn_infer

# frame: array numpy BGR (qualquer resolução)
deteccoes = _frcnn_infer(frame)
# Retorna: [{'bbox': [x1, y1, x2, y2], 'score': float, 'cls_name': str}, ...]
```

Sobrescreva os caminhos do modelo via variáveis de ambiente:

```bash
export NCNN_PARAM_PATH=/caminho/para/detector_int8.param
export NCNN_BIN_PATH=/caminho/para/detector_int8.bin
export NCNN_CONF_THRESHOLD=0.35
export NCNN_NMS_IOU=0.5
```

## Estrutura do Projeto

```
config.py          — Configuração central (defina DATA_ROOT aqui)
model.py           — Detector, Backbone, DetectionHead
dataset.py         — Carregador CocoDataset + augmentações
loss.py            — Focal loss, GIoU, objectness (estilo FCOS)
train.py           — Treinamento em dois estágios: FP32 + QAT
export_pnnx.py     — Exportação para ncnn via PNNX + gera classes.json
diagnose.py        — Diagnóstico do modelo PyTorch (sem ncnn)
test_model.py      — Inferência ncnn standalone (imagem/vídeo/RTSP/webcam)
ncnn_engine.py     — Motor de inferência em produção com threads
requirements.txt   — Dependências Python
runs/
  checkpoints/     — Checkpoints salvos do modelo
  export/          — Arquivos do modelo ncnn exportado + classes.json
  logs/            — Logs de treinamento
```
