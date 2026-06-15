# EUIPO FAQ Chatbot

Chatbot de preguntas frecuentes (FAQ) da **EUIPO** (Oficina de Propiedade Intelectual da
Unión Europea). Un modelo xenerativo (LLaMA 3.2 3B axustado con QLoRA) responde directamente
ás consultas do usuario en linguaxe natural, e un **verificador** baseado en *Sentence
Transformers* contrasta a resposta xerada coas respostas oficiais antes de servila.

Este repositorio acompaña a memoria do Traballo Fin de Grao e contén o código do sistema
(interface + adestramento + avaliación). O adaptador LoRA distribúese aparte en Hugging Face
(ver [`model/`](model/)).

## Pipeline

```
consulta do usuario
      │
      ▼
1. Recuperador (ST)  ──►  top-k preguntas FAQ máis próximas
      │
      ├─ score máx < τ_r  ──►  fóra de ámbito: mensaxe xenérica, non se xera (no_faq_match)
      │
      ▼
2. Xerador (LLaMA 3.2 3B + LoRA)  ──►  resposta á consulta
      │
      ▼
3. Verificador (ST)  ──►  max coseno(resposta xerada, top-k respostas oficiais)
      │
      ├─ ≥ τ_v  ──►  serve a resposta xerada (generated_ok)
      └─ < τ_v  ──►  baixa confianza: amosa FAQs relacionadas (low_confidence)
```

## Estrutura

```
common/        Código compartido: carga de datos (data.py) e prompt/chat template (prompt.py)
interface/     Servizo FastAPI (service.py), web estática (web/) e frontend Streamlit (streamlit_app.py)
training/      Adestramento (train_generative.py) e avaliación / calibración do umbral (test_generative.py)
model/         Instrucións e script para subir/descargar o adaptador LoRA de Hugging Face
```

Os datasets `EUIPO_QA` e `EUIPO_QE` cárganse de Hugging Face (`gssi-uvigo/EUIPO_QA`,
`gssi-uvigo/EUIPO_QE`) ou de cartafoles locais `EUIPO_QA/` / `EUIPO_QE/` se existen.

## Instalación

```bash
pip install -r requirements.txt
```

> Nota: `unsloth` e `bitsandbytes` requiren GPU NVIDIA con CUDA para o adestramento
> e a inferencia en 4-bit.

## Uso

**1. Arrancar o servizo** (descarga o adaptador de Hugging Face; ver [`model/README.md`](model/README.md)):

```bash
python interface/service.py --generative-model Guizne/lora_generative_v2 \
    --verifier-threshold 0.80 --retriever-threshold 0.55
```

Os dous limiares teñen valores por defecto (`--verifier-threshold 0.80`,
`--retriever-threshold 0.55`), polo que poden omitirse. O **limiar de entrada** (0,55)
actúa como porta anti off-topic: se a similitude da consulta co catálogo é menor, a
consulta considérase fóra de ámbito e o sistema responde cunha mensaxe xenérica sen
chegar a xerar. Pasa `--retriever-threshold 0` para desactivalo.

**2. Abrir o frontend** (noutra terminal):

```bash
streamlit run interface/streamlit_app.py
```

O servizo tamén expón unha interface web estática en `http://127.0.0.1:8020/`.

## Adestramento e avaliación

```bash
# Adestrar (configuración usada na memoria: QA + positivos de QE)
python training/train_generative.py --num-epochs 2 --add-qe-positives

# Calibrar o umbral do verificador (xera o Excel de calibración)
python training/test_generative.py browse-qe --include-negatives --auto \
    --output threshold_calibration.xlsx

# Buscar o mellor umbral (TP/FN/TN/FP/F1 por limiar)
python training/test_generative.py analyze-threshold \
    --calibration-file threshold_calibration.xlsx
```
