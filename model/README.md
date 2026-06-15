# Modelo

O sistema usa un adaptador **LoRA** (QLoRA, 4-bit) sobre `unsloth/Llama-3.2-3B-Instruct`.
Por peso, o adaptador **non se versiona neste repositorio**: distribúese en Hugging Face Hub
e descárgase automaticamente ao arrancar o servizo.

- Repo do adaptador: `Guizne/lora_generative_v2`

## Configurar o token (unha vez)

O token de Hugging Face **nunca vai no código**. Configúrase na túa máquina:

```bash
huggingface-cli login          # pega o token (opción recomendada, persistente)
# ou, temporal:
#   Linux/macOS:  export HF_TOKEN=hf_xxx
#   Windows (PS): $env:HF_TOKEN = "hf_xxx"
```

## Subir o adaptador adestrado

Tras adestrar (`python training/train_generative.py …`), o adaptador queda en
`model/lora_generative_v2/`. Para subilo:

```bash
python model/upload_model.py --repo-id Guizne/lora_generative_v2 \
    --local-dir model/lora_generative_v2
```

## Cargar o adaptador (inferencia)

O servizo e os scripts de proba aceptan tanto o **repo id** de Hugging Face como unha
**ruta local** no argumento `--generative-model` / `--model-path`. Exemplo manual:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "unsloth/Llama-3.2-3B-Instruct"
adapter = "Guizne/lora_generative_v2"

tok = AutoTokenizer.from_pretrained(adapter)
model = AutoModelForCausalLM.from_pretrained(base, device_map="auto", load_in_4bit=True)
model = PeftModel.from_pretrained(model, adapter)
```
