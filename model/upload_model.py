"""
Sube o adaptador LoRA adestrado a Hugging Face Hub.

O token NUNCA se escribe no código. Léese da variable de entorno HF_TOKEN
(ou da sesión de `huggingface-cli login`). Para configuralo:

  # Opción A — sesión persistente (recomendada):
  huggingface-cli login          # pega o token cando o pida

  # Opción B — variable de entorno temporal:
  #   Linux/macOS:   export HF_TOKEN=hf_xxx
  #   Windows (PS):  $env:HF_TOKEN = "hf_xxx"

Uso:
  python model/upload_model.py --repo-id Guizne/lora_generative_v2 \
      --local-dir model/lora_generative_v2
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", required=True, help="ex. tu-usuario/lora_generative_v2")
    ap.add_argument("--local-dir", default="model/lora_generative_v2",
                    help="Carpeta local co adaptador LoRA (adapter_config.json, etc.).")
    ap.add_argument("--private", action="store_true", help="Crear o repo como privado.")
    args = ap.parse_args()

    from huggingface_hub import HfApi, create_repo

    local_dir = Path(args.local_dir)
    if not local_dir.exists():
        raise FileNotFoundError(f"Non existe a carpeta do modelo: {local_dir.resolve()}")

    # O token tómase de HF_TOKEN ou da sesión de huggingface-cli login.
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    create_repo(args.repo_id, repo_type="model", private=args.private,
                exist_ok=True, token=token)
    HfApi().upload_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=str(local_dir),
        token=token,
        # Non subir artefactos de adestramento innecesarios para a inferencia.
        # `training_args.bin` é un pickle que HF marca como "unsafe"; o adaptador
        # carga perfectamente sen el (os pesos van en adapter_model.safetensors).
        ignore_patterns=["training_args.bin", "optimizer.pt", "scheduler.pt",
                         "*.pkl", "checkpoint-*"],
    )
    print(f"Subido '{local_dir}' -> https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
