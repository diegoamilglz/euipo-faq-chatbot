"""
Fine-tuning de LLaMA 3.2 3B (via LoRA + Unsloth) sobre EUIPO_QA + queries de EUIPO_QE
para generar respuestas directamente a partir de la pregunta del usuario.

Los pares positivos de EUIPO_QE (label=1) se suman al set de entrenamiento: cada par
(user_query, faq_question) se convierte en (user_query, official_answer) enlazando
faq_question con el catalogo EUIPO_QA. El modelo aprende asi a responder tanto preguntas
FAQ formales (de QA) como queries de usuario en lenguaje natural (de QE).

Uso (desde la raiz del repositorio):
  # Entrenamiento por epochs con datos QA + QE (configuracion usada en la memoria)
  python training/train_generative.py --num-epochs 2 --add-qe-positives

  # Solo QA
  python training/train_generative.py --num-epochs 2

  # Por steps con evaluacion cada N steps
  python training/train_generative.py --max-steps 200 --evaluation-period 50 --add-qe-positives

  # Reanudar desde checkpoint
  python training/train_generative.py --num-epochs 3 --add-qe-positives \\
      --resume-from-checkpoint model/lora_generative_v2/checkpoint-100
"""

from __future__ import annotations

from unsloth import FastLanguageModel
import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.data import load_qa_catalog, load_qe_pairs, fix_mojibake
from common.prompt import SYSTEM_PROMPT, build_messages

MAX_SEQ_LENGTH = 2048
DTYPE = None
LOAD_IN_4BIT = True


# --- Datos QE ---
def load_qe_positives_as_qa(
    qe_local_base: str,
    qe_hf_base: str,
    qa_catalog,
) -> list[dict]:
    """
    Carga los pares positivos (label=1) del split train de EUIPO_QE y los convierte
    en ejemplos (user_query -> official_answer) enlazando via faq_question con EUIPO_QA.
    Solo se incluyen pares cuya faq_question esta en el catalogo QA.
    """
    qe_pairs = load_qe_pairs(local_base=qe_local_base, hf_base=qe_hf_base, qa_catalog=qa_catalog)
    train_positives = qe_pairs[(qe_pairs["split"] == "train") & (qe_pairs["label"] == 1)]

    faq_q_to_answer = dict(
        zip(qa_catalog["question"].astype(str), qa_catalog["answer"].astype(str))
    )

    result: list[dict] = []
    skipped = 0
    for _, row in train_positives.iterrows():
        answer = faq_q_to_answer.get(str(row["faq_question"]))
        if answer:
            result.append({
                "question": fix_mojibake(str(row["query"])),
                "answer":   fix_mojibake(answer),
            })
        else:
            skipped += 1

    print(f"QE positivas train: {len(train_positives)} total -> {len(result)} con respuesta ({skipped} sin match en QA)")
    return result


# --- Utilidades de resultados ---
def get_next_run_number(results_file: str) -> int:
    if not os.path.exists(results_file):
        return 1
    with open(results_file, "r", encoding="utf-8") as f:
        content = f.read()
    nums = [int(x) for x in re.findall(r"Run\s+(\d+)", content)]
    return (max(nums) + 1) if nums else 1


def compute_mean_losses(log_history: list[dict]) -> tuple[float | None, float | None]:
    train_losses = [e["loss"] for e in log_history if "loss" in e and e.get("step", 0) != 0]
    eval_losses  = [e["eval_loss"] for e in log_history if "eval_loss" in e]
    return (
        float(np.mean(train_losses)) if train_losses else None,
        float(np.mean(eval_losses))  if eval_losses  else None,
    )


def append_run_results(
    results_file: str,
    run_number: int,
    sim_mean: float | None,
    sim_best: float | None,
    train_loss_mean: float | None,
    eval_loss_mean: float | None,
    total_steps: int,
    qe_added: int,
    sep_mean: float | None = None,
    sep_best: float | None = None,
) -> None:
    Path(results_file).parent.mkdir(parents=True, exist_ok=True)
    with open(results_file, "a", encoding="utf-8") as f:
        f.write(f"Run {run_number}\n")
        f.write(f"Total steps: {total_steps}\n")
        f.write(f"QE positivas anadidas al train: {qe_added}\n")
        f.write(f"ST cosine media: {sim_mean:.6f}\n" if sim_mean is not None else "ST cosine media: N/A\n")
        f.write(f"ST cosine mejor: {sim_best:.6f}\n" if sim_best is not None else "ST cosine mejor: N/A\n")
        f.write(f"QE separacion media: {sep_mean:.6f}\n" if sep_mean is not None else "QE separacion media: N/A\n")
        f.write(f"QE separacion mejor: {sep_best:.6f}\n" if sep_best is not None else "QE separacion mejor: N/A\n")
        f.write(f"Train loss media: {train_loss_mean:.6f}\n" if train_loss_mean is not None else "Train loss media: N/A\n")
        f.write(f"Eval loss media: {eval_loss_mean:.6f}\n"   if eval_loss_mean  is not None else "Eval loss media: N/A\n")
        f.write("-" * 40 + "\n")


# --- Callbacks ---
class AnswerSimilarityCallback(TrainerCallback):
    """
    En cada paso de evaluacion:
    1. Genera respuestas del LLM para las preguntas del eval set.
    2. Calcula similitud coseno media contra las respuestas oficiales pre-codificadas (ST en CPU).

    El eval set usa preguntas QA (igual que v1) para poder comparar resultados entre versiones.
    """

    def __init__(
        self,
        eval_questions: list[str],
        official_answers: list[str],
        tokenizer,
        st,  # SentenceTransformer pre-cargado
        max_new_tokens: int,
        sample_size: int = 0,
        seed: int = 3407,
    ):
        self.eval_questions  = eval_questions
        self.official_answers = official_answers
        self.tokenizer       = tokenizer
        self.max_new_tokens  = max_new_tokens
        self.sample_size     = sample_size
        self.seed            = seed
        self.history: list[dict] = []
        self.trainer_ref     = None
        self.st              = st

        print(f"Pre-codificando {len(official_answers)} respuestas oficiales...")
        self.official_emb = self.st.encode(
            [str(a) for a in official_answers],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        try:
            import wandb
            self._wandb = wandb
        except Exception:
            self._wandb = None

    def set_trainer(self, trainer) -> None:
        self.trainer_ref = trainer

    def on_evaluate(self, args, state, control, **kwargs):
        model = kwargs.get("model")
        if model is None:
            return control

        total = len(self.eval_questions)
        if total == 0:
            return control

        if self.sample_size and 0 < self.sample_size < total:
            rng = np.random.default_rng(self.seed + int(state.global_step))
            indices = rng.choice(total, size=self.sample_size, replace=False).tolist()
        else:
            indices = list(range(total))

        model_was_training = model.training
        model.eval()
        device = next(model.parameters()).device

        generated_texts: list[str] = []
        debug_shown = 0
        debug_limit = 2

        for idx in indices:
            input_ids = self.tokenizer.apply_chat_template(
                build_messages(self.eval_questions[idx]),
                add_generation_prompt=True,
                return_tensors="pt",
            ).to(device)

            with torch.no_grad():
                outputs = model.generate(
                    input_ids,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            gen_text = self.tokenizer.decode(
                outputs[0][len(input_ids[0]):],
                skip_special_tokens=True,
            ).strip()
            generated_texts.append(gen_text)

            if debug_shown < debug_limit:
                print(f"\n---- DEBUG [{idx}] (step {state.global_step}) ----")
                print(f"Q:        {self.eval_questions[idx][:120]}")
                print(f"Generado: {gen_text[:200]}")
                print(f"Oficial:  {self.official_answers[idx][:200]}")
                debug_shown += 1

        gen_emb = self.st.encode(
            generated_texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        sims     = (gen_emb * self.official_emb[indices]).sum(axis=1).tolist()
        mean_sim = float(np.mean(sims))

        self.history.append({"step": int(state.global_step), "eval_st_cosine": mean_sim})

        if kwargs.get("metrics") is not None:
            kwargs["metrics"]["eval_st_cosine"] = mean_sim
        if self.trainer_ref is not None:
            self.trainer_ref.log({"eval_st_cosine": mean_sim})
        if self._wandb is not None and getattr(self._wandb, "run", None) is not None:
            self._wandb.log({"eval_st_cosine": mean_sim, "step": state.global_step})

        print(f"eval_st_cosine: {mean_sim:.4f}  (step={state.global_step}, n={len(indices)})")

        if model_was_training:
            model.train()
        return control


class ConsecutiveEvalIncreaseCallback(TrainerCallback):
    def __init__(self, patience: int):
        self.patience = int(patience)
        self.last_loss: float | None = None
        self.consecutive_increases   = 0

    def on_evaluate(self, args, state, control, **kwargs):
        eval_loss = (kwargs.get("metrics") or {}).get("eval_loss")
        if eval_loss is None:
            return control
        if self.last_loss is None:
            self.last_loss = eval_loss
            return control
        if eval_loss > self.last_loss:
            self.consecutive_increases += 1
        else:
            self.consecutive_increases = 0
        self.last_loss = eval_loss
        if self.consecutive_increases >= self.patience:
            print(f"Early stopping: eval_loss sube {self.consecutive_increases} evaluaciones consecutivas.")
            control.should_training_stop = True
            control.should_save = True
        return control


class QESeparationCallback(TrainerCallback):
    """
    En cada paso de evaluacion, mide la separacion entre distribuciones de verifier score:
      eval_qe_separation = mean(cosine_topk_pos) - mean(cosine_topk_true_neg)

    Cuanto mayor la separacion, mas facil es fijar un umbral de verificacion que separe
    queries on-topic (sirve respuesta generada) de queries off-topic (fallback oficial).
    Se usa como criterio para guardar el mejor checkpoint cuando --qe-separation-eval esta activo.
    """

    def __init__(
        self,
        pos_queries: list[str],
        true_neg_queries: list[str],
        all_faq_questions: list[str],
        all_faq_answers: list[str],
        st,  # SentenceTransformer pre-cargado
        tokenizer,
        top_k: int,
        max_new_tokens: int,
        sample_pos: int = 50,
        sample_neg: int = 50,
        seed: int = 3407,
    ):
        self.pos_queries       = pos_queries
        self.true_neg_queries  = true_neg_queries
        self.tokenizer         = tokenizer
        self.top_k          = top_k
        self.max_new_tokens = max_new_tokens
        self.sample_pos     = sample_pos
        self.sample_neg     = sample_neg
        self.seed           = seed
        self.history: list[dict] = []
        self.trainer_ref    = None
        self.st             = st

        print(f"QESeparationCallback: {len(pos_queries)} pos  |  {len(true_neg_queries)} true_neg  |  top_k={top_k}")
        print(f"  Pre-codificando preguntas y respuestas FAQ para separacion QE...")
        self.faq_q_emb = st.encode(
            all_faq_questions, normalize_embeddings=True,
            show_progress_bar=False, convert_to_numpy=True,
        )
        self.faq_a_emb = st.encode(
            all_faq_answers, normalize_embeddings=True,
            show_progress_bar=False, convert_to_numpy=True,
        )

        try:
            import wandb
            self._wandb = wandb
        except Exception:
            self._wandb = None

    def set_trainer(self, trainer) -> None:
        self.trainer_ref = trainer

    def _sample(self, queries: list[str], n: int, step: int) -> list[str]:
        if n and 0 < n < len(queries):
            rng = np.random.default_rng(self.seed + step)
            idx = rng.choice(len(queries), size=n, replace=False).tolist()
            return [queries[i] for i in idx]
        return list(queries)

    def _generate_batch(self, queries: list[str], model, device: str) -> list[str]:
        results = []
        for q in queries:
            input_ids = self.tokenizer.apply_chat_template(
                build_messages(q),
                add_generation_prompt=True,
                return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                outputs = model.generate(
                    input_ids,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            results.append(
                self.tokenizer.decode(
                    outputs[0][len(input_ids[0]):], skip_special_tokens=True
                ).strip()
            )
        return results

    def _topk_max_sims(self, queries: list[str], generated: list[str]) -> list[float]:
        q_embs   = self.st.encode(queries,    normalize_embeddings=True, convert_to_numpy=True)
        gen_embs = self.st.encode(generated,  normalize_embeddings=True, convert_to_numpy=True)
        sims = []
        for q_emb, gen_emb in zip(q_embs, gen_embs):
            ret_scores = (self.faq_q_emb * q_emb).sum(axis=1)
            top_k_idx  = ret_scores.argsort()[::-1][:self.top_k]
            ans_sims   = (self.faq_a_emb[top_k_idx] * gen_emb).sum(axis=1)
            sims.append(float(ans_sims.max()))
        return sims

    def on_evaluate(self, args, state, control, **kwargs):
        model = kwargs.get("model")
        if model is None or not self.pos_queries or not self.true_neg_queries:
            return control

        step       = int(state.global_step)
        pos_sample = self._sample(self.pos_queries,      self.sample_pos, step)
        neg_sample = self._sample(self.true_neg_queries, self.sample_neg, step)

        model_was_training = model.training
        model.eval()
        device = str(next(model.parameters()).device)

        gen_pos  = self._generate_batch(pos_sample, model, device)
        gen_neg  = self._generate_batch(neg_sample, model, device)

        sims_pos = self._topk_max_sims(pos_sample, gen_pos)
        sims_neg = self._topk_max_sims(neg_sample, gen_neg)

        mean_pos   = float(np.mean(sims_pos))
        mean_neg   = float(np.mean(sims_neg))
        separation = mean_pos - mean_neg

        self.history.append({
            "step": step,
            "eval_qe_separation": separation,
            "eval_qe_mean_pos":   mean_pos,
            "eval_qe_mean_neg":   mean_neg,
        })

        if kwargs.get("metrics") is not None:
            kwargs["metrics"]["eval_qe_separation"] = separation
            kwargs["metrics"]["eval_qe_mean_pos"]   = mean_pos
            kwargs["metrics"]["eval_qe_mean_neg"]   = mean_neg
        if self.trainer_ref is not None:
            self.trainer_ref.log({
                "eval_qe_separation": separation,
                "eval_qe_mean_pos":   mean_pos,
                "eval_qe_mean_neg":   mean_neg,
            })
        if self._wandb is not None and getattr(self._wandb, "run", None) is not None:
            self._wandb.log({
                "eval_qe_separation": separation,
                "eval_qe_mean_pos":   mean_pos,
                "eval_qe_mean_neg":   mean_neg,
                "step": step,
            })

        print(f"eval_qe_separation: {separation:.4f}  "
              f"(pos={mean_pos:.4f}  neg={mean_neg:.4f}  "
              f"n_pos={len(pos_sample)}  n_neg={len(neg_sample)}  step={step})")

        if model_was_training:
            model.train()
        return control


# --- Argumentos ---
fourbit_LLaMa_models = [
    "unsloth/llama-3-8b-Instruct-bnb-4bit",
    "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
    "unsloth/Llama-3.2-3B-Instruct-bnb-4bit",
    "unsloth/Llama-3.2-1B-Instruct-bnb-4bit",
]

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entrena LLaMA 3 (unsloth+LoRA) en EUIPO_QA + EUIPO_QE para responder queries de usuario."
    )
    parser.add_argument("--qa-local-base", default="EUIPO_QA")
    parser.add_argument("--qa-hf-base",    default="gssi-uvigo/EUIPO_QA")
    parser.add_argument("--qe-local-base", default="EUIPO_QE")
    parser.add_argument("--qe-hf-base",    default="gssi-uvigo/EUIPO_QE")
    parser.add_argument(
        "--add-qe-positives", action="store_true", default=True,
        help="Suma los pares positivos (label=1) de EUIPO_QE train al set de entrenamiento.",
    )
    parser.add_argument(
        "--model-name", default="unsloth/Llama-3.2-3B-Instruct-bnb-4bit",
        help="Modelo base de Unsloth/HF.",
    )
    parser.add_argument("--output-dir",    default="model/lora_generative_v2")
    parser.add_argument("--results-file",  default="model/resultados.txt")
    parser.add_argument(
        "--st-model", default="sentence-transformers/multi-qa-mpnet-base-cos-v1",
        help="Modelo ST para calcular similitud semantica en cada evaluacion.",
    )
    parser.add_argument("--max-steps",        type=int,   default=None)
    parser.add_argument("--num-epochs",       type=int,   default=None)
    parser.add_argument("--evaluation-period",type=int,   default=None,
                        help="Cada cuantos steps evaluar (solo en modo steps).")
    parser.add_argument("--max-new-tokens",   type=int,   default=512)
    parser.add_argument("--sample-size",      type=int,   default=0,
                        help="Ejemplos de eval a generar por evaluacion (0=todos).")
    parser.add_argument("--early-stop-patience", type=int, default=10)
    parser.add_argument("--lora-r",           type=int,   default=16)
    parser.add_argument("--learning-rate",    type=float, default=5e-4)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--wandb-project",    default="generative_v2_EUIPO")
    parser.add_argument("--no-wandb",         action="store_true")
    # Separacion de distribuciones QE
    parser.add_argument(
        "--qe-separation-eval", action="store_true", default=False,
        help="Activa la metrica eval_qe_separation en cada eval y la usa para seleccionar el mejor modelo.",
    )
    parser.add_argument("--sep-sample-pos",   type=int, default=50,
                        help="Queries positivas QE a samplear por eval (0=todas).")
    parser.add_argument("--sep-sample-neg",   type=int, default=50,
                        help="Queries negativas verdaderas QE a samplear por eval (0=todas).")
    parser.add_argument("--sep-top-k",        type=int, default=3,
                        help="Top-k FAQs a recuperar para la metrica de separacion.")
    parser.add_argument("--sep-max-new-tokens", type=int, default=256,
                        help="Max tokens por generacion en el eval de separacion (mas corto = mas rapido).")
    parser.add_argument("--neg-classification-path",
                        default="model/qe_neg_classification.json",
                        help="JSON de pre-clasificacion de negativos (de --precompute-negatives).")
    parser.add_argument("--displaced-threshold", type=float, default=0.70,
                        help="Umbral ST para clasificar negativos inline si no hay JSON.")
    return parser.parse_args()


# --- Main ---
def main() -> None:
    args = parse_args()

    steps_required = int(args.max_steps) if args.max_steps is not None else 0
    use_steps = steps_required > 0

    if not use_steps:
        steps_required = -1
        epochs_required = int(args.num_epochs) if args.num_epochs is not None else 3
    else:
        epochs_required = 1

    evaluation_period = int(args.evaluation_period) if (use_steps and args.evaluation_period is not None) else (50 if use_steps else None)

    if args.no_wandb:
        os.environ["WANDB_DISABLED"] = "true"
    else:
        os.environ.setdefault("WANDB_PROJECT", args.wandb_project)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_number = get_next_run_number(args.results_file)

    resume_checkpoint = None
    if args.resume_from_checkpoint:
        resume_checkpoint = Path(args.resume_from_checkpoint)
        if not resume_checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint no encontrado: {resume_checkpoint}")
        print(f"Reanudando desde: {resume_checkpoint}")

    # --- Datos ---------------------------------------------------------------
    import pandas as pd

    qa = load_qa_catalog(local_base=args.qa_local_base, hf_base=args.qa_hf_base)
    train_df = qa[qa["split"] == "train"].reset_index(drop=True)
    eval_df  = qa[qa["split"] == "test"].reset_index(drop=True)

    for col in ("question", "answer"):
        train_df[col] = train_df[col].map(fix_mojibake)
        eval_df[col]  = eval_df[col].map(fix_mojibake)

    print(f"QA train: {len(train_df)} | QA eval: {len(eval_df)}")

    qe_added = 0
    if args.add_qe_positives:
        qe_rows = load_qe_positives_as_qa(args.qe_local_base, args.qe_hf_base, qa)
        if qe_rows:
            qe_df    = pd.DataFrame(qe_rows)
            train_df = pd.concat([train_df, qe_df], ignore_index=True)
            qe_added = len(qe_rows)
            print(f"Train total tras anadir QE positivas: {len(train_df)}")

    # --- Modelo --------------------------------------------------------------
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=DTYPE,
        load_in_4bit=LOAD_IN_4BIT,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=args.lora_r,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
        use_rslora=True,
        loftq_config=None,
    )

    def row_to_text(q: str, a: str) -> str:
        return tokenizer.apply_chat_template(
            build_messages(q, a),
            tokenize=False,
            add_generation_prompt=False,
        )

    dataset_train = Dataset.from_dict({
        "text": [row_to_text(str(r["question"]), str(r["answer"])) for _, r in train_df.iterrows()]
    })
    # El eval set usa preguntas QA (igual que v1) para poder comparar metricas entre versiones
    dataset_eval = Dataset.from_dict({
        "text": [row_to_text(str(r["question"]), str(r["answer"])) for _, r in eval_df.iterrows()]
    })

    # --- ST compartido entre callbacks ---------------------------------------
    from sentence_transformers import SentenceTransformer
    print(f"Cargando ST '{args.st_model}' en CPU (compartido entre callbacks)...")
    st_model = SentenceTransformer(args.st_model, device="cpu")

    # --- Callbacks -----------------------------------------------------------
    similarity_callback  = AnswerSimilarityCallback(
        eval_questions=[str(r["question"]) for _, r in eval_df.iterrows()],
        official_answers=[str(r["answer"]) for _, r in eval_df.iterrows()],
        tokenizer=tokenizer,
        st=st_model,
        max_new_tokens=args.max_new_tokens,
        sample_size=args.sample_size,
    )
    early_stop_callback = ConsecutiveEvalIncreaseCallback(args.early_stop_patience)

    # --- Separacion QE (opcional) --------------------------------------------
    separation_callback = None
    if args.qe_separation_eval:
        import json as _json

        qe_all = load_qe_pairs(local_base=args.qe_local_base, hf_base=args.qe_hf_base, qa_catalog=qa)
        qe_test = qe_all[qe_all["split"] == "eval"].reset_index(drop=True)

        pos_queries_sep = qe_test[qe_test["label"] == 1]["query"].astype(str).tolist()

        # Clasificar negativos verdaderos (carga JSON si existe, sino inline con ST)
        neg_df = qe_test[qe_test["label"] == 0].reset_index(drop=True)
        json_path = Path(args.neg_classification_path)
        if json_path.exists():
            entries = _json.loads(json_path.read_text(encoding="utf-8"))
            precomp = {e["query"]: e for e in entries}
            print(f"Clasificacion de negativos cargada desde: {json_path}  ({len(precomp)} entradas)")
        else:
            precomp = {}
            print(f"JSON de negativos no encontrado en {json_path}. Clasificando inline con ST...")

        all_faq_questions_sep = qa["question"].astype(str).tolist()
        all_faq_answers_sep   = qa["answer"].astype(str).tolist()

        if precomp:
            true_neg_queries_sep = [
                str(r["query"]) for _, r in neg_df.iterrows()
                if precomp.get(str(r["query"]), {}).get("neg_type") == "true_negative"
            ]
        else:
            faq_q_emb_sep = st_model.encode(
                all_faq_questions_sep, normalize_embeddings=True,
                show_progress_bar=True, convert_to_numpy=True,
            )
            true_neg_queries_sep = []
            for _, row in neg_df.iterrows():
                query   = str(row["query"])
                q_emb   = st_model.encode(query, normalize_embeddings=True, convert_to_numpy=True)
                scores  = (faq_q_emb_sep * q_emb).sum(axis=1)
                top1_idx   = int(scores.argmax())
                top1_score = float(scores[top1_idx])
                top1_faq   = all_faq_questions_sep[top1_idx]
                listed_faq = str(row["faq_question"])
                is_displaced = (top1_faq != listed_faq and top1_score >= args.displaced_threshold)
                if not is_displaced:
                    true_neg_queries_sep.append(query)

        print(f"Separacion QE: {len(pos_queries_sep)} pos  |  {len(true_neg_queries_sep)} true_neg")
        separation_callback = QESeparationCallback(
            pos_queries=pos_queries_sep,
            true_neg_queries=true_neg_queries_sep,
            all_faq_questions=all_faq_questions_sep,
            all_faq_answers=all_faq_answers_sep,
            st=st_model,
            tokenizer=tokenizer,
            top_k=args.sep_top_k,
            max_new_tokens=args.sep_max_new_tokens,
            sample_pos=args.sep_sample_pos,
            sample_neg=args.sep_sample_neg,
        )

    # --- Trainer -------------------------------------------------------------
    report_to = "none" if os.environ.get("WANDB_DISABLED") == "true" else "wandb"

    active_callbacks = [early_stop_callback, similarity_callback]
    if separation_callback is not None:
        active_callbacks.append(separation_callback)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset_train,
        eval_dataset=dataset_eval,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        packing=False,
        callbacks=active_callbacks,
        args=SFTConfig(
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            warmup_steps=5,
            max_steps=steps_required,
            num_train_epochs=epochs_required if not use_steps else 1,
            learning_rate=args.learning_rate,
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir=str(output_dir),
            report_to=report_to,
            run_name=f"generative_v2_{run_number}",
            logging_dir="logs",
            per_device_eval_batch_size=2,
            do_eval=True,
            eval_strategy="steps" if use_steps else "epoch",
            eval_steps=evaluation_period if use_steps else None,
            save_strategy="steps" if use_steps else "epoch",
            save_steps=evaluation_period if use_steps else None,
            save_total_limit=4,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
        ),
    )

    similarity_callback.set_trainer(trainer)
    if separation_callback is not None:
        separation_callback.set_trainer(trainer)

    trainer.evaluate()
    trainer.train(resume_from_checkpoint=str(resume_checkpoint) if resume_checkpoint else None)

    # --- Resultados ----------------------------------------------------------
    sim_mean = sim_best = None
    if similarity_callback.history:
        vals = [e["eval_st_cosine"] for e in similarity_callback.history if e.get("eval_st_cosine") is not None]
        if vals:
            sim_mean = float(np.mean(vals))
            sim_best = float(np.max(vals))

    sep_mean = sep_best = None
    if separation_callback is not None and separation_callback.history:
        sep_vals = [e["eval_qe_separation"] for e in separation_callback.history if e.get("eval_qe_separation") is not None]
        if sep_vals:
            sep_mean = float(np.mean(sep_vals))
            sep_best = float(np.max(sep_vals))

    train_loss_mean, eval_loss_mean = compute_mean_losses(trainer.state.log_history)
    append_run_results(
        args.results_file, run_number, sim_mean, sim_best,
        train_loss_mean, eval_loss_mean, trainer.state.global_step, qe_added,
        sep_mean=sep_mean, sep_best=sep_best,
    )

    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"Modelo guardado en: {output_dir.resolve()}")
    print(f"Resultados en: {args.results_file}")


if __name__ == "__main__":
    main()
