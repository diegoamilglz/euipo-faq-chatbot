"""
Servicio prototipo EUIPO FAQ Chatbot — Pipeline v2.

Diferencia clave respecto a v1:
  El modelo generativo responde directamente a la query del usuario (no a la pregunta FAQ formal).
  El ST retriever se usa para verificacion: recupera las top-k respuestas oficiales para la query
  y compara su similitud coseno con la respuesta generada.
  Si max(coseno) >= verifier_threshold -> generated_ok, si no -> fallback a la respuesta oficial top-1.

Uso:
  python prototype_v2/prototype_service_v2.py
  python prototype_v2/prototype_service_v2.py --top-k 5 --verifier-threshold 0.85

Modo batch (sin servidor HTTP):
  python prototype_v2/prototype_service_v2.py --batch
  python prototype_v2/prototype_service_v2.py --batch --qe-split test --batch-output prototype_v2/batch_v2.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.data import load_qa_catalog, load_qe_pairs
from common.prompt import build_messages

# Adaptador LoRA por defecto. Tras subilo a Hugging Face déixase aquí o repo id
# (ex. "tu-usuario/lora_generative_v2"); tamén admite unha ruta local.
DEFAULT_GENERATIVE_MODEL = "Guizne/lora_generative_v2"

app = FastAPI(title="EUIPO FAQ Prototype v2")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_FRONTEND = Path(__file__).parent / "web"
app.mount("/static", StaticFiles(directory=_FRONTEND), name="static")

@app.get("/")
def index():
    return FileResponse(_FRONTEND / "index.html")


# --- Globals ---
g: dict = {}


# --- Retriever (query → FAQs) ---
def load_retriever(model_path: str, qa_catalog):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_path, device="cpu")
    questions = qa_catalog["question"].astype(str).tolist()
    print(f"  Pre-computando embeddings para {len(questions)} FAQs...")
    faq_q_emb = model.encode(
        questions, normalize_embeddings=True,
        show_progress_bar=True, convert_to_numpy=True,
    )
    return model, faq_q_emb


def retrieve_top_k(query: str, top_k: int) -> list[dict]:
    q_emb  = g["retriever"].encode(query, normalize_embeddings=True, convert_to_numpy=True)
    scores = g["faq_q_embeddings"] @ q_emb
    top_idx = np.argsort(scores)[::-1][:top_k]
    results = []
    for idx in top_idx:
        row = g["qa_catalog"].iloc[int(idx)]
        results.append({
            "faq_id":          str(row["faq_id"]),
            "faq_question":    str(row["question"]),
            "official_answer": str(row["answer"]),
            "retriever_score": float(scores[idx]),
        })
    return results


# --- Generativo (responde al query del usuario directamente) ---
def load_generative(model_path: str, load_in_4bit: bool):
    from unsloth import FastLanguageModel
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=load_in_4bit,
    )
    FastLanguageModel.for_inference(model)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return model, tokenizer, device


def generate_answer(user_query: str, max_new_tokens: int = 512) -> str:
    tokenizer = g["gen_tokenizer"]
    model     = g["gen_model"]
    device    = g["gen_device"]
    input_ids = tokenizer.apply_chat_template(
        build_messages(user_query),
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(outputs[0][len(input_ids[0]):], skip_special_tokens=True).strip()


# --- Verificador (respuesta generada vs top-k respuestas oficiales) ---
def load_verifier(model_path: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_path, device="cpu")


def verify(generated: str, top_k_answers: list[str]) -> tuple[float, int]:
    """Devuelve (max_cosine, indice_del_mejor_match) entre la respuesta generada y las top-k oficiales."""
    gen_emb  = g["verifier"].encode(generated, normalize_embeddings=True, convert_to_numpy=True)
    ans_embs = g["verifier"].encode(top_k_answers, normalize_embeddings=True, convert_to_numpy=True)
    sims     = (ans_embs * gen_emb).sum(axis=1)
    best_idx = int(np.argmax(sims))
    return float(sims[best_idx]), best_idx


# --- Endpoint /ask ---
class AskRequest(BaseModel):
    query: str
    top_k: int = 3
    max_new_tokens: int = 512


@app.post("/ask")
def ask(request: AskRequest):
    top_k              = max(request.top_k, 1)
    retriever_threshold = g.get("retriever_threshold")
    verifier_threshold  = g.get("verifier_threshold")

    # 1. Recuperar top-k FAQs por el query del usuario
    faq_hits = retrieve_top_k(request.query, top_k=max(top_k, 3))
    best     = faq_hits[0]

    if retriever_threshold is not None and best["retriever_score"] < retriever_threshold:
        suggestions = [
            {"faq_id": h["faq_id"], "faq_question": h["faq_question"],
             "retriever_score": round(h["retriever_score"], 4)}
            for h in faq_hits[:3]
        ]
        return {
            "query":            request.query,
            "status":           "no_faq_match",
            "message": (
                "Sorry, this assistant can only answer questions about EUIPO services "
                "and intellectual property (trade marks, designs and related procedures). "
                "Your question seems to be outside this scope; please rephrase it and try again."
            ),
            "suggestions":      suggestions,
            "generated_answer": None,
            "verifier":         None,
            "retriever": {
                "score":     round(best["retriever_score"], 4),
                "threshold": retriever_threshold,
            },
        }

    # 2. Generar respuesta para el query del usuario directamente
    generated = generate_answer(request.query, max_new_tokens=request.max_new_tokens)

    # 3. Verificar: comparar respuesta generada con las top-k respuestas oficiales
    top_k_answers = [h["official_answer"] for h in faq_hits[:top_k]]
    verifier_score, best_match_idx = verify(generated, top_k_answers)

    if verifier_threshold is not None and verifier_score < verifier_threshold:
        suggestions = [
            {"faq_id": h["faq_id"], "faq_question": h["faq_question"],
             "retriever_score": round(h["retriever_score"], 4)}
            for h in faq_hits[:3]
        ]
        return {
            "query":            request.query,
            "status":           "low_confidence",
            "message": (
                "The system is not confident enough about the answer to your query. "
                "These are the most related FAQs found:"
            ),
            "suggestions":      suggestions,
            "generated_answer": generated,
            "verifier": {
                "score":     round(verifier_score, 4),
                "threshold": verifier_threshold,
            },
        }

    return {
        "query":         request.query,
        "status":        "generated_ok",
        "matched_faq": {
            "faq_id":          best["faq_id"],
            "faq_question":    best["faq_question"],
            "official_answer": best["official_answer"],
            "retriever_score": round(best["retriever_score"], 4),
        },
        "generated_answer": generated,
        "final_answer":     generated,
        "verifier": {
            "score":              round(verifier_score, 4),
            "threshold":          verifier_threshold,
            "best_match_faq_idx": best_match_idx,
        },
    }


@app.get("/faqs")
def get_faqs():
    catalog = g.get("qa_catalog")
    if catalog is None:
        return {"faqs": []}
    faqs = []
    for _, row in catalog.iterrows():
        faqs.append({
            "faq_id":   str(row["faq_id"]),
            "question": str(row["question"]),
            "answer":   str(row["answer"]),
            "category": str(row["category"]) if "category" in catalog.columns else "",
        })
    return {"faqs": faqs}


@app.get("/health")
def health():
    return {"status": "ok", "pipeline": "v2"}


# --- Modo batch ---
def run_batch(args) -> None:
    """Itera sobre EUIPO_QE y guarda resultados en CSV sin levantar el servidor HTTP."""
    print("\n── Cargando EUIPO_QE...")
    qe = load_qe_pairs(
        local_base=args.qe_local_base,
        hf_base=args.qe_hf_base,
        qa_catalog=g["qa_catalog"],
    )

    if args.qe_split != "all":
        split_val = "eval" if args.qe_split == "test" else args.qe_split
        qe = qe[qe["split"] == split_val]
    if args.qe_equiv_only:
        qe = qe[qe["label"] == 1]

    records = qe[["query", "faq_question", "label"]].to_dict("records")
    n = len(records)
    print(f"  {n} queries  (split={args.qe_split}, equiv_only={args.qe_equiv_only})")

    output_path = Path(args.batch_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "query", "faq_question_qe", "equiv",
        "status", "faq_id_retrieved", "faq_question_retrieved", "retriever_score",
        "official_answer", "generated_answer", "final_answer",
        "verifier_score", "verifier_threshold",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames, quoting=csv.QUOTE_ALL)
        writer.writeheader()

        for i, rec in enumerate(records, 1):
            query           = rec["query"]
            faq_question_qe = rec["faq_question"]
            equiv           = int(rec["label"])
            print(f"  [{i:>4}/{n}] [equiv={equiv}] {query[:65]}", flush=True)
            try:
                top_k      = args.batch_top_k
                faq_hits   = retrieve_top_k(query, top_k=max(top_k, 3))
                best       = faq_hits[0]
                ret_thresh = g.get("retriever_threshold")
                ver_thresh = g.get("verifier_threshold")

                def _fmt(x: float) -> str:
                    return f"{x:.4f}".replace(".", ",")

                row: dict = {
                    "query":               query,
                    "faq_question_qe":     faq_question_qe,
                    "equiv":               equiv,
                    "faq_id_retrieved":    best["faq_id"],
                    "faq_question_retrieved": best["faq_question"],
                    "retriever_score":     _fmt(best["retriever_score"]),
                    "official_answer":     best["official_answer"],
                    "verifier_threshold":  _fmt(ver_thresh) if ver_thresh is not None else "",
                }

                if ret_thresh is not None and best["retriever_score"] < ret_thresh:
                    row.update({"status": "no_faq_match", "generated_answer": "",
                                "final_answer": "no_faq_match", "verifier_score": ""})
                else:
                    generated = generate_answer(query, max_new_tokens=args.batch_max_new_tokens)
                    top_k_answers = [h["official_answer"] for h in faq_hits[:top_k]]
                    v_score, _ = verify(generated, top_k_answers)
                    if ver_thresh is not None and v_score < ver_thresh:
                        status, final_answer = "low_confidence", ""
                    else:
                        status, final_answer = "generated_ok", generated
                    row.update({"status": status, "generated_answer": generated,
                                "final_answer": final_answer, "verifier_score": _fmt(v_score)})

            except Exception as exc:
                print(f"    ERROR: {exc}")
                row = {k: "ERROR" for k in fieldnames}
                row["query"]           = query
                row["faq_question_qe"] = faq_question_qe
                row["equiv"]           = equiv

            writer.writerow(row)
            csvfile.flush()

    print(f"\nBatch completado -> {output_path.resolve()}  ({n} filas)")


# --- Main ---
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prototipo EUIPO v2: generativo responde al usuario, ST retriever verifica."
    )
    parser.add_argument("--retriever-model",  default="sentence-transformers/multi-qa-mpnet-base-cos-v1")
    parser.add_argument("--generative-model", default=DEFAULT_GENERATIVE_MODEL)
    parser.add_argument("--no-4bit",          action="store_true")
    parser.add_argument("--verifier-model",   default=None,
                        help="Modelo ST para verificacion. Por defecto, el mismo que el retriever.")
    parser.add_argument("--verifier-threshold", type=float, default=0.80,
                        help="Umbral de coseno. Sin el, siempre se sirve la respuesta generada.")
    parser.add_argument("--retriever-threshold", type=float, default=0.55,
                        help="Umbral minimo del retriever (puerta de entrada anti off-topic). "
                             "Por debajo, la consulta se considera fuera de ambito y devuelve "
                             "no_faq_match sin generar. Calibrado en 0.55 (ver memoria).")
    parser.add_argument("--top-k",            type=int, default=3,
                        help="Numero de FAQs a recuperar para la verificacion.")
    parser.add_argument("--qa-local-base",    default="EUIPO_QA")
    parser.add_argument("--qa-hf-base",       default="gssi-uvigo/EUIPO_QA")
    parser.add_argument("--host",             default="127.0.0.1")
    parser.add_argument("--port",             type=int, default=8020)
    # Batch
    parser.add_argument("--batch",            action="store_true")
    parser.add_argument("--batch-output",     default="batch_v2.csv")
    parser.add_argument("--batch-max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-top-k",      type=int, default=3)
    parser.add_argument("--qe-local-base",    default="EUIPO_QE")
    parser.add_argument("--qe-hf-base",       default="gssi-uvigo/EUIPO_QE")
    parser.add_argument("--qe-split",         choices=["train", "test", "all"], default="test")
    parser.add_argument("--qe-equiv-only",    action="store_true")
    args = parser.parse_args()

    print("\n── Cargando catálogo EUIPO_QA...")
    g["qa_catalog"] = load_qa_catalog(local_base=args.qa_local_base, hf_base=args.qa_hf_base)

    print(f"── Cargando retriever '{args.retriever_model}'...")
    g["retriever"], g["faq_q_embeddings"] = load_retriever(args.retriever_model, g["qa_catalog"])

    print(f"── Cargando generativo '{args.generative_model}'...")
    g["gen_model"], g["gen_tokenizer"], g["gen_device"] = load_generative(
        args.generative_model, not args.no_4bit
    )

    verifier_model = args.verifier_model or args.retriever_model
    print(f"── Cargando verificador '{verifier_model}'...")
    g["verifier"] = load_verifier(verifier_model)

    g["retriever_threshold"] = args.retriever_threshold
    g["verifier_threshold"]  = args.verifier_threshold
    g["top_k"]               = args.top_k

    print(f"\n  pipeline         : v2 (generativo responde al usuario)")
    print(f"  top_k            : {g['top_k']}")
    print(f"  retriever_thresh : {g['retriever_threshold']}")
    print(f"  verifier_thresh  : {g['verifier_threshold']}")

    if args.batch:
        run_batch(args)
    else:
        print(f"\nServicio listo en http://{args.host}:{args.port}\n")
        uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
