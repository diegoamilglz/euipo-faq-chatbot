"""
Script de prueba de inferencia para el modelo generativo (responde queries de usuario).

Modos:
  browse-qa          -- recorre el eval set de EUIPO_QA (preguntas formales)
  browse-qe          -- recorre el test set de EUIPO_QE con queries de usuario reales;
                        computa cosine similarity 1-a-1 contra la respuesta oficial correcta
                        y top-k max contra las respuestas oficiales recuperadas por el retriever
  ask                -- modo interactivo: escribe queries de usuario y ve la respuesta
  analyze-threshold  -- lee el Excel de calibracion (de browse-qe --include-negatives) y busca
                        el mejor verifier_threshold calculando TP/FP/TN/FN/F1 para cada umbral

Ejemplos (desde la raiz del repositorio):
  # Metrica del verificador: queries de usuario reales, top-k=3, incluyendo negativos
  python training/test_generative.py browse-qe \\
      --include-negatives --auto --output threshold_calibration.xlsx

  # Eval sobre QA
  python training/test_generative.py browse-qa --auto --output resultados_qa.xlsx

  # Modo pregunta libre
  python training/test_generative.py ask

  # Calcular el mejor umbral del verificador a partir del Excel de calibracion
  python training/test_generative.py analyze-threshold \\
      --calibration-file threshold_calibration.xlsx \\
      --output threshold_analysis.xlsx
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.data import load_qa_catalog, load_qe_pairs
from common.prompt import SYSTEM_PROMPT, build_messages

# Adaptador LoRA por defecto (repo de Hugging Face ou ruta local).
DEFAULT_GENERATIVE_MODEL = "Guizne/lora_generative_v2"

DIVIDER = "-" * 72


# --- Modelo ---
def load_model(model_path: str, load_in_4bit: bool, max_seq_length: int = 2048):
    from unsloth import FastLanguageModel
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=load_in_4bit,
    )
    FastLanguageModel.for_inference(model)
    return model, tokenizer


def generate(model, tokenizer, question: str, max_new_tokens: int, device: str) -> str:
    import torch
    input_ids = tokenizer.apply_chat_template(
        build_messages(question),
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


# --- ST ---
def load_st(st_model_name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(st_model_name, device="cpu")


def cosine_sim_pair(st, text_a: str, text_b: str) -> float:
    emb_a = st.encode(text_a, normalize_embeddings=True)
    emb_b = st.encode(text_b, normalize_embeddings=True)
    return float(emb_a @ emb_b)


# --- Pre-clasificacion de negativos (ST sola, sin generativo) ---
def precompute_negative_classifications(args) -> None:
    """
    Clasifica los negativos del QE test usando solo el ST retriever (sin cargar el generativo).
    Guarda un JSON con la clasificacion: 'displaced' (query coincide con otra FAQ) o 'true_negative'.
    Util para inspeccionar antes de lanzar el run completo con --include-negatives.
    """
    import json
    import numpy as np

    print(f"Cargando catalogo EUIPO_QA...")
    qa = load_qa_catalog(local_base=args.qa_local_base, hf_base=args.qa_hf_base)
    qe = load_qe_pairs(local_base=args.qe_local_base, hf_base=args.qe_hf_base, qa_catalog=qa)

    neg_df = qe[(qe["split"] == "eval") & (qe["label"] == 0)].reset_index(drop=True)
    print(f"Negativos QE test: {len(neg_df)}")

    print(f"Cargando ST '{args.st_model}'...")
    st = load_st(args.st_model)

    all_faq_questions = qa["question"].astype(str).tolist()
    print(f"Pre-codificando {len(all_faq_questions)} preguntas FAQ...")
    faq_q_emb = st.encode(
        all_faq_questions, normalize_embeddings=True,
        show_progress_bar=True, convert_to_numpy=True,
    )

    results = []
    for _, row in neg_df.iterrows():
        query      = str(row["query"])
        listed_faq = str(row["faq_question"])
        q_emb      = st.encode(query, normalize_embeddings=True, convert_to_numpy=True)
        scores     = (faq_q_emb * q_emb).sum(axis=1)
        top1_idx   = int(scores.argmax())
        top1_faq   = all_faq_questions[top1_idx]
        top1_score = float(scores[top1_idx])
        is_displaced = (top1_faq != listed_faq) and (top1_score >= args.displaced_threshold)
        results.append({
            "query":       query,
            "listed_faq":  listed_faq,
            "top1_faq":    top1_faq,
            "top1_score":  round(top1_score, 4),
            "neg_type":    "displaced" if is_displaced else "true_negative",
        })

    output_path = Path(args.neg_classification_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    n_displaced  = sum(1 for r in results if r["neg_type"] == "displaced")
    n_true_neg   = len(results) - n_displaced
    print(f"\nGuardado en: {output_path.resolve()}")
    print(f"  Desplazados (umbral={args.displaced_threshold}): {n_displaced}/{len(results)}")
    print(f"  Negativos verdaderos:                           {n_true_neg}/{len(results)}")


# --- Helpers ---
def wait_for_key() -> bool:
    try:
        return input("→ Enter para siguiente, 'q' para salir: ").strip().lower() != "q"
    except (EOFError, KeyboardInterrupt):
        return False


def save_output(output_path: Path, records: list[dict]) -> None:
    import pandas as pd
    df = pd.DataFrame(records)
    if output_path.suffix.lower() in (".xlsx", ".xls"):
        df.to_excel(output_path, index=False, engine="openpyxl")
    else:
        df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Guardado en: {output_path.resolve()}")


# --- Modo browse-qa ---
def mode_browse_qa(
    model, tokenizer, device: str, max_new_tokens: int, st,
    shuffle: bool, auto: bool, output_path: Path | None,
    compare_model=None, compare_tokenizer=None,
    label_a: str = "model", label_b: str = "compare",
    qa_local_base: str = "EUIPO_QA", qa_hf_base: str = "gssi-uvigo/EUIPO_QA",
) -> None:
    import numpy as np

    qa = load_qa_catalog(local_base=qa_local_base, hf_base=qa_hf_base)
    rows = qa[qa["split"] == "test"].reset_index(drop=True).to_dict("records")

    if shuffle:
        import random
        random.shuffle(rows)

    comparing = compare_model is not None
    sims_a: list[float] = []
    sims_b: list[float] = []
    records: list[dict] = []
    print(f"\nEval set EUIPO_QA: {len(rows)} ejemplos. 'q' para salir.\n")

    for i, row in enumerate(rows):
        question = str(row["question"])
        official = str(row["answer"])

        print(f"Generando [{i+1}/{len(rows)}]..." + (" (ambos modelos)" if comparing else ""))
        gen_a = generate(model, tokenizer, question, max_new_tokens, device)
        gen_b = generate(compare_model, compare_tokenizer, question, max_new_tokens, device) if comparing else None

        sim_a = sim_b = None
        if st is not None:
            sim_a = cosine_sim_pair(st, gen_a, official)
            sims_a.append(sim_a)
            if gen_b is not None:
                sim_b = cosine_sim_pair(st, gen_b, official)
                sims_b.append(sim_b)

        print(DIVIDER)
        print(f"[{i+1}]\nPREGUNTA:\n{question[:300]}")
        if comparing:
            print(f"\n[{label_a}] GENERADA:\n{gen_a[:500]}")
            if sim_a is not None:
                print(f"  coseno: {sim_a:.4f}")
            print(f"\n[{label_b}] GENERADA:\n{gen_b[:500]}")
            if sim_b is not None:
                print(f"  coseno: {sim_b:.4f}")
        else:
            print(f"\nRESPUESTA GENERADA:\n{gen_a[:600]}")
            if sim_a is not None:
                print(f"\nSimilitud ST coseno: {sim_a:.4f}")
        print(f"\nOFICIAL:\n{official[:500]}\n")

        records.append({
            "idx": i + 1, "question": question, "official": official,
            "generated": gen_a, "cosine_sim": sim_a,
            "generated_a": gen_a, "cosine_a": sim_a,
            "generated_b": gen_b, "cosine_b": sim_b,
        })

        if not auto and not wait_for_key():
            break

    if sims_a:
        print(f"\nSimilitud media [{label_a}]: {float(np.mean(sims_a)):.4f}")
    if sims_b:
        print(f"Similitud media [{label_b}]: {float(np.mean(sims_b)):.4f}")

    if output_path and records:
        save_output(output_path, records)


# --- Modo browse-qe ---
def mode_browse_qe(
    model, tokenizer, device: str, max_new_tokens: int, st,
    top_k: int, shuffle: bool, auto: bool, output_path: Path | None,
    include_negatives: bool = False,
    displaced_threshold: float = 0.70,
    neg_classification_path: str | None = None,
    qa_local_base: str = "EUIPO_QA", qa_hf_base: str = "gssi-uvigo/EUIPO_QA",
    qe_local_base: str = "EUIPO_QE", qe_hf_base: str = "gssi-uvigo/EUIPO_QE",
) -> None:
    import numpy as np

    qa = load_qa_catalog(local_base=qa_local_base, hf_base=qa_hf_base)
    qe = load_qe_pairs(local_base=qe_local_base, hf_base=qe_hf_base, qa_catalog=qa)

    test_df = qe[qe["split"] == "eval"].copy()
    if not include_negatives:
        test_df = test_df[test_df["label"] == 1]

    faq_q_to_answer = dict(zip(qa["question"].astype(str), qa["answer"].astype(str)))

    rows = []
    for _, row in test_df.iterrows():
        label  = int(row["label"])
        answer = faq_q_to_answer.get(str(row["faq_question"]))
        if label == 1 and not answer:
            continue
        rows.append({
            "query":           str(row["query"]),
            "faq_question":    str(row["faq_question"]),
            "official_answer": answer or "",
            "label":           label,
            "neg_type":        "positive" if label == 1 else "pendiente",
        })

    n_pos = sum(1 for r in rows if r["label"] == 1)
    n_neg = sum(1 for r in rows if r["label"] == 0)
    print(f"QE test cargado: {n_pos} positivos, {n_neg} negativos")

    # Indice FAQ para retrieval (necesario también para pre-clasificar)
    all_faq_questions = qa["question"].astype(str).tolist()
    all_faq_answers   = qa["answer"].astype(str).tolist()
    print(f"Pre-codificando {len(all_faq_questions)} preguntas FAQ para retrieval (ST en CPU)...")
    faq_q_emb = st.encode(
        all_faq_questions, normalize_embeddings=True,
        show_progress_bar=True, convert_to_numpy=True,
    )

    # Pre-clasificar negativos (carga JSON si existe, sino calcula con ST)
    if include_negatives and n_neg > 0:
        precomp = {}
        json_path = Path(neg_classification_path) if neg_classification_path else None
        if json_path and json_path.exists():
            import json as _json
            entries = _json.loads(json_path.read_text(encoding="utf-8"))
            precomp = {e["query"]: e for e in entries}
            print(f"Clasificacion de negativos cargada desde: {json_path}  ({len(precomp)} entradas)")

        n_displaced = 0
        for row in rows:
            if row["label"] != 0:
                continue
            if row["query"] in precomp:
                entry = precomp[row["query"]]
                row["neg_type"]   = entry["neg_type"]
                row["disp_faq"]   = entry["top1_faq"] if entry["neg_type"] == "displaced" else ""
                row["disp_score"] = entry["top1_score"]
            else:
                # Calcular inline si no está en el JSON
                q_emb      = st.encode(row["query"], normalize_embeddings=True, convert_to_numpy=True)
                scores     = (faq_q_emb * q_emb).sum(axis=1)
                top1_idx   = int(scores.argmax())
                top1_faq   = all_faq_questions[top1_idx]
                top1_score = float(scores[top1_idx])
                is_displaced = (top1_faq != row["faq_question"] and top1_score >= displaced_threshold)
                row["neg_type"]   = "displaced" if is_displaced else "true_negative"
                row["disp_faq"]   = top1_faq if is_displaced else ""
                row["disp_score"] = top1_score
            if row["neg_type"] == "displaced":
                n_displaced += 1

        n_true_neg = n_neg - n_displaced
        print(f"  Desplazados (matches otra FAQ): {n_displaced}")
        print(f"  Negativos verdaderos (sin buena FAQ): {n_true_neg}")

    if shuffle:
        import random
        random.shuffle(rows)

    sims_topk_pos:       list[float] = []
    sims_topk_displaced: list[float] = []
    sims_topk_true_neg:  list[float] = []
    sims_1to1_pos:       list[float] = []
    correct_in_topk:     list[bool]  = []
    records: list[dict] = []

    label_mode = "pos+neg" if include_negatives else "solo positivos"
    print(f"\nQE test: {len(rows)} queries  |  top_k={top_k}  |  {label_mode}  |  'q' para salir.\n")

    for i, row in enumerate(rows):
        query           = row["query"]
        faq_question    = row["faq_question"]
        official_answer = row["official_answer"]
        label           = row["label"]
        neg_type        = row["neg_type"]
        is_pos          = label == 1

        tag = "POS" if is_pos else ("DISP" if neg_type == "displaced" else "NEG")
        print(f"Generando [{i+1}/{len(rows)}] [{tag}]...")
        generated = generate(model, tokenizer, query, max_new_tokens, device)

        # 1-a-1 solo para positivos
        sim_1to1 = None
        if is_pos and official_answer:
            sim_1to1 = cosine_sim_pair(st, generated, official_answer)
            sims_1to1_pos.append(sim_1to1)

        # Top-k retrieval
        q_emb            = st.encode(query, normalize_embeddings=True, convert_to_numpy=True)
        ret_scores       = (faq_q_emb * q_emb).sum(axis=1)
        top_k_idx        = ret_scores.argsort()[::-1][:top_k].tolist()
        top_k_faqs       = [all_faq_questions[j] for j in top_k_idx]
        top_k_answers    = [all_faq_answers[j]   for j in top_k_idx]
        top_k_ret_scores = [float(ret_scores[j]) for j in top_k_idx]

        gen_emb       = st.encode(generated, normalize_embeddings=True, convert_to_numpy=True)
        topk_ans_emb  = st.encode(top_k_answers, normalize_embeddings=True, convert_to_numpy=True)
        topk_ans_sims = (topk_ans_emb * gen_emb).sum(axis=1).tolist()
        sim_topk_max  = float(max(topk_ans_sims))

        if is_pos:
            sims_topk_pos.append(sim_topk_max)
            in_topk      = faq_question in top_k_faqs
            correct_rank = top_k_faqs.index(faq_question) + 1 if in_topk else None
            correct_in_topk.append(in_topk)
        elif neg_type == "displaced":
            sims_topk_displaced.append(sim_topk_max)
            in_topk = correct_rank = None
        else:
            sims_topk_true_neg.append(sim_topk_max)
            in_topk = correct_rank = None

        print(DIVIDER)
        lbl_str = "✓ POSITIVO" if is_pos else ("~ DESPLAZADO" if neg_type == "displaced" else "✗ NEG. VERDADERO")
        print(f"[{i+1}] {lbl_str}")
        print(f"\nQUERY DE USUARIO:\n{query[:400]}")
        print(f"\nRESPUESTA GENERADA:\n{generated[:600]}")
        if is_pos:
            print(f"\nFAQ CORRECTA: {faq_question[:200]}")
            print(f"RESPUESTA OFICIAL:\n{official_answer[:400]}")
        else:
            print(f"\nFAQ LISTADA (incorrecta en QE): {faq_question[:200]}")
            if neg_type == "displaced":
                print(f"FAQ que SI recupera el retriever: {row.get('disp_faq', '')[:200]}  (score={row.get('disp_score', 0):.4f})")
        if sim_1to1 is not None:
            print(f"\nCoseno 1-a-1 (generada vs oficial correcta): {sim_1to1:.4f}")
        print(f"Top-{top_k} FAQs recuperadas:")
        for rank, (fq, rs, ans_s) in enumerate(zip(top_k_faqs, top_k_ret_scores, topk_ans_sims), 1):
            marker = "  ← CORRECTA" if (is_pos and fq == faq_question) else ""
            print(f"  [{rank}] retrieval={rs:.4f}  answer_sim={ans_s:.4f}  {fq[:100]}{marker}")
        print(f"Coseno top-{top_k} max: {sim_topk_max:.4f}")
        if is_pos and correct_rank:
            print(f"FAQ correcta en posicion {correct_rank} del top-{top_k}")
        elif is_pos:
            print(f"FAQ correcta NO recuperada en el top-{top_k}")
        print()

        records.append({
            "idx":               i + 1,
            "label":             label,
            "neg_type":          neg_type,
            "user_query":        query,
            "faq_question":      faq_question,
            "official_answer":   official_answer[:300],
            "generated_answer":  generated[:300],
            "cosine_1to1":       round(sim_1to1, 4) if sim_1to1 is not None else "",
            "cosine_topk_max":   round(sim_topk_max, 4),
            "correct_faq_in_topk": in_topk if is_pos else "",
            "correct_faq_rank":    correct_rank if is_pos else "",
            "top1_faq":          top_k_faqs[0][:150] if top_k_faqs else "",
            "disp_faq":          row.get("disp_faq", ""),
            "disp_score":        round(row["disp_score"], 4) if row.get("disp_score") is not None else "",
        })

        if not auto and not wait_for_key():
            break

    print(f"\n=== RESUMEN ===")
    if sims_1to1_pos:
        print(f"\nPOSITIVOS ({len(sims_1to1_pos)}) — coseno 1-a-1 (generada vs oficial correcta):")
        print(f"  media={np.mean(sims_1to1_pos):.4f}  min={np.min(sims_1to1_pos):.4f}"
              f"  p10={np.percentile(sims_1to1_pos, 10):.4f}  p25={np.percentile(sims_1to1_pos, 25):.4f}")
    if sims_topk_pos:
        hits = sum(correct_in_topk)
        print(f"\nPOSITIVOS ({len(sims_topk_pos)}) — coseno top-{top_k} max (metrica del profesor):")
        print(f"  media={np.mean(sims_topk_pos):.4f}  min={np.min(sims_topk_pos):.4f}"
              f"  p10={np.percentile(sims_topk_pos, 10):.4f}  p25={np.percentile(sims_topk_pos, 25):.4f}")
        print(f"  FAQ correcta en top-{top_k}: {hits}/{len(sims_topk_pos)} ({100*hits/len(sims_topk_pos):.1f}%)")
    if sims_topk_displaced:
        print(f"\nNEGATIVOS DESPLAZADOS ({len(sims_topk_displaced)}) — matches otra FAQ, coseno top-{top_k} max:")
        print(f"  media={np.mean(sims_topk_displaced):.4f}  min={np.min(sims_topk_displaced):.4f}"
              f"  p10={np.percentile(sims_topk_displaced, 10):.4f}")
        print(f"  (Estos no son negativos reales — el query SÍ corresponde a otra FAQ)")
    if sims_topk_true_neg:
        print(f"\nNEGATIVOS VERDADEROS ({len(sims_topk_true_neg)}) — sin buena FAQ, coseno top-{top_k} max:")
        print(f"  media={np.mean(sims_topk_true_neg):.4f}  max={np.max(sims_topk_true_neg):.4f}"
              f"  p75={np.percentile(sims_topk_true_neg, 75):.4f}  p90={np.percentile(sims_topk_true_neg, 90):.4f}")
    if sims_topk_pos and sims_topk_true_neg:
        sep_low  = np.percentile(sims_topk_pos, 10)
        sep_high = np.percentile(sims_topk_true_neg, 90)
        if sep_low > sep_high:
            print(f"\n  → Separacion clara. Rango sugerido para verifier_threshold: [{sep_high:.4f} – {sep_low:.4f}]")
        else:
            print(f"\n  → Distribuciones solapan. El umbral optimo requiere analizar el CSV.")
    elif sims_topk_pos and not sims_topk_true_neg and sims_topk_displaced:
        print(f"\n  → Todos los negativos son desplazados. No hay negativos verdaderos suficientes para calibrar threshold.")

    if output_path and records:
        save_output(output_path, records)


# --- Modo analyze-threshold ---
def mode_analyze_threshold(calibration_file: str, output_path: Path | None = None) -> None:
    """
    Lee el Excel/CSV generado por browse-qe --include-negatives y calcula, para cada umbral
    candidato, cuantos positivos pasan (TP/FN) y cuantos negativos verdaderos son bloqueados
    (TN/FP). Imprime la tabla y marca el umbral con mejor F1.

    Definicion:
      TP — positivo con cosine_topk_max >= threshold (se sirve la respuesta generada, correcto)
      FN — positivo con cosine_topk_max <  threshold (fallback innecesario)
      TN — negativo verdadero con cosine_topk_max <  threshold (fallback correcto)
      FP — negativo verdadero con cosine_topk_max >= threshold (se sirve respuesta inapropiada)
    Los negativos desplazados se excluyen del analisis.
    """
    import numpy as np
    import pandas as pd

    path = Path(calibration_file)
    if not path.exists():
        raise FileNotFoundError(f"No se encuentra el archivo de calibracion: {path.resolve()}")

    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path, engine="openpyxl")
    else:
        df = pd.read_csv(path, encoding="utf-8")

    required = {"label", "neg_type", "cosine_topk_max"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"El archivo de calibracion no tiene las columnas: {missing}. "
                         "Regeneralo con browse-qe --include-negatives.")

    df["cosine_topk_max"] = pd.to_numeric(df["cosine_topk_max"], errors="coerce")
    df = df.dropna(subset=["cosine_topk_max"])

    pos_scores      = df[df["label"] == 1]["cosine_topk_max"].values.astype(float)
    true_neg_scores = df[df["neg_type"] == "true_negative"]["cosine_topk_max"].values.astype(float)
    n_pos = len(pos_scores)
    n_neg = len(true_neg_scores)
    n_disp = int((df["neg_type"] == "displaced").sum())

    print(f"\nDatos cargados desde: {path.resolve()}")
    print(f"  Positivos:              {n_pos}")
    print(f"  Negativos verdaderos:   {n_neg}  (usados para calibrar)")
    print(f"  Negativos desplazados:  {n_disp}  (excluidos — son queries validas de otras FAQs)")

    if n_pos == 0 or n_neg == 0:
        print("\nNo hay suficientes datos para calibrar. Necesitas positivos Y negativos verdaderos.")
        return

    thresholds = np.round(np.arange(0.50, 1.005, 0.01), 2)
    rows = []
    for t in thresholds:
        tp = int(np.sum(pos_scores      >= t))
        fn = int(np.sum(pos_scores      <  t))
        tn = int(np.sum(true_neg_scores <  t))
        fp = int(np.sum(true_neg_scores >= t))

        precision   = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall      = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1          = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        accuracy    = (tp + tn) / (n_pos + n_neg)
        specificity = tn / n_neg if n_neg > 0 else 0.0

        rows.append({
            "threshold":   float(t),
            "TP": tp, "FN": fn, "TN": tn, "FP": fp,
            "precision":   round(precision,   4),
            "recall":      round(recall,      4),
            "specificity": round(specificity, 4),
            "F1":          round(f1,          4),
            "accuracy":    round(accuracy,    4),
        })

    results_df = pd.DataFrame(rows)
    best_idx   = results_df["F1"].idxmax()
    best       = results_df.iloc[best_idx]

    # Imprimir tabla filtrada: rango interesante (donde recall y specificity cambian)
    mask = (results_df["threshold"] >= 0.70) & (results_df["threshold"] <= 0.98)
    sub  = results_df[mask]
    print(f"\n{'Threshold':>9}  {'TP':>4}  {'FN':>4}  {'TN':>4}  {'FP':>4}  "
          f"{'Precision':>9}  {'Recall':>7}  {'Specif.':>7}  {'F1':>7}  {'Accuracy':>8}")
    print("-" * 80)
    for _, r in sub.iterrows():
        marker = "  ← mejor F1" if r["threshold"] == best["threshold"] else ""
        print(f"  {r['threshold']:>7.2f}  {r['TP']:>4}  {r['FN']:>4}  {r['TN']:>4}  {r['FP']:>4}  "
              f"  {r['precision']:>7.4f}  {r['recall']:>7.4f}  {r['specificity']:>7.4f}  "
              f"{r['F1']:>7.4f}  {r['accuracy']:>8.4f}{marker}")

    print(f"\n{'-'*80}")
    print(f"Mejor F1: threshold={best['threshold']:.2f}  F1={best['F1']:.4f}")
    print(f"  TP={best['TP']}  FN={best['FN']}  TN={best['TN']}  FP={best['FP']}")
    print(f"  Precision={best['precision']:.4f}  Recall={best['recall']:.4f}  "
          f"Specificity={best['specificity']:.4f}  Accuracy={best['accuracy']:.4f}")

    if output_path:
        save_output(output_path, rows)


# --- Modo ask ---
def mode_ask(model, tokenizer, device: str, max_new_tokens: int, st) -> None:
    print(f"\nModo pregunta libre. System prompt: \"{SYSTEM_PROMPT[:80]}...\"\n")
    while True:
        print(DIVIDER)
        query = input("Query de usuario (o 'q'): ").strip()
        if query.lower() == "q" or not query:
            break
        print("Generando...")
        generated = generate(model, tokenizer, query, max_new_tokens, device)
        print(f"\nRESPUESTA GENERADA:\n{generated}\n")
        if st is not None:
            official = input("Respuesta oficial para comparar (Enter para saltar): ").strip()
            if official:
                sim = cosine_sim_pair(st, generated, official)
                print(f"Similitud ST coseno: {sim:.4f}\n")


# --- Main ---
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prueba de inferencia del modelo generativo v2 (responde queries de usuario)."
    )
    parser.add_argument("mode", choices=["browse-qa", "browse-qe", "ask", "analyze-threshold"])
    parser.add_argument("--model-path",      default=DEFAULT_GENERATIVE_MODEL)
    parser.add_argument("--max-new-tokens",  type=int, default=512)
    parser.add_argument("--no-4bit",         action="store_true")
    parser.add_argument("--st-model",        default="sentence-transformers/multi-qa-mpnet-base-cos-v1",
                        help="Modelo ST para retrieval y comparacion de respuestas. 'none' para desactivar.")
    parser.add_argument("--top-k",           type=int, default=3,
                        help="(browse-qe) Numero de FAQs a recuperar para la metrica top-k.")
    parser.add_argument("--include-negatives", action="store_true",
                        help="(browse-qe) Incluye los pares negativos (label=0) del QE test para calibrar el threshold.")
    parser.add_argument("--displaced-threshold", type=float, default=0.70,
                        help="(browse-qe) Score mínimo del retriever para clasificar un negativo como 'desplazado'.")
    parser.add_argument("--precompute-negatives", action="store_true",
                        help="(browse-qe) Clasifica los negativos con ST sola (sin cargar el generativo) y guarda JSON. Util para inspeccionar antes del run completo.")
    parser.add_argument("--neg-classification-path",
                        default="model/qe_neg_classification.json",
                        help="Ruta del JSON de clasificacion de negativos (generado con --precompute-negatives, cargado con --include-negatives).")
    parser.add_argument("--shuffle",         action="store_true")
    parser.add_argument("--auto",            action="store_true")
    parser.add_argument("--output",          default=None, help="Ruta de salida .csv o .xlsx.")
    parser.add_argument("--compare-model",   default=None, help="(browse-qa) Segundo modelo para comparar.")
    parser.add_argument("--model-label",     default=None)
    parser.add_argument("--compare-label",   default=None)
    parser.add_argument("--qa-local-base",   default="EUIPO_QA")
    parser.add_argument("--qa-hf-base",      default="gssi-uvigo/EUIPO_QA")
    parser.add_argument("--qe-local-base",   default="EUIPO_QE")
    parser.add_argument("--qe-hf-base",      default="gssi-uvigo/EUIPO_QE")
    # analyze-threshold
    parser.add_argument("--calibration-file", default=None,
                        help="(analyze-threshold) Ruta al Excel/CSV generado por browse-qe --include-negatives.")
    args = parser.parse_args()

    # analyze-threshold: no necesita cargar ningun modelo
    if args.mode == "analyze-threshold":
        if not args.calibration_file:
            raise ValueError("analyze-threshold requiere --calibration-file.")
        mode_analyze_threshold(args.calibration_file, output_path=Path(args.output) if args.output else None)
        return

    # --precompute-negatives: solo ST, sin cargar el generativo
    if args.precompute_negatives:
        if args.mode != "browse-qe":
            raise ValueError("--precompute-negatives solo tiene sentido con el modo browse-qe.")
        precompute_negative_classifications(args)
        return

    print(f"Cargando modelo desde '{args.model_path}'...")
    model, tokenizer = load_model(args.model_path, load_in_4bit=not args.no_4bit)

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    st = None
    if args.st_model.lower() != "none":
        print(f"Cargando ST '{args.st_model}' en CPU...")
        st = load_st(args.st_model)

    output_path = Path(args.output) if args.output else None

    if args.mode == "browse-qa":
        compare_model = compare_tokenizer = None
        if args.compare_model:
            print(f"Cargando modelo de comparacion desde '{args.compare_model}'...")
            compare_model, compare_tokenizer = load_model(args.compare_model, load_in_4bit=not args.no_4bit)
        label_a = args.model_label or Path(args.model_path).name
        label_b = args.compare_label or (Path(args.compare_model).name if args.compare_model else "compare")
        mode_browse_qa(
            model, tokenizer, device, args.max_new_tokens, st,
            shuffle=args.shuffle, auto=args.auto, output_path=output_path,
            compare_model=compare_model, compare_tokenizer=compare_tokenizer,
            label_a=label_a, label_b=label_b,
            qa_local_base=args.qa_local_base, qa_hf_base=args.qa_hf_base,
        )
    elif args.mode == "browse-qe":
        if st is None:
            raise ValueError("browse-qe requiere un modelo ST. No uses --st-model none.")
        mode_browse_qe(
            model, tokenizer, device, args.max_new_tokens, st,
            top_k=args.top_k, shuffle=args.shuffle, auto=args.auto, output_path=output_path,
            include_negatives=args.include_negatives,
            displaced_threshold=args.displaced_threshold,
            neg_classification_path=args.neg_classification_path,
            qa_local_base=args.qa_local_base, qa_hf_base=args.qa_hf_base,
            qe_local_base=args.qe_local_base, qe_hf_base=args.qe_hf_base,
        )
    elif args.mode == "ask":
        mode_ask(model, tokenizer, device, args.max_new_tokens, st)


if __name__ == "__main__":
    main()
