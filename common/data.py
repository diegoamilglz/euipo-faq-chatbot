"""
Carga dos datasets EUIPO_QA e EUIPO_QE.

Os datasets léense en local se existen (`EUIPO_QA/data/*.parquet`, `EUIPO_QE/data/*.parquet`)
e, se non, descárganse automaticamente de Hugging Face (`gssi-uvigo/EUIPO_QA`,
`gssi-uvigo/EUIPO_QE`). Inclúe tamén `fix_mojibake`, usado para corrixir texto UTF-8
gardado como CP1252.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

SPLITS = {
    "train": "data/train-00000-of-00001.parquet",
    "test":  "data/test-00000-of-00001.parquet",
}


def read_parquet_with_fallback(
    local_base: str,
    hf_base: str,
    split: str,
    required: bool = True,
) -> Optional[pd.DataFrame]:
    local_path = Path(local_base) / SPLITS[split]
    if local_path.exists():
        return pd.read_parquet(local_path)
    local_data_dir = local_path.parent
    if local_data_dir.exists():
        matches = sorted(local_data_dir.glob(local_path.stem + "*.parquet"))
        if matches:
            return pd.read_parquet(matches[0])
    try:
        return pd.read_parquet(f"hf://datasets/{hf_base}/" + SPLITS[split])
    except Exception:
        if required:
            raise FileNotFoundError(
                f"Non se puido cargar '{hf_base}' ({split}). "
                f"Coloca o ficheiro local en '{local_path}' ou habilita o acceso a internet."
            ) from None
        return None


def normalize_text(text: str) -> str:
    return " ".join(str(text).strip().lower().split())


def infer_column(columns: list[str], preferred: list[str]) -> Optional[str]:
    lower_to_real = {c.lower(): c for c in columns}
    for name in preferred:
        if name.lower() in lower_to_real:
            return lower_to_real[name.lower()]
    return None


def fix_mojibake(text: str) -> str:
    """Corrixe texto UTF-8 almacenado como CP1252 (â€" -> --, â€™ -> ', etc.)."""
    result = []
    i = 0
    while i < len(text):
        fixed = False
        for length in (3, 2):
            if i + length <= len(text):
                chunk = text[i:i + length]
                try:
                    recovered = chunk.encode("cp1252").decode("utf-8")
                    if len(recovered) == 1:
                        result.append(recovered)
                        i += length
                        fixed = True
                        break
                except (UnicodeDecodeError, UnicodeEncodeError):
                    pass
        if not fixed:
            result.append(text[i])
            i += 1
    return "".join(result)


def load_qa_catalog(
    local_base: str = "EUIPO_QA",
    hf_base: str = "gssi-uvigo/EUIPO_QA",
) -> pd.DataFrame:
    qa_train = read_parquet_with_fallback(local_base, hf_base, "train", required=True).copy()
    qa_test  = read_parquet_with_fallback(local_base, hf_base, "test",  required=True).copy()
    qa_train["split"] = "train"
    qa_test["split"]  = "test"
    qa_full = pd.concat([qa_train, qa_test], ignore_index=True)

    if "question" not in qa_full.columns or "answer" not in qa_full.columns:
        raise KeyError(f"EUIPO_QA debe incluír 'question' e 'answer'. Columnas: {list(qa_full.columns)}")

    qa_full["faq_id"] = qa_full["ID"].astype(str) if "ID" in qa_full.columns else qa_full.index.astype(str)
    qa_full["question_norm"] = qa_full["question"].map(normalize_text)
    return qa_full


def load_qe_pairs(
    local_base: str = "EUIPO_QE",
    hf_base: str = "gssi-uvigo/EUIPO_QE",
    qa_catalog: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    qe_train = read_parquet_with_fallback(local_base, hf_base, "train", required=True).copy()
    qe_test  = read_parquet_with_fallback(local_base, hf_base, "test",  required=True).copy()
    qe_train["split"] = "train"
    qe_test["split"]  = "eval"
    qe_full = pd.concat([qe_train, qe_test], ignore_index=True)

    cols = list(qe_full.columns)
    original_col = infer_column(cols, ["text_oq", "original_question", "question_a", "question1", "q1"])
    query_col    = infer_column(cols, ["text_gq", "text_sq", "similar_question", "question_b", "question2", "q2"])
    label_col    = infer_column(cols, ["equiv", "label", "is_equivalent", "equivalent", "target", "answer"])
    original_id_col = infer_column(cols, ["ID_oq", "original_id", "faq_id", "id_q1", "id_oq"])

    missing = []
    if original_col is None:
        missing.append("pregunta orixinal")
    if query_col is None:
        missing.append("pregunta relacionada")
    if label_col is None:
        missing.append("label")
    if missing:
        raise KeyError(
            "EUIPO_QE non ten as columnas necesarias para estandarizar o dataset: "
            + ", ".join(missing) + f". Columnas dispoñibles: {cols}"
        )

    qe_full[label_col] = pd.to_numeric(qe_full[label_col], errors="coerce").fillna(0).astype(int)
    qe_full = qe_full.rename(columns={
        original_col: "faq_question",
        query_col:    "query",
        label_col:    "label",
    })

    qe_full["faq_question_norm"]   = qe_full["faq_question"].map(normalize_text)
    qe_full["faq_id"]              = None
    qe_full["faq_question_in_qa"]  = False

    if qa_catalog is not None:
        q2id = dict(zip(qa_catalog["question_norm"], qa_catalog["faq_id"]))
        qe_full["faq_id"] = qe_full["faq_question_norm"].map(q2id)
        qe_full["faq_question_in_qa"] = qe_full["faq_id"].notna()
    elif original_id_col is not None:
        qe_full["faq_id"] = qe_full[original_id_col].astype(str)

    return qe_full[
        ["split", "faq_id", "faq_question", "query", "label", "faq_question_in_qa"]
    ].reset_index(drop=True)
