"""
Prompt e formato de mensaxes compartidos polo adestramento, a inferencia e o servizo.

Mantéñense nun só lugar para garantir que o modelo se adestra e se consulta exactamente
co mesmo `system prompt` e a mesma estrutura de chat.
"""
from __future__ import annotations

SYSTEM_PROMPT = (
    "You are a helpful assistant for the European Union Intellectual Property Office (EUIPO). "
    "When asked a question about EUIPO services, trade marks, designs, or other IP matters, "
    "provide an accurate and concise answer based on official EUIPO information."
)


def build_messages(question: str, answer: str | None = None) -> list[dict]:
    """Constrúe a lista de mensaxes (system/user[/assistant]) para o chat template."""
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": str(question)},
    ]
    if answer is not None:
        msgs.append({"role": "assistant", "content": str(answer)})
    return msgs
