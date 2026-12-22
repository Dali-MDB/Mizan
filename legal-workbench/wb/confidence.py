from __future__ import annotations

from typing import Any

from wb.contracts import EVIDENCE_REQUIRED, Chunk, ExecutorResult, Verdict


def compute_confidence(result: ExecutorResult, evidence: dict[str, Chunk], verdict: Verdict | None,
                       corrections_used: int, judge_ran: bool = True) -> dict[str, Any]:
    claims = result.claims
    evidence_claims = [c for c in claims if c.kind in EVIDENCE_REQUIRED]
    total = len(evidence_claims)
    supported = sum(1 for c in evidence_claims if any(cid in evidence for cid in c.chunk_ids))
    s_sup = (supported / total) if total else (0.0 if result.refused else 1.0)
    cited = [evidence[cid] for cid in result.cited_chunk_ids() if cid in evidence]
    s_ret = 1.0 if cited else 0.0
    if verdict is None:
        s_judge = 0.5 if not judge_ran else 0.0
    elif verdict.decision == "APPROVED":
        s_judge = 1.0 if corrections_used == 0 else 0.8
    else:
        s_judge = 0.0
    # Checklist coverage is already enforced by validation; keep neutral-positive signal.
    s_cov = 0.0 if result.refused and not cited else 1.0
    penalty = min(corrections_used * 0.1, 0.3)
    conf = max(0.0, min(1.0, 0.35 * s_ret + 0.35 * s_sup + 0.2 * s_judge + 0.1 * s_cov - penalty))
    return {
        "confidence": round(conf * 100, 1),
        "s_ret": round(s_ret, 3),
        "s_sup": round(s_sup, 3),
        "s_judge": round(s_judge, 3),
        "s_cov": round(s_cov, 3),
        "penalty": round(penalty, 3),
        "supported_claims": supported,
        "evidence_claims": total,
    }
