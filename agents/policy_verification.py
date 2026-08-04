"""Policy verification agent — RAG over the synthetic policy documents.

Retrieves the governing clauses from ChromaDB and decides: is the claim type covered,
what deductible applies, and do any exclusions bite. Every answer must cite the specific
clause id (e.g. `STD-2026 §4.2.3`) it relied on.
"""

from __future__ import annotations

# TODO(policy chunk): implement verify_policy(claim) -> PolicyCheck.
