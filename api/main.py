"""FastAPI application entrypoint.

Run with: `uvicorn api.main:app --reload`

Planned routes: POST /claims (submit + run the graph), GET /claims/{id},
GET /review-queue, POST /review-queue/{id}/resolve.
"""

from __future__ import annotations

# TODO(api chunk): create the FastAPI app and mount the claim routes.
