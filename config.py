"""Runtime configuration loaded from the environment.

Keys and paths come from `.env` (see `.env.example`); nothing secret is hardcoded.
Adjudication thresholds live here too so the routing rule has one source of truth.
"""

from __future__ import annotations

# TODO(config chunk): pydantic-settings Settings model + cached get_settings().
