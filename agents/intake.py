"""Intake agent — turns a raw submission into a validated `Claim`.

Input: free-text description, photo paths, policy number, optional police report PDF.
Output: a `Claim`, or a list of follow-up questions when required fields are missing.
An incomplete intake stops the graph rather than guessing.
"""

from __future__ import annotations

# TODO(intake chunk): implement run_intake(submission) -> Claim | list[str].
