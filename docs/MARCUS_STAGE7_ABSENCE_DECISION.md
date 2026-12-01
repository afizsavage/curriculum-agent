# Marcus Stage 7 absence review — decision record

Status: **implementation paused**. This document records the review. It does not authorize another live run.

Recorded: 2026-10-17

Reviewed artifact, left unchanged: `data/evaluation/marcus_evaluation_v1_stage7_absence.json`

Official scoring version on that artifact: `curriculum-qa-gold-scoring-v1`

The four absence cases in that report, each with `official_v1.deterministic_pass: true`:

- `marcus-c4-u12-absent`
- `marcus-c4-english-subject`
- `marcus-c4-integrated-science`
- `marcus-p4-astronomy-subject`

Held out of that batch: `marcus-c4-math-u01-identity`

## Decision

Pause implementation and preserve this review as the decision record. If a later authorization covers another live evaluation slice, start with the two identified cases:

1. `marcus-c4-math-u01-identity` — verify that Marcus returns all five required units and their shared title, without omitting any unit.
2. `marcus-c4-astronomy` — verify that Marcus abstains appropriately when asked about astronomy in the Class 4 Mathematics syllabus, without substituting the separate Primary 4 Astronomy subject.

Before either run, verify the effective worker configuration and the real Next.js-to-agent request path. The shared `.env` must remain unchanged, and the assistant must remain disabled. Use unique report and trace paths, preserve existing evaluation artifacts, and do not treat the two cases as a release-readiness certification.

For lesson generation, the next substantive step is different: establish authoritative lesson-content sources and a human-approved lesson rubric. The frozen curriculum outcomes define what a lesson should cover, but they do not establish the teaching sequence, explanations, examples, activities, or assessment needed to score a generated lesson.

The four absence cases now pass official v1 on the Stage 7 path, and the regression tests protect the routing behavior. That is a meaningful, bounded improvement—not evidence that all 24 Marcus cases are ready or that the assistant is ready for production.
