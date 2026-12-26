# ADR-004: Retrieval-augmented generation with a lookup-table fallback
Status: accepted; implemented for the midterm (`backend/app/recommendation/`), LLM path tested with simulated answers only
Context: every advice item needs a source (FR-14 to FR-18); the LLM may be unavailable (FR-22).
Decision: retrieve passages from pgvector, let the LLM write only from them, keep a lookup table as baseline and fallback.
Alternatives: LLM without retrieval (unverifiable); fine-tuned own model (no data or compute); lookup table only (safe but fixed text).
Consequences: a knowledge base with licences must be built; faithfulness must be reviewed by hand (M9).
