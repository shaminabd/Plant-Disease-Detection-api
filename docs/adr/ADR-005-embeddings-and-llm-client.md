# ADR-005: Multilingual E5 embeddings, class filter first, any OpenAI-compatible LLM
Status: accepted for the midterm; embedding model to be repeated with a larger question set
Context: questions come in Kazakh, Russian and English, sources are in English (FR-13, FR-35); the LLM provider is not chosen and may be unavailable (FR-22, NFR-17); the demo runs on a CPU.
Decision: passages are first filtered by the diagnosed class and only then ranked by embedding similarity. Embeddings: `intfloat/multilingual-e5-small`, set by `EMBEDDING_MODEL`. The LLM is called over plain HTTP at any `/chat/completions` address from `.env`; without it the lookup table answers.
Evidence: hit rate WITHOUT the class filter, 24 questions per language, 193 passages about 63 diseases, `docs/retrieval-results.json`:

| Model | en hit@1 / hit@3 | ru | kk | CPU ms per question |
|---|---|---|---|---|
| intfloat/multilingual-e5-small | 92% / 100% | 4% / 25% | 8% / 25% | 5 |
| intfloat/multilingual-e5-base | 75% / 100% | 42% / 46% | 8% / 13% | 17 |
| BAAI/bge-m3 | 83% / 100% | 63% / 67% | 17% / 33% | 54 |

With the first knowledge base (47 passages about 15 diseases, 12 questions) e5-small reached hit@1 of 33% in Russian and Kazakh. With four times more diseases it fell sharply, because many passages now look alike. bge-m3 is now clearly the best in Russian and Kazakh, but it is about ten times slower and much larger. In English all three find the right disease in the first three passages. With 24 questions small differences are not proof.

With the filter a passage of another disease cannot be returned, so the weak Kazakh result affects only the order of passages inside one class. For free-text questions e5-small would not be good enough: then bge-m3 must be tried first (set `EMBEDDING_MODEL` and run the indexer again).
Alternatives: search without a filter (fails in Kazakh and Russian, see the table); translate the question first (one more model and one more source of errors); a provider SDK (ties the code to one provider).
Consequences: 24 questions are few, one question is 4 percentage points; every LLM item is checked by rules (reference, numbers, active ingredients, language), but faithfulness still needs human review (M9).
