# ADR-001: One modular FastAPI application
Status: accepted (recorded at pre-defence 1 as D-1; written as an ADR on 23.12.2026)
Context: three developers, about six months, one Docker Compose host, NFR-14, NFR-15.
Decision: one FastAPI application with Diagnosis, Recommendation and Platform modules, joined by OpenAPI contracts.
Alternatives: (a) a microservice per module: independent scaling and failures, but more deployment and test work;
(b) a backend-as-a-service: quick accounts and storage, but the model still needs its own server.
Consequences: simple setup and debugging; a crash or heavy load affects all modules; module boundaries must be kept in code.
