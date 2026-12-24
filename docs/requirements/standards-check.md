# Standards check

Selected clauses are used as guidance; no conformity is claimed.

| Guidance | How it is applied | Gap found / action |
|---|---|---|
| ISO/IEC/IEEE 29148:2018 [1]: well-formed requirements (unambiguous, singular, verifiable, traceable) | Unique ID, one acceptance criterion, verification method (test, inspection, demo, analysis), source for each | Some are not singular (e.g. FR-02, FR-18): split at next SRS revision. Model quality has no target until fine-tuning |
| 29148: requirements management | Priorities, backlog, traceability matrix | No change log yet: use Git history of the SRS |
| ISO/IEC/IEEE 42010:2022 [2]: stakeholders, concerns, views, decisions with rationale | Users: speed, trust, privacy (context, use case views). Developers: ownership, testing (component, sequence). Operator: CPU deployment (deployment view). Data: ER view. ADR-001–004 | Views checked against requirement IDs by hand; no formal correspondence rules |
| RK Law No. 94-V on personal data (21.05.2013, amended 2026) [3] | Minimum data, hashed passwords, private photos, deletion (NFR-06–09, FR-26) | Consent and full account deletion missing: NFR-21 added. Check 2026 amendments |
| RK Law No. 230-VIII on artificial intelligence (in force 18.01.2026) [4] | Disclaimer (FR-17), confidence and heatmap (FR-07, FR-11) | AI output marking: NFR-22 added. Risk level of the system to be assessed |
| RK Law on Languages (1997) [5] | Kazakh and Russian interface and advice (FR-03) | Native-speaker review planned (M10) |
