# AI use log

AI usage: AI was used to review existing code, identify potential issues, check implementation against requirements, evaluate results, research supporting sources, and suggest improvements. Implementation decisions, code changes, testing, integration, and final verification were carried out and reviewed by the team members.

Key prompts: 
PoC code and tests: "Review the code in ml/poc and tests. List bugs and untested cases, but don't change anything."
Running the experiment: "Check that the experiment can be reproduced from our code. List anything that could change the results."
PA2 report text: "Point out claims in the report that aren't supported by our code or results. Don't rewrite them."
Redrawn diagrams: "Check that the diagrams match the text and the code. List mismatches."
ADRs: "Ask me questions about each ADR, as an instructor would, and assess my answers."
Traceability matrix: "Which requirements have no component or test? List them only."
Effort estimate: "Check the calculations and assumptions in our effort estimate. List weak points."
Sprint plan: "Check the sprint plan for overloaded members and missed dependencies."
Risk register: "Which important risks are missing or have no mitigation? Don't edit the register."

Project review: "Review the entire project folder, including all files. Then compare the implementation with the PA1 and PA2 reports. Identify missing requirements, inconsistencies, and areas that need attention for the midterm."

Technology compliance: "Check whether the technologies and architecture described in the README are reflected in the current implementation. List any discrepancies."

API repository: "Review the backend structure, API endpoints, ML integration, and Docker configuration. Identify bugs, missing functionality, and potential integration issues. Suggest improvements without making changes."

Web application: "Review the web application against the project requirements. Identify missing features, usability issues, and inconsistencies between the frontend and backend."

Knowledge base: "Find reliable university and agricultural extension sources about common plant diseases. Check whether the available information supports recommendations for each disease. Identify missing sources and unsupported claims."

Machine learning: "Review the training pipeline, preprocessing, class distribution, and evaluation results. Identify possible reasons for poor disease classification and suggest experiments to improve performance."

PlantWild and PlantSeg datasets: "Assess whether these datasets are suitable for expanding our existing disease classification model. Identify possible class mismatches, data quality issues, and risks of combining datasets."

Model evaluation: "Analyze the training and evaluation results of the three models. Compare their performance and identify weaknesses, possible overfitting, and areas requiring further testing."

Recommendations: "Review the recommendation service. Check whether advice is supported by verified sources, whether healthy plants can receive unnecessary chemical recommendations, and whether newly added sources are handled correctly."

Knowledge-base review: "Prepare a review table containing disease names, recommendations in Kazakh, Russian, and English, and their supporting sources. Leave verification fields for human reviewers."

Progress report: "Check the actual project progress and available results. Draft an MTR progress report with effort and velocity calculations. Clearly identify estimates and assumptions that require confirmation by team members."

Architecture Decision Records: "Review ADR-003, ADR-004, ADR-005, and ADR-006 against the current implementation. Identify outdated decisions, unsupported claims, and missing technical justifications."

Traceability matrix: "Compare the functional requirements with the implemented components and available tests. Identify missing links and requirements that need updating."

Risk register: "Review the existing risk register. Identify new risks related to model training, dataset quality, multilingual recommendations, and implementation. Suggest possible mitigations."

Testing and Docker: "Check whether the complete application can be reproduced using Docker. Review the automated tests and identify scenarios that are not covered."

UI improvements: "Review the current interface and suggest improvements to usability, accessibility, and visual consistency. Discuss possible additional features before implementation."

Additional features: "Evaluate the feasibility of a light/dark theme, disease guide, crop selection before scanning, and user feedback functionality. Identify implementation requirements and potential risks."

Code quality: "Review the code for unnecessary comments and docstrings. Check that removing them would not affect functionality, API behavior, or the structure of the code."

Documentation consistency: "Compare the README, ADRs, requirements, traceability matrix, risk register, and progress report with the actual implementation. List outdated or inconsistent information."

What was verified by the team:

Automated tests were executed.

Model training and evaluation were performed.

The complete application scenario was tested using Docker.

Results were checked against the generated training and evaluation files in ml/training/results/.

The implementation was reviewed against the project documentation.