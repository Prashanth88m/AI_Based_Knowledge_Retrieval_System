# NEXUS Evaluation Baseline

- Generated (UTC): `2026-12-09T15:58:30.439041+00:00`
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Runtime: Python `3.11.9`, SQLite `3.45.1`
- Dependency versions: `{'sentence-transformers': '6.3.0', 'transformers': '5.27.0', 'torch': '2.15.0', 'pypdf': '7.3.1', 'python-docx': '1.2.0'}`
- Mode: production retrieval + extractive fallback; provider disabled
- Questions: 43 (18 manual, 25 programmatic)
- Retrieval settings: `{'top_k': 3, 'min_relevance_score': 0.3, 'chunk_size': 800, 'chunk_overlap': 120}`

## Aggregate scores

| Metric | Score |
|---|---:|
| Recall@K | 77.4% |
| Mean reciprocal rank | 69.9% |
| Relevant evidence coverage | 79.8% |
| Answer correctness (cited-reference proxy) | 58.8% |
| Reference-claim completeness | 43.6% |
| Answer relevance (lexical proxy) | 33.4% |
| Repetition rate (near-duplicate sentence proxy) | 0.0% |
| Unsupported-sentence rate (lexical proxy) | 22.4% |
| Citation precision | 48.8% |
| Citation recall | 56.0% |
| Answer-sentence evidence support (lexical proxy) | 77.5% |
| Insufficient-evidence abstention accuracy | 100.0% |
| Follow-up resolution accuracy | 100.0% |
| Follow-up context retention | 100.0% |

## Ingestion and chunking

| Check | Matched / expected | Score |
|---|---:|---:|
| Headings | 24 / 24 | 100.0% |
| Heading Order | 20 / 20 | 100.0% |
| Text Spans | 8 / 8 | 100.0% |
| Relationships | 5 / 5 | 100.0% |
| Chunk Spans | 7 / 7 | 100.0% |

## Individual questions

| ID | Origin | Intent | Recall@K | Coverage | MRR | Claims | Citation P/R | Status |
|---|---|---|---:|---:|---:|---:|---:|---|
| tree-definition | manually_annotated | definition | 100% | 100% | 1.00 | 100% | 100%/100% | generated |
| tree-explanation | manually_annotated | explanation | 100% | 100% | 1.00 | 50% | 100%/100% | low_confidence |
| tree-applications | manually_annotated | applications | 100% | 100% | 1.00 | 0% | 0%/0% | insufficient_evidence |
| tree-classification | manually_annotated | classification | 100% | 100% | 1.00 | 67% | 33%/100% | low_confidence |
| tree-process | manually_annotated | process | 100% | 100% | 1.00 | 100% | 33%/100% | low_confidence |
| tree-example | manually_annotated | example | 100% | 100% | 0.50 | 0% | 0%/0% | insufficient_evidence |
| rainwater-definition | manually_annotated | definition | 100% | 100% | 1.00 | 100% | 100%/100% | low_confidence |
| rainwater-process | manually_annotated | process | 100% | 100% | 0.33 | 0% | 0%/0% | insufficient_evidence |
| rainwater-benefits-limits | manually_annotated | multi_part | 100% | 100% | 1.00 | 50% | 100%/100% | generated |
| rainwater-greywater-comparison | manually_annotated | comparison | 100% | 100% | 1.00 | 100% | 33%/100% | generated |
| rainwater-summary | manually_annotated | summary | 0% | 0% | 0.00 | 0% | 0%/0% | insufficient_evidence |
| cross-document-tree-watering | manually_annotated | cross_document | 50% | 50% | 0.50 | 0% | 0%/0% | insufficient_evidence |
| observatory-multipart | manually_annotated | multi_part | 100% | 100% | 1.00 | 0% | 0%/0% | insufficient_evidence |
| observatory-weather | manually_annotated | process | 100% | 100% | 1.00 | 50% | 50%/100% | generated |
| contextual-rainwater-followup | manually_annotated | contextual_follow_up | 100% | 100% | 1.00 | 100% | 50%/100% | generated |
| csv-harbor-trend | manually_annotated | cross_section | 100% | 100% | 1.00 | 25% | 100%/100% | low_confidence |
| csv-service-comparison | manually_annotated | comparison | 100% | 100% | 1.00 | 0% | 100%/50% | generated |
| unsupported-europa-temperature | manually_annotated | insufficient_evidence | 100% | 100% | 0.00 | n/a | 0%/100% | insufficient_evidence |
| generated-section-urban_tree_canopy_guide-purpose-and-scope | programmatic | generated_section_summary | 100% | 100% | 1.00 | n/a | 100%/100% | low_confidence |
| generated-section-urban_tree_canopy_guide-canopy-benefits | programmatic | generated_section_summary | 100% | 100% | 1.00 | n/a | 100%/100% | low_confidence |
| generated-section-urban_tree_canopy_guide-planting-site-classification | programmatic | generated_section_summary | 100% | 100% | 1.00 | n/a | 100%/100% | low_confidence |
| generated-section-urban_tree_canopy_guide-establishment-process | programmatic | generated_section_summary | 0% | 0% | 0.00 | n/a | 0%/0% | insufficient_evidence |
| generated-section-urban_tree_canopy_guide-maintenance-and-drought | programmatic | generated_section_summary | 0% | 0% | 0.00 | n/a | 0%/0% | insufficient_evidence |
| generated-section-urban_tree_canopy_guide-monitoring-and-examples | programmatic | generated_section_summary | 0% | 100% | 0.20 | n/a | 0%/0% | insufficient_evidence |
| generated-section-community_water_plan-purpose | programmatic | generated_section_summary | 0% | 0% | 0.00 | n/a | 0%/0% | insufficient_evidence |
| generated-section-community_water_plan-system-components | programmatic | generated_section_summary | 100% | 100% | 0.50 | n/a | 0%/0% | insufficient_evidence |
| generated-section-community_water_plan-benefits-and-limits | programmatic | generated_section_summary | 0% | 0% | 0.00 | n/a | 0%/0% | insufficient_evidence |
| generated-section-community_water_plan-maintenance | programmatic | generated_section_summary | 100% | 100% | 0.33 | n/a | 0%/0% | insufficient_evidence |
| generated-section-community_water_plan-greywater-comparison | programmatic | generated_section_summary | 100% | 100% | 1.00 | n/a | 100%/100% | low_confidence |
| generated-section-observatory_operations-purpose | programmatic | generated_section_summary | 0% | 0% | 0.00 | n/a | 0%/0% | insufficient_evidence |
| generated-section-observatory_operations-opening-checks | programmatic | generated_section_summary | 0% | 0% | 0.00 | n/a | 0%/0% | low_confidence |
| generated-section-observatory_operations-focusing-and-calibration | programmatic | generated_section_summary | 100% | 100% | 1.00 | n/a | 100%/100% | low_confidence |
| generated-section-observatory_operations-weather-interruption | programmatic | generated_section_summary | 100% | 100% | 1.00 | n/a | 100%/100% | low_confidence |
| generated-section-observatory_operations-closing-procedure | programmatic | generated_section_summary | 100% | 100% | 1.00 | n/a | 50%/100% | low_confidence |
| generated-section-observatory_operations-worked-example | programmatic | generated_section_summary | 0% | 0% | 0.00 | n/a | 0%/0% | insufficient_evidence |
| generated-row-q1-harbor-ferry | programmatic | generated_csv_lookup | 100% | 100% | 1.00 | n/a | 100%/100% | low_confidence |
| generated-row-q2-harbor-ferry | programmatic | generated_csv_lookup | 100% | 100% | 1.00 | n/a | 100%/100% | low_confidence |
| generated-row-q3-harbor-ferry | programmatic | generated_csv_lookup | 100% | 100% | 1.00 | n/a | 100%/100% | low_confidence |
| generated-row-q4-harbor-ferry | programmatic | generated_csv_lookup | 100% | 100% | 1.00 | n/a | 100%/100% | low_confidence |
| generated-row-q1-hill-shuttle | programmatic | generated_csv_lookup | 100% | 100% | 0.50 | n/a | 0%/0% | low_confidence |
| generated-row-q2-hill-shuttle | programmatic | generated_csv_lookup | 100% | 100% | 0.50 | n/a | 0%/0% | low_confidence |
| generated-row-q3-hill-shuttle | programmatic | generated_csv_lookup | 100% | 100% | 1.00 | n/a | 100%/100% | low_confidence |
| generated-row-q4-hill-shuttle | programmatic | generated_csv_lookup | 100% | 100% | 1.00 | n/a | 100%/100% | low_confidence |

## Failures

### tree-explanation: How do mature trees affect heat and rainfall?

- answer omitted reference claim(s)
- Missing reference claims: intercept rainfall

**Baseline answer:**

CANOPY BENEFITS Mature trees shade pavement and building walls, reducing heat absorbed during the day.

The retrieved evidence is limited and may not be enough for a reliable answer.

### tree-applications: What practical benefits can an urban tree canopy provide in streets and public spaces?

- answer omitted reference claim(s)
- citation evidence recall incomplete
- Missing reference claims: provide habitat; walking routes more comfortable

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### tree-classification: What planting site types are described, and how do they differ?

- answer omitted reference claim(s)
- citation precision below 100%
- Missing reference claims: Suspended pavement systems

**Baseline answer:**

- PLANTING SITE CLASSIFICATION Planting sites are grouped by available rooting space.
- Open soil beds allow roots to spread into connected ground.
- Structural soil cells support pavement while leaving room for roots beneath it.
- The site assessment records utilities, soil volume, drainage, and clearance before a design is selected.
- ESTABLISHMENT PROCESS Before planting, confirm underground utility locations, test drainage, and prepare a rooting area appropriate to the selected species.
- Reassess survival after each growing season and replace dead trees with a species suited to the observed site conditions.

The retrieved evidence is limited and may not be enough for a reliable answer.

### tree-process: What is the process for establishing a young street tree?

- citation precision below 100%

**Baseline answer:**

- ESTABLISHMENT PROCESS Before planting, confirm underground utility locations, test drainage, and prepare a rooting area appropriate to the selected species.
- Set the root flare level with the finished ground, backfill with the excavated soil, and water slowly until the root zone is moist.
- Stake only when the tree cannot remain upright without support.
- MONITORING AND EXAMPLES A maintenance log should record the date, soil condition, watering amount, visible damage, and action taken.
- For example, a street with compacted paving may use structural soil cells, while a wide park verge may use an open soil bed.
- MAINTENANCE AND DROUGHT During the first two growing seasons, inspect young trees monthly and water when the upper soil begins to dry.

The retrieved evidence is limited and may not be enough for a reliable answer.

### tree-example: Give an example of matching a tree planting site to its location.

- answer omitted reference claim(s)
- citation evidence recall incomplete
- Missing reference claims: compacted paving; wide park verge

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### rainwater-process: How does a basic rainwater harvesting system collect and store water?

- answer omitted reference claim(s)
- citation evidence recall incomplete
- Missing reference claims: leaf screen; first-flush device; covered tank

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### rainwater-benefits-limits: What are the benefits and limitations of stored rainwater?

- answer omitted reference claim(s)
- Missing reference claims: cannot guarantee irrigation

**Baseline answer:**

Benefits and limits Stored rainwater can reduce demand on treated municipal water for approved outdoor uses.

For gardens and new trees, stored rainwater can supplement municipal irrigation; a 5-centimeter mulch layer slows evaporation.

### rainwater-greywater-comparison: How does greywater differ from roof-collected rainwater?

- citation precision below 100%

**Baseline answer:**

- Greywater comparison Greywater is lightly used water from showers, bathroom sinks, or laundry, excluding toilet wastewater.
- Unlike roof-collected rainwater, greywater requires plumbing separation and additional local approval.
- A permitted greywater system should be used promptly and directed below the soil surface; it should not be sprayed on edible plant parts.
- System components A basic system routes roof runoff through gutters and a leaf screen, diverts the initial roof wash with a first-flush device, filters remaining debris, and stores the water in a covered tank.
- An overflow pipe directs excess water to a safe drainage area.
- Purpose Rainwater harvesting collects roof runoff for later non-potable use.

### rainwater-summary: Summarize how a rainwater system is operated and maintained.

- retrieval evidence incomplete
- answer omitted reference claim(s)
- citation evidence recall incomplete
- Missing retrieved evidence: Inspect roof screens and gutters after storms and remove leaves before they block flow.; Empty and clean the first-flush device after each significant rainfall.; Check the tank cover, mosquito screen, outlet, and overflow monthly.
- Missing reference claims: Inspect roof screens; first-flush device; overflow monthly

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### cross-document-tree-watering: Which watering and soil-cover measures are recommended for new trees?

- retrieval evidence incomplete
- answer omitted reference claim(s)
- citation evidence recall incomplete
- Missing retrieved evidence: For gardens and new trees, stored rainwater can supplement municipal irrigation; a 5-centimeter mulch layer slows evaporation.
- Missing reference claims: stored rainwater; 5-centimeter

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### observatory-multipart: Describe the observatory opening checks and the steps for safely closing a session.

- answer omitted reference claim(s)
- citation evidence recall incomplete
- Missing reference claims: no approaching lightning; loose cables; home position; secure the entrance

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### observatory-weather: What should an observatory operator do if clouds arrive?

- answer omitted reference claim(s)
- citation precision below 100%
- Missing reference claims: hazard has passed

**Baseline answer:**

Weather interruption If clouds arrive, pause long exposures and save the current sequence.

When clouds covered the field, the operator paused the sequence, saved the images, and waited for conditions to clear.

### contextual-rainwater-followup: What are its benefits?

- citation precision below 100%

**Baseline answer:**

Benefits and limits Stored rainwater can reduce demand on treated municipal water for approved outdoor uses.

Purpose Rainwater harvesting collects roof runoff for later non-potable use.

### csv-harbor-trend: How did Harbor Ferry boardings change from Q1 through Q4?

- answer omitted reference claim(s)
- Missing reference claims: 19600; 21100; 20700

**Baseline answer:**

period: Q1 ; district: Harbor ; service: Ferry ; boardings: 18200 ; on_time_percent: 91 ; change: Added a morning departure.

The retrieved evidence is limited and may not be enough for a reliable answer.

### csv-service-comparison: Compare the Q4 on-time percentages for Harbor Ferry and Hill Shuttle.

- answer omitted reference claim(s)
- citation evidence recall incomplete
- Missing reference claims: 94; 92

**Baseline answer:**

- period: Q1 ; district: Harbor ; service: Ferry ; boardings: 18200 ; on_time_percent: 91 ; change: Added a morning departure.
- period: Q1 ; district: Hill ; service: Shuttle ; boardings: 12400 ; on_time_percent: 88 ; change: Adjusted transfer timing.

### generated-section-urban_tree_canopy_guide-establishment-process: Summarize the 'Establishment process' section.

- retrieval evidence incomplete
- citation evidence recall incomplete
- Missing retrieved evidence: Before planting, confirm underground utility locations, test drainage, and prepare a rooting area appropriate to the selected species.

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### generated-section-urban_tree_canopy_guide-maintenance-and-drought: Summarize the 'Maintenance and drought' section.

- retrieval evidence incomplete
- citation evidence recall incomplete
- Missing retrieved evidence: During the first two growing seasons, inspect young trees monthly and water when the upper soil begins to dry.

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### generated-section-urban_tree_canopy_guide-monitoring-and-examples: Summarize the 'Monitoring and examples' section.

- citation evidence recall incomplete

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### generated-section-community_water_plan-purpose: Summarize the 'Purpose' section.

- retrieval evidence incomplete
- citation evidence recall incomplete
- Missing retrieved evidence: Rainwater harvesting collects roof runoff for later non-potable use.

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### generated-section-community_water_plan-system-components: Summarize the 'System components' section.

- citation evidence recall incomplete

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### generated-section-community_water_plan-benefits-and-limits: Summarize the 'Benefits and limits' section.

- retrieval evidence incomplete
- citation evidence recall incomplete
- Missing retrieved evidence: Stored rainwater can reduce demand on treated municipal water for approved outdoor uses.

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### generated-section-community_water_plan-maintenance: Summarize the 'Maintenance' section.

- citation evidence recall incomplete

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### generated-section-observatory_operations-purpose: Summarize the 'Purpose' section.

- retrieval evidence incomplete
- citation evidence recall incomplete
- Missing retrieved evidence: This manual describes a repeatable observing session for a small, staffed observatory.

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### generated-section-observatory_operations-opening-checks: Summarize the 'Opening checks' section.

- retrieval evidence incomplete
- citation evidence recall incomplete
- citation precision below 100%
- Missing retrieved evidence: Confirm that the weather forecast and all-sky camera show no approaching lightning or unsafe wind.

**Baseline answer:**

Worked example On a partly cloudy evening, an operator completed the opening checks and focused on a bright star.

The retrieved evidence is limited and may not be enough for a reliable answer.

### generated-section-observatory_operations-closing-procedure: Summarize the 'Closing procedure' section.

- citation precision below 100%

**Baseline answer:**

- Closing procedure 1.
- Stop exposures and save image files with their observation metadata.
- Park the telescope in its marked home position before closing the dome.
- Turn off instrument power using the equipment sequence; do not disconnect active storage devices.
- Confirm the dome is closed, secure the entrance, and record the end time, unresolved faults, and next operator handoff.
- Inspection schedule Component: Roof screen ; Check: Remove leaves and sediment ; Interval: After storms.

The retrieved evidence is limited and may not be enough for a reliable answer.

### generated-section-observatory_operations-worked-example: Summarize the 'Worked example' section.

- retrieval evidence incomplete
- citation evidence recall incomplete
- Missing retrieved evidence: On a partly cloudy evening, an operator completed the opening checks and focused on a bright star.

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### generated-row-q1-hill-shuttle: What metrics are recorded for the Hill Shuttle in Q1?

- citation evidence recall incomplete
- citation precision below 100%

**Baseline answer:**

period: Q3 ; district: Hill ; service: Shuttle ; boardings: 12900 ; on_time_percent: 89 ; change: Adjusted transfer timing.

The retrieved evidence is limited and may not be enough for a reliable answer.

### generated-row-q2-hill-shuttle: What metrics are recorded for the Hill Shuttle in Q2?

- citation evidence recall incomplete
- citation precision below 100%

**Baseline answer:**

period: Q3 ; district: Hill ; service: Shuttle ; boardings: 12900 ; on_time_percent: 89 ; change: Adjusted transfer timing.

The retrieved evidence is limited and may not be enough for a reliable answer.


## Metric caveats

These are deterministic corpus-specific diagnostics, not human judgments or calibrated probabilities. Reference-claim matching is literal substring matching. The unsupported-claim rate and answer relevance are lexical proxies; they can misclassify valid paraphrases and miss contradictions. Citation precision/recall are evaluated at retrieved-chunk granularity. The annotated corpus is small and must not be used as a tuning target; future evaluations should add a separate held-out corpus.
