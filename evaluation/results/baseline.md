# NEXUS Evaluation Baseline

- Generated (UTC): `2026-12-09T14:09:16.144566+00:00`
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Runtime: Python `3.11.9`, SQLite `3.45.1`
- Dependency versions: `{'sentence-transformers': '6.3.0', 'transformers': '5.27.0', 'torch': '2.15.0', 'pypdf': '7.3.1', 'python-docx': '1.2.0'}`
- Mode: production retrieval + extractive fallback; provider disabled
- Questions: 43 (18 manual, 25 programmatic)
- Retrieval settings: `{'top_k': 3, 'min_relevance_score': 0.3, 'chunk_size': 800, 'chunk_overlap': 120}`

## Aggregate scores

| Metric | Score |
|---|---:|
| Recall@K | 72.6% |
| Mean reciprocal rank | 68.6% |
| Relevant evidence coverage | 72.6% |
| Answer correctness (cited-reference proxy) | 58.8% |
| Reference-claim completeness | 40.2% |
| Answer relevance (lexical proxy) | 18.5% |
| Repetition rate (near-duplicate sentence proxy) | 0.0% |
| Unsupported-sentence rate (lexical proxy) | 11.1% |
| Citation precision | 35.7% |
| Citation recall | 40.5% |
| Answer-sentence evidence support (lexical proxy) | 88.9% |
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
| tree-classification | manually_annotated | classification | 100% | 100% | 1.00 | 33% | 50%/100% | generated |
| tree-process | manually_annotated | process | 100% | 100% | 0.33 | 50% | 33%/100% | generated |
| tree-example | manually_annotated | example | 0% | 0% | 0.00 | 0% | 0%/0% | insufficient_evidence |
| rainwater-definition | manually_annotated | definition | 100% | 100% | 1.00 | 100% | 100%/100% | low_confidence |
| rainwater-process | manually_annotated | process | 100% | 100% | 1.00 | 0% | 0%/0% | insufficient_evidence |
| rainwater-benefits-limits | manually_annotated | multi_part | 100% | 100% | 1.00 | 50% | 100%/100% | generated |
| rainwater-greywater-comparison | manually_annotated | comparison | 100% | 100% | 1.00 | 50% | 67%/100% | generated |
| rainwater-summary | manually_annotated | summary | 100% | 100% | 0.50 | 0% | 0%/0% | insufficient_evidence |
| cross-document-tree-watering | manually_annotated | cross_document | 50% | 50% | 1.00 | 0% | 0%/0% | insufficient_evidence |
| observatory-multipart | manually_annotated | multi_part | 100% | 100% | 1.00 | 0% | 0%/0% | insufficient_evidence |
| observatory-weather | manually_annotated | process | 100% | 100% | 0.50 | 50% | 50%/100% | generated |
| contextual-rainwater-followup | manually_annotated | contextual_follow_up | 100% | 100% | 1.00 | 100% | 100%/100% | generated |
| csv-harbor-trend | manually_annotated | cross_section | 100% | 100% | 1.00 | 0% | 0%/0% | insufficient_evidence |
| csv-service-comparison | manually_annotated | comparison | 100% | 100% | 1.00 | 100% | 100%/100% | low_confidence |
| unsupported-europa-temperature | manually_annotated | insufficient_evidence | 100% | 100% | 0.00 | n/a | 0%/100% | insufficient_evidence |
| generated-section-urban_tree_canopy_guide-purpose-and-scope | programmatic | generated_section_summary | 0% | 0% | 0.00 | n/a | 0%/0% | insufficient_evidence |
| generated-section-urban_tree_canopy_guide-canopy-benefits | programmatic | generated_section_summary | 100% | 100% | 1.00 | n/a | 100%/100% | low_confidence |
| generated-section-urban_tree_canopy_guide-planting-site-classification | programmatic | generated_section_summary | 100% | 100% | 1.00 | n/a | 100%/100% | low_confidence |
| generated-section-urban_tree_canopy_guide-establishment-process | programmatic | generated_section_summary | 0% | 0% | 0.00 | n/a | 0%/0% | insufficient_evidence |
| generated-section-urban_tree_canopy_guide-maintenance-and-drought | programmatic | generated_section_summary | 100% | 100% | 1.00 | n/a | 100%/100% | low_confidence |
| generated-section-urban_tree_canopy_guide-monitoring-and-examples | programmatic | generated_section_summary | 0% | 0% | 0.00 | n/a | 0%/0% | insufficient_evidence |
| generated-section-community_water_plan-purpose | programmatic | generated_section_summary | 0% | 0% | 0.00 | n/a | 0%/0% | insufficient_evidence |
| generated-section-community_water_plan-system-components | programmatic | generated_section_summary | 0% | 0% | 0.00 | n/a | 0%/0% | insufficient_evidence |
| generated-section-community_water_plan-benefits-and-limits | programmatic | generated_section_summary | 0% | 0% | 0.00 | n/a | 0%/0% | insufficient_evidence |
| generated-section-community_water_plan-maintenance | programmatic | generated_section_summary | 0% | 0% | 0.00 | n/a | 0%/0% | insufficient_evidence |
| generated-section-community_water_plan-greywater-comparison | programmatic | generated_section_summary | 100% | 100% | 0.50 | n/a | 100%/100% | low_confidence |
| generated-section-observatory_operations-purpose | programmatic | generated_section_summary | 0% | 0% | 0.00 | n/a | 0%/0% | insufficient_evidence |
| generated-section-observatory_operations-opening-checks | programmatic | generated_section_summary | 0% | 0% | 0.00 | n/a | 0%/0% | insufficient_evidence |
| generated-section-observatory_operations-focusing-and-calibration | programmatic | generated_section_summary | 100% | 100% | 1.00 | n/a | 100%/100% | low_confidence |
| generated-section-observatory_operations-weather-interruption | programmatic | generated_section_summary | 100% | 100% | 1.00 | n/a | 100%/100% | low_confidence |
| generated-section-observatory_operations-closing-procedure | programmatic | generated_section_summary | 100% | 100% | 1.00 | n/a | 100%/100% | low_confidence |
| generated-section-observatory_operations-worked-example | programmatic | generated_section_summary | 0% | 0% | 0.00 | n/a | 0%/0% | insufficient_evidence |
| generated-row-q1-harbor-ferry | programmatic | generated_csv_lookup | 100% | 100% | 1.00 | n/a | 0%/0% | insufficient_evidence |
| generated-row-q2-harbor-ferry | programmatic | generated_csv_lookup | 100% | 100% | 1.00 | n/a | 0%/0% | insufficient_evidence |
| generated-row-q3-harbor-ferry | programmatic | generated_csv_lookup | 100% | 100% | 1.00 | n/a | 0%/0% | insufficient_evidence |
| generated-row-q4-harbor-ferry | programmatic | generated_csv_lookup | 100% | 100% | 1.00 | n/a | 0%/0% | insufficient_evidence |
| generated-row-q1-hill-shuttle | programmatic | generated_csv_lookup | 100% | 100% | 1.00 | n/a | 0%/0% | insufficient_evidence |
| generated-row-q2-hill-shuttle | programmatic | generated_csv_lookup | 100% | 100% | 1.00 | n/a | 0%/0% | insufficient_evidence |
| generated-row-q3-hill-shuttle | programmatic | generated_csv_lookup | 100% | 100% | 1.00 | n/a | 0%/0% | insufficient_evidence |
| generated-row-q4-hill-shuttle | programmatic | generated_csv_lookup | 100% | 100% | 1.00 | n/a | 0%/0% | insufficient_evidence |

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
- Missing reference claims: Structural soil cells; Suspended pavement systems

**Baseline answer:**

- rm maintenance.
- PLANTING SITE CLASSIFICATION Planting sites are grouped by available rooting space.
- Open soil beds allow roots to spread into connected ground.
- The site assessment records utilities, soil volume, drainage, and clearance before a design is selected.
- ESTABLISHMENT PROCESS Before planting, confirm underground utility locations, test drainage, and prepare a rooting area appropriate to the selected species.
- Reassess survival after each growing season and replace dead trees with a species suited to the observed site conditions.

### tree-process: What is the process for establishing a young street tree?

- answer omitted reference claim(s)
- citation precision below 100%
- Missing reference claims: Set the root flare level

**Baseline answer:**

- ly until the root zone is moist.
- Stake only when the tree cannot remain upright without support.
- MAINTENANCE AND DROUGHT During the first two growing seasons, inspect young trees monthly and water when the upper soil begins to dry.
- For example, a street with compacted paving may use structural soil cells, while a wide park verge may use an open soil bed.
- URBAN TREE CANOPY FIELD GUIDE PURPOSE AND SCOPE An urban tree canopy is the layer of leaves, branches, and stems that covers the ground when viewed from above.
- ESTABLISHMENT PROCESS Before planting, confirm underground utility locations, test drainage, and prepare a rooting area appropriate to the selected species.

### tree-example: Give an example of matching a tree planting site to its location.

- retrieval evidence incomplete
- answer omitted reference claim(s)
- citation evidence recall incomplete
- Missing retrieved evidence: For example, a street with compacted paving may use structural soil cells, while a wide park verge may use an open soil bed.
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

- answer omitted reference claim(s)
- citation precision below 100%
- Missing reference claims: showers, bathroom sinks, or laundry

**Baseline answer:**

- ored rainwater can reduce demand on treated municipal water for approved outdoor uses.
- Supply varies with rainfall, roof area, and tank capacity, so it cannot guarantee irrigation during a long dry period.
- For gardens and new trees, stored rainwater can supplement municipal irrigation; a 5-centimeter mulch layer slows evaporation.
- Unlike roof-collected rainwater, greywater requires
- Unlike roof-collected rainwater, greywater requires plumbing separation and additional local approval.
- Community Building Water Stewardship Plan Purpose Rainwater harvesting collects roof runoff for later non-potable use.

### rainwater-summary: Summarize how a rainwater system is operated and maintained.

- answer omitted reference claim(s)
- citation evidence recall incomplete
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

### csv-harbor-trend: How did Harbor Ferry boardings change from Q1 through Q4?

- answer omitted reference claim(s)
- citation evidence recall incomplete
- Missing reference claims: 18200; 19600; 21100; 20700

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### generated-section-urban_tree_canopy_guide-purpose-and-scope: Summarize the 'Purpose and scope' section.

- retrieval evidence incomplete
- citation evidence recall incomplete
- Missing retrieved evidence: An urban tree canopy is the layer of leaves, branches, and stems that covers the ground when viewed from above.

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### generated-section-urban_tree_canopy_guide-establishment-process: Summarize the 'Establishment process' section.

- retrieval evidence incomplete
- citation evidence recall incomplete
- Missing retrieved evidence: Before planting, confirm underground utility locations, test drainage, and prepare a rooting area appropriate to the selected species.

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### generated-section-urban_tree_canopy_guide-monitoring-and-examples: Summarize the 'Monitoring and examples' section.

- retrieval evidence incomplete
- citation evidence recall incomplete
- Missing retrieved evidence: A maintenance log should record the date, soil condition, watering amount, visible damage, and action taken.

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### generated-section-community_water_plan-purpose: Summarize the 'Purpose' section.

- retrieval evidence incomplete
- citation evidence recall incomplete
- Missing retrieved evidence: Rainwater harvesting collects roof runoff for later non-potable use.

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### generated-section-community_water_plan-system-components: Summarize the 'System components' section.

- retrieval evidence incomplete
- citation evidence recall incomplete
- Missing retrieved evidence: A basic system routes roof runoff through gutters and a leaf screen, diverts the initial roof wash with a first-flush device, filters remaining debris, and stores the water in a covered tank.

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### generated-section-community_water_plan-benefits-and-limits: Summarize the 'Benefits and limits' section.

- retrieval evidence incomplete
- citation evidence recall incomplete
- Missing retrieved evidence: Stored rainwater can reduce demand on treated municipal water for approved outdoor uses.

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### generated-section-community_water_plan-maintenance: Summarize the 'Maintenance' section.

- retrieval evidence incomplete
- citation evidence recall incomplete
- Missing retrieved evidence: Inspect roof screens and gutters after storms and remove leaves before they block flow.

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
- Missing retrieved evidence: Confirm that the weather forecast and all-sky camera show no approaching lightning or unsafe wind.

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### generated-section-observatory_operations-worked-example: Summarize the 'Worked example' section.

- retrieval evidence incomplete
- citation evidence recall incomplete
- Missing retrieved evidence: On a partly cloudy evening, an operator completed the opening checks and focused on a bright star.

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### generated-row-q1-harbor-ferry: What metrics are recorded for the Harbor Ferry in Q1?

- citation evidence recall incomplete

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### generated-row-q2-harbor-ferry: What metrics are recorded for the Harbor Ferry in Q2?

- citation evidence recall incomplete

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### generated-row-q3-harbor-ferry: What metrics are recorded for the Harbor Ferry in Q3?

- citation evidence recall incomplete

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### generated-row-q4-harbor-ferry: What metrics are recorded for the Harbor Ferry in Q4?

- citation evidence recall incomplete

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### generated-row-q1-hill-shuttle: What metrics are recorded for the Hill Shuttle in Q1?

- citation evidence recall incomplete

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### generated-row-q2-hill-shuttle: What metrics are recorded for the Hill Shuttle in Q2?

- citation evidence recall incomplete

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### generated-row-q3-hill-shuttle: What metrics are recorded for the Hill Shuttle in Q3?

- citation evidence recall incomplete

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.

### generated-row-q4-hill-shuttle: What metrics are recorded for the Hill Shuttle in Q4?

- citation evidence recall incomplete

**Baseline answer:**

The knowledge base does not contain enough relevant information to answer this query.


## Metric caveats

These are deterministic corpus-specific diagnostics, not human judgments or calibrated probabilities. Reference-claim matching is literal substring matching. The unsupported-claim rate and answer relevance are lexical proxies; they can misclassify valid paraphrases and miss contradictions. Citation precision/recall are evaluated at retrieved-chunk granularity. The annotated corpus is small and must not be used as a tuning target; future evaluations should add a separate held-out corpus.
