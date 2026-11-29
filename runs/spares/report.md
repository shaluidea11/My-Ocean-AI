# Evaluation Report

Observed final score: 0.600 across 20 cases.
This is a finite test-set result, not a guarantee of general correctness.

## Evaluation set shortfall
eval set has 20 of 24 requested cases

## Remaining failures
- case_06 (prompt_defect): Relevant context was available, but the answer, citation, or format failed evaluation.
- case_07 (prompt_defect): Relevant context was available, but the answer, citation, or format failed evaluation.
- case_08 (prompt_defect): Relevant context was available, but the answer, citation, or format failed evaluation.
- case_09 (hallucination): A substantial part of the answer is absent from retrieved context.
- case_11 (prompt_defect): Relevant context was available, but the answer, citation, or format failed evaluation.
- case_14 (prompt_defect): Relevant context was available, but the answer, citation, or format failed evaluation.
- case_18 (prompt_defect): Relevant context was available, but the answer, citation, or format failed evaluation.
- case_19 (prompt_defect): Relevant context was available, but the answer, citation, or format failed evaluation.

## Ungrounded topics
- live stock levels: No key topic terms matched the top retrieved evidence.

## Attached tools
- csv_lookup: To fetch the unit prices and lead times from the catalog.csv file, which is necessary for comparing supplier prices and delivery terms.

## Judge limitations
- Small-model bias can affect both generated answers and any ambiguous tie-break judgment.
- Verbosity can obscure unsupported claims; deterministic checks do not fully parse answer semantics.
- Fuzzy matching can miss valid paraphrases or accept misleading lexical overlap; numeric facts are checked exactly.
- Retrieval and citation checks are deterministic proxies and do not establish factual completeness.

## Caveats
- The evaluation set is document-derived and may not cover unseen user phrasing or rare cases.
- Remaining failures are listed above; a strong score should not be read as proof of perfection.
