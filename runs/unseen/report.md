# Evaluation Report

Observed final score: 0.667 across 15 cases.
This is a finite test-set result, not a guarantee of general correctness.

## Evaluation set shortfall
eval set has 15 cases because the LLM failed

## Remaining failures
- case_03 (wrong_refusal): Refusal behavior did not match the case requirement.
- case_04 (prompt_defect): Relevant context was available, but the answer, citation, or format failed evaluation.
- case_05 (prompt_defect): Relevant context was available, but the answer, citation, or format failed evaluation.
- case_12 (prompt_defect): Relevant context was available, but the answer, citation, or format failed evaluation.
- case_14 (prompt_defect): Relevant context was available, but the answer, citation, or format failed evaluation.

## Ungrounded topics
- None flagged.

## Attached tools
- None.

## Judge limitations
- Small-model bias can affect both generated answers and any ambiguous tie-break judgment.
- Verbosity can obscure unsupported claims; deterministic checks do not fully parse answer semantics.
- Fuzzy matching can miss valid paraphrases or accept misleading lexical overlap; numeric facts are checked exactly.
- Retrieval and citation checks are deterministic proxies and do not establish factual completeness.

## Caveats
- The evaluation set is document-derived and may not cover unseen user phrasing or rare cases.
- Remaining failures are listed above; a strong score should not be read as proof of perfection.
