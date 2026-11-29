# Evaluation Report

Observed final score: 0.524 across 21 cases.
This is a finite test-set result, not a guarantee of general correctness.

## Evaluation set shortfall
eval set has 21 of 24 requested cases

## Remaining failures
- case_01 (prompt_defect): Relevant context was available, but the answer, citation, or format failed evaluation.
- case_02 (hallucination): A substantial part of the answer is absent from retrieved context.
- case_03 (wrong_refusal): Refusal behavior did not match the case requirement.
- case_05 (wrong_refusal): Refusal behavior did not match the case requirement.
- case_08 (wrong_refusal): Refusal behavior did not match the case requirement.
- case_11 (hallucination): A substantial part of the answer is absent from retrieved context.
- case_12 (prompt_defect): Relevant context was available, but the answer, citation, or format failed evaluation.
- case_14 (wrong_refusal): Refusal behavior did not match the case requirement.
- case_19 (hallucination): A substantial part of the answer is absent from retrieved context.
- case_20 (prompt_defect): Relevant context was available, but the answer, citation, or format failed evaluation.

## Ungrounded topics
- pension and retirement benefits: No key topic terms matched the top retrieved evidence.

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
