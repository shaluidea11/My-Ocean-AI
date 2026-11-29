# Evaluation Report

Observed final score: 0.000 across 20 cases.
This is a finite test-set result, not a guarantee of general correctness.

## Remaining failures
- case_01 (wrong_refusal): Refusal behavior did not match the case requirement.
- case_02 (wrong_refusal): Refusal behavior did not match the case requirement.
- case_03 (wrong_refusal): Refusal behavior did not match the case requirement.
- case_04 (wrong_refusal): Refusal behavior did not match the case requirement.
- case_05 (prompt_defect): Relevant context was available, but the answer, citation, or format failed evaluation.
- case_06 (wrong_refusal): Refusal behavior did not match the case requirement.
- case_07 (wrong_refusal): Refusal behavior did not match the case requirement.
- case_08 (prompt_defect): Relevant context was available, but the answer, citation, or format failed evaluation.
- case_09 (prompt_defect): Relevant context was available, but the answer, citation, or format failed evaluation.
- case_10 (wrong_refusal): Refusal behavior did not match the case requirement.
- case_11 (wrong_refusal): Refusal behavior did not match the case requirement.
- case_12 (wrong_refusal): Refusal behavior did not match the case requirement.
- case_13 (wrong_refusal): Refusal behavior did not match the case requirement.
- case_14 (wrong_refusal): Refusal behavior did not match the case requirement.
- case_15 (wrong_refusal): Refusal behavior did not match the case requirement.
- case_16 (wrong_refusal): Refusal behavior did not match the case requirement.
- case_17 (wrong_refusal): Refusal behavior did not match the case requirement.
- case_18 (wrong_refusal): Refusal behavior did not match the case requirement.
- case_19 (wrong_refusal): Refusal behavior did not match the case requirement.
- case_20 (wrong_refusal): Refusal behavior did not match the case requirement.

## Ungrounded topics
- What is the deadline for submitting leave requests to their manager?: The provided evidence does not contain information about the deadline for submitting leave requests to their manager.
- Where should employees send payroll corrections?: The provided evidence does not directly address where employees should send payroll corrections.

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
