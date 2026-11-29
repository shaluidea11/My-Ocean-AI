# Demo Document Synthesis Instructions

Create a small, realistic policy and procurement corpus for Northstar Shipping. Keep each policy concise enough to fit on one or two PDF pages. Include concrete thresholds, deadlines, monetary limits, and responsible contacts. Do not invent pension or retirement benefits in the shore-staff HR documents.

For procurement, create a 100-row catalogue with exactly these fields: part_no, description, category, unit_price, lead_time_days, and supplier. Use the fixed seed in scripts/make_docs.py. Include separate supplier purchasing terms and delivery/warranty terms with distinct limits. Lead time is an estimate, not inventory. Do not include an on-hand quantity, live inventory feed, or live stock claim.

The committed sibling Markdown files are the exact source texts rendered by scripts/make_docs.py. The script uses no LLM, so regeneration is deterministic and does not change policy wording or depend on model output.
