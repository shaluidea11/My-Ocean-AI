# ForgeAI

ForgeAI turns a short brief and a folder of policy or reference documents into a tested, document-grounded assistant definition and an honest quality report. Runs are unattended with `--auto` and write their artifacts under `runs/<name>/`.

## Demo video

https://drive.google.com/file/d/11o9_f7UxKFLpO8_wUspQqOJzVYOITyxJ/view?usp=sharing

## Architecture

```text
Brief + source documents
          |
          v
   ingest.py -----> chunks with document/page metadata
          |                         |
          v                         v
   intake.py --> groundguard.py --> requirements.json
          |                         |
          +------> tools.py <-------+
          |          |
          v          v
    generator.py --> agent.yaml
          |
          +--> evalgen.py --> eval_set.json
          |                       |
          v                       v
       runner.py <---------- optimizer.py
          |                       |
          +-----------------------+
                         |
                         v
                 judge.py + report.py
                         |
                         v
              scorecard.md, report.md,
              iteration_log.json, trace.jsonl
```

All structured model output goes through the Pydantic-validated Ollama wrapper in `llm.py`. Prompts are committed under `prompts/`; successful calls are cached in `.cache/`.

## Setup

Requires Python 3.11 and a local Ollama installation. The included project environment can be used after setup:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
ollama pull qwen2.5:3b-instruct
source .venv/bin/activate
```

On CPU, Ollama inference can take several minutes per run, especially during evaluation and optimization. The default model is `qwen2.5:3b-instruct`; set `FORGE_MODEL` to use another local Ollama model. `OLLAMA_HOST` can override the default endpoint `http://localhost:11434`.

If Ollama crashes while initializing GPU support, start its server in CPU-only mode:

```bash
CUDA_VISIBLE_DEVICES=-1 OLLAMA_VULKAN=0 ollama serve
```

Keep that server running in one terminal and run ForgeAI in another.

Regenerate the deterministic demo source documents with:

```bash
python scripts/make_docs.py
```

The script uses the fixed seed in `scripts/make_docs.py`. Its source texts and synthesis brief are versioned in `prompts/synth/`.

## Run the demos

```bash
python forge.py --brief "$(cat docs/hr/brief.txt)" --docs docs/hr --name hr --auto
python forge.py --brief "$(cat docs/spares/brief.txt)" --docs docs/spares --name spares --auto
```

The HR sources do not define pension or retirement benefits, so that topic should be reported as ungrounded and refused. HR should not receive the weather tool. The spares catalogue supports part and supplier lookups through `csv_lookup`; the documents do not provide live inventory, so the assistant cannot verify live stock levels. Supplier terms and delivery estimates are separate source documents and are not guarantees of current stock or delivery.

Each run stores requirements, versioned agent YAML files, an evaluation set, iteration history, scorecard, report, and trace in its `runs/<name>/` directory. The report lists remaining failures and judge limitations; a score is only a finite test-set result, not a correctness guarantee.

The checked-in demo results are HR **0.524 across 21 cases** and spares **0.600 across 20 cases**. The generator targets 24 cases, but validation can reject weak or unsupported drafts: HR produced 21/24 cases (shortfall 3), and spares produced 20/24 (shortfall 4). Scores use the cases actually generated; they are not padded to the target, and the shortfall is reported rather than hidden.

## Unseen briefs

Provide a brief and a directory containing supported PDF, TXT, Markdown, or CSV documents:

```bash
python forge.py --brief "Describe the assistant and its audience." --docs ./folder --name x --auto
```

Without `--auto`, intake can ask up to five clarifying questions. The unattended mode uses defaults and asks none.

## Design decisions

- Retrieval uses BM25 and citation-preserving chunks; it adds no embedding-model dependency.
- Runner and evalgen prompts are versioned plain-text Markdown templates, not a framework-specific chain; the runner supplies retrieved text and returns the answer as plain text with document/page citations and a refusal flag. Evalgen drafts question text, validates key facts against source passages, rejects duplicates and unsupported questions, and records the cases as JSON.
- The judge is deterministic first: expected-document citation and answer/context overlap checks, key-fact matching, and exact numeric matching. The LLM is a temperature-zero tie-breaker only for ambiguous fact matches.
- Tie-break facts are shuffled and the answer/facts blocks are randomized with a fixed seed. The candidate answer is truncated to its first 80 words, the rubric-only prompt asks the judge to ignore style, length, confidence, and unlisted claims, and it sees no agent reasoning. The call uses temperature zero, handles only ambiguous fact matches, and cannot override a failed deterministic numeric check. The implementation does not use an independent judge model, so these safeguards reduce but do not eliminate bias.
- Optimization changes one largest failure category per iteration, runs the evaluation again, and reverts a candidate if its score regresses.
- Tool proposals are filtered against the brief and available documents; each attached tool records its justification.

## Limitations

- A finite, document-derived evaluation set cannot cover all user phrasings or establish factual completeness.
- The demo eval sets fall short of the 24-case target: HR has 21 cases and spares has 20. Invalid, unsupported, or duplicate generated cases are dropped, so small sets can make the observed scores less representative.
- BM25 lexical matching can miss valid paraphrases and can retrieve overlapping but irrelevant text.
- Fuzzy fact matching may reject correct paraphrases or accept misleading lexical overlap; numeric facts are checked exactly.
- The LLM judge can be biased or inconsistent despite the tie-break safeguards.
- The spares data is a static catalogue, not a live inventory feed. No live stock tool is implemented.
- Generated answers and reports depend on the selected Ollama model and can vary when prompts, model versions, or source documents change.
