# Hybrid vision-triage queue sorter

Match tracking runs on local hardware. Cloud vision models are used only to sort the small set of hard frames picked for human labelling. The sorter never deletes a frame: it only changes review order.

![Where each frame gets processed](hybrid_pipeline_infographic.png)

The SVG version of the same figure is in [`hybrid_pipeline_infographic.svg`](hybrid_pipeline_infographic.svg).

## Where each frame gets processed

Our field hockey tracking runs entirely on local hardware. Every frame the pipeline reads goes through two small YOLO11s models, a ball detector on six 640 px tiles per frame and a player tracker on the full frame at 1280 px, followed by a physics filter. No cloud vision API is called while a match is tracked, so 0% of match frames leave the machine.

Cloud vision models come in later, and only for labelling. The hard frames mined for human review are a small slice of each clip: 1.67% (150 of 9,000 frames) in a fresh labelling pack from an unseen 5 minute clip, and under 0.8% in each of two hard-miss training packs.

For those packs we built a hybrid sorter that splits the work by task, using 3-frame strips. Candidate crops go to Claude Sonnet 5.6 (about $0.37 per 100). On our 75-crop validation set, all 24 crops it put first were real balls, and it moved 28 of 75 (37.3%) to the back for a quick skim. Hard-miss tiles go to GPT-6.3 Astra (about $1.65 per 100), which put 35 tiles first, 33 of them (94.3%) real ball tiles.

Nothing is deleted automatically, because both models sometimes dismiss a real ball beside a stick or a shoe. Every mined frame still reaches the human labeller, with likely balls first and likely empty frames last.

## Modules

- `src/hybrid_triage_router.py`: pure task-split routing and 3-tier queue priority. Default rules are Task B = GPT-6.3 Astra and Task A = Claude Sonnet 5.6. 0% of items are auto-deleted.
- `src/hybrid_triage_clients.py`: 3-frame (`t-4`, `t`, `t+4`) native-resolution image-block API callers with a JSONL resume cache and token/cost accounting. API keys are read from the environment at call time.
- `src/hybrid_triage_sort.py`: non-destructive CLI that extracts 3-frame panels and writes `manifest_sorted.json`, `prefill_sorted.json`, and `triage_report.json`. `--dry-run` estimates cost with no API calls. `--max-usd` is required for a live run.

Tiers: 1 = likely ball, review first; 2 = uncertain; 3 = likely empty or false positive, quick skim last.

## Usage

Live calls need the optional `requests` package, plus `ANTHROPIC_API_KEY` and/or `OPENAI_API_KEY` in the environment. Dry-run and the unit tests make no live API calls.

```bash
# Estimate cost and extract panels; no API calls
python src/hybrid_triage_sort.py /path/to/pack --video clip.mp4 --task task_b --dry-run --max-usd 1.00

# Live sort with a spend cap
python src/hybrid_triage_sort.py /path/to/pack --video clip.mp4 --task task_b --max-usd 1.00 --concurrency 6
```

Original `manifest.json` and `prefill.json` files are never modified. Videos, labels, and model weights stay out of this repository.
