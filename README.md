# MASMerge - Multi-Agent System Evidence Merging

Workers answer the same question independently using their assigned company, customer, calendar, or Slack context. Their instructions and models are defined in `src/masmerge/agents/worker_agents.yaml`.

Each structured recommendation contains an answer label, its exact option text, a motivation, and an integer confidence from 1 to 100. Majority voting counts labels. Confidence-weighted voting sums raw confidence scores by label. Both resolve ties in answer-option order, and neither makes another model call.

With dependencies available and `OPENAI_API_KEY` configured, run this from the repository root to evaluate one question.

```bash
PYTHONPATH=src python -m masmerge.runner --limit 1 --output results/workers.jsonl
```

Use `--runs` for repeated independent worker passes, `--max-workers` to limit parallel calls, `--data` for another dataset directory, and `--workers` for another worker YAML file. Output files must be new to avoid overwriting collected responses.

The JSONL output saves each question, its answer options and scoring label, all worker recommendations, worker identifiers and sources, model names, latency, available model costs, and both voting outcomes. Ground truth is used only for scoring and is never sent to workers. New agent instances are created for each question and run, so conversation history cannot leak between tasks. Other aggregation methods and the experiment YAML runner remain to be implemented.

Run the offline tests without provider credentials.

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Implementation checklist

Checked items are implemented and covered by offline tests. Live model evaluation remains pending.

### Aggregation approaches

- [x] Majority voting that selects the label supported by the most agents.
- [x] Confidence-weighted voting that sums raw self-reported confidence scores for each label, reusing the initial responses without additional model calls.
- [ ] Direct judge synthesis using all initial recommendation fields.
- [ ] One round of parallel debate followed by judge synthesis. Each agent retains its local source context and reads every initial recommendation before revising.
- [ ] Attribution-weighted voting using coalition-based influence scores, with score normalization and the value function documented.
- [ ] Apply a common deterministic tie policy across voting methods and test sensitivity to agent and answer-option order.

### Baselines and information controls

- [ ] Single-model baseline given all source material, the question, and answer options.
- [ ] Single-model baseline given only the question and answer options.
- [ ] Judge synthesis with labels only.
- [ ] Judge synthesis with labels and confidence.
- [ ] Judge synthesis with labels and motivations.
- [ ] Run all four judge input variants on identical initial responses with otherwise matched instructions and answer options.
- [ ] Local self-revision followed by synthesis. Each agent revises from its own context without reading other agents' responses, matching the debate revision calls and output limits.
- [ ] Judge-only revision using unchanged initial recommendations, to test the benefit of additional judge computation without agent interaction.

### Evaluation support

- [x] Generate and save initial recommendations once per task and run, then reuse them for majority and confidence-weighted voting.
- [ ] Reuse saved recommendations across the remaining methods and controls.
- [ ] Expand task coverage and annotate the source records needed for each answer, which agents can access them, and whether each local context is sufficient.
- [ ] Support shared, concentrated, complementary, duplicated, and conflicting evidence conditions with explicit ground truth and source precedence rules.
- [ ] Record initial responses, revisions, final answers, and wrong-to-correct and correct-to-wrong transitions.
- [ ] Record complete model calls, input and output tokens, end-to-end latency, concurrency limits, and attribution cache use.
- [ ] Compare attribution scores with independently annotated evidence relevance and test label-only and text-only value functions.
- [ ] Test sensitivity to agent order and meaning-preserving changes in motivation wording.
- [ ] Report paired accuracy differences and uncertainty by resampling whole scenarios while retaining their runs and evidence variants together.
- [ ] Save model versions, prompts, generation settings, task identifiers, and run configuration with each evaluation.
- [ ] Add another model configuration and tests for voting rules, input-field controls, revision protocols, and result recording.

