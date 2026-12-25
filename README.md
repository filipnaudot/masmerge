# MASMerge - Multi-Agent System Evidence Merging

## Implementation checklist

The repository currently contains the package scaffold and datasets. The approaches below remain to be implemented.

### Aggregation approaches

- [ ] Majority voting that selects the label supported by the most agents.
- [ ] Confidence-weighted voting that sums raw self-reported confidence scores for each label, reusing the initial responses without additional model calls.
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

- [ ] Generate and save initial recommendations once per task and run, then reuse them across applicable methods and controls.
- [ ] Expand task coverage and annotate the source records needed for each answer, which agents can access them, and whether each local context is sufficient.
- [ ] Support shared, concentrated, complementary, duplicated, and conflicting evidence conditions with explicit ground truth and source precedence rules.
- [ ] Record initial responses, revisions, final answers, and wrong-to-correct and correct-to-wrong transitions.
- [ ] Record complete model calls, input and output tokens, end-to-end latency, concurrency limits, and attribution cache use.
- [ ] Compare attribution scores with independently annotated evidence relevance and test label-only and text-only value functions.
- [ ] Test sensitivity to agent order and meaning-preserving changes in motivation wording.
- [ ] Report paired accuracy differences and uncertainty by resampling whole scenarios while retaining their runs and evidence variants together.
- [ ] Save model versions, prompts, generation settings, task identifiers, and run configuration with each evaluation.
- [ ] Add another model configuration and tests for voting rules, input-field controls, revision protocols, and result recording.

