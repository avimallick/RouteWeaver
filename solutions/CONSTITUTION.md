## Project Constitution

### Objective
Build an agentic routing pipeline that uses LLM calls at routing time to select the best `(model_key, deployment)` for each user query.

### Non-Goals
- No training, profiling, or offline optimization.
- No modifications outside `solutions/` and `notebooks/`.
- No non-LLM classifiers in the routing path.

### Pipeline Invariants
- Each step is an LLM call with structured output.
- Required steps: intent classification, mission criticality, latency criticality, final routing decision.
- Final decision combines all prior signals; no shortcuts.

### Model & Deployment Rules
- Edge deployment is allowed only for SMALL tier models.
- Cloud deployment can use any tier.
- Routing agents themselves must use SMALL tier models.

### Decision Policy (Baseline)
- High mission + low latency: LARGE or REASONING on cloud.
- High mission + high latency: MEDIUM on cloud.
- Low mission + high latency: SMALL on edge.
- Low mission + low latency: SMALL on edge.
- If mission or latency is ambiguous, favor higher quality for mission-critical intents.

### Prompting Standards
- Use explicit instructions for structured output.
- Include clear definitions for each score.
- Require brief reasoning strings to support interpretability.

### Evaluation Standards
- Compare against NaiveRouter and StaticRouter.
- Report quality, latency, cost, and routing overhead.
- Include per-category breakdowns and trace examples.

### Change Control
- All work confined to `solutions/` and `notebooks/`.
- Prompts and thresholds must be embedded in code for reproducibility.
