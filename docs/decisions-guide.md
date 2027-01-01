# Native Score and Choice

Native Decisions APIs answer typed questions. **Score** selects a rubric level for one response. **Choice** selects a winner between responses. Use them when you want the provider's decision fields and your assessment fits the endpoint's question and response limits. For an assessment that asks the model to explain a score or follow a generative output schema, use a [generative route](provider-matrix.md).

| Provider | Endpoint and example model | Execution |
| --- | --- | --- |
| OpenAI | `decisions` with `gpt-6-luna` | Live and bulk-live on supported designs |
| Gemini Developer | `decisions` with `gemini-decision-1` | Live and bulk-live on supported designs |
| TypeSafe Jev | `systemone` with `jev-1.14.0` | Live and bulk-live on supported designs |

Start with independent questions. Group questions only where your provider and design support grouping. Each question still has its own result, even when several questions share one physical request. Generative reasoning, sampling, explanations and structured-output settings do not apply to these routes. Native Decisions does not offer provider Batch.

Preserve the reported category or winner. Where available, a category distribution, provider confidence and a score computed from category probabilities are different quantities. OpenAI and Jev can report confidence derived on the provider side from outcome probabilities. Gemini Decisions uses its own reported confidence field. Keep absent fields missing and use the validation and coverage results to check missing or invalid provider responses. Provider confidence alone does not establish assessment accuracy.

See the [OpenAI](openai-decisions.md), [Gemini Developer](gemini-decisions.md) and [TypeSafe Jev](typesafe-decisions.md) references for exact field definitions and supported shapes. Follow [saved-run recovery](public-execution.md#check-progress-and-reopen-the-original-run) if a session ends.
