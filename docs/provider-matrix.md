# Providers and models

Choose the endpoint that matches your assessment and set the model name provided by your account. The installed backend checks request settings and sends the model name you selected. The provider determines model availability, access and pricing.

## Generative assessment

| Provider and endpoint | Live | Bulk-live | Provider Batch | Credential |
| --- | --- | --- | --- | --- |
| OpenAI `responses` | Yes | Yes | Yes | `OPENAI_API_KEY` |
| Anthropic `messages` | Yes | Yes | Yes | `ANTHROPIC_API_KEY` |
| Gemini Developer `models.generate_content` | Yes | Yes | Yes | `GEMINI_API_KEY` |
| OpenAI `chat.completions` | Yes | Yes | See the [standalone CLI contract](cli-spec.md#m5-pr3-openai-batch-dispatch) | `OPENAI_API_KEY` |
| Vertex AI `models.generate_content` | See the [Vertex setup](vertex.md) | See the [Vertex setup](vertex.md) | [Standalone regional BigQuery workflow](vertex.md#bigquery-resources-for-vertex-native-batch) | `JUDGMENTLLM_VERTEX_API_KEY` or Google Application Default Credentials, depending on the route |

Managed R Batch covers OpenAI Responses, Anthropic Messages and Gemini Developer. Vertex Batch uses the separate standalone workflow linked above. Together and local Ollama are available through existing pairwiseLLM interfaces where documented in its v1.6.0 guides. This table describes JudgmentLLM.

### Output and generation settings

Start with the settings in your R package's first assessment guide. An output token limit helps bound the size of a generated response. Reasoning effort, sampling and service tiers depend on the endpoint and model. Leave settings unset when you want the provider's defaults. Use an exact prepared-request preview to check which settings will be sent.

For native structured output, the generative endpoint receives a supported schema. Your R package can choose the default mechanism for OpenAI Responses and Anthropic Messages in all three modes and Gemini Developer in Batch. Gemini Developer also has a documented native projection for certain live and bulk-live shapes which need an explicit mechanism in the current R manifests. Available schema shapes depend on the route. For a rejected choice, check the mode, schema and model controls before preparing again. Tool support and account access are separate checks.

Explicit prompt caching is opt-in and depends on the route. See [cache settings and provider behavior](prompt-caching.md) before using it. For settings by provider, see [OpenAI](openai.md), [Anthropic](anthropic.md), [Gemini Developer](gemini.md), [Vertex](vertex.md), [reasoning](reasoning-controls.md), and [service tiers](service-tiers.md).

## Native Decisions

[Native Score and Choice](decisions-guide.md) have their own endpoints and supported question designs. They run through live and bulk-live where supported. They do not use generative output schemas or provider Batch.
