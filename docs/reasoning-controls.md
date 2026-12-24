# Typed reasoning controls

RunSpec V3 accepts optional `generation.reasoning.effort` and
`generation.reasoning.mode`. `ReasoningSpec` is frozen and rejects unknown keys,
values and scalar conversions. Absent, null and empty reasoning objects mean no
requested control. The string `none` is an explicit effort; it is not null.

```yaml
generation:
  max_output_tokens: 8192
  reasoning:
    effort: none
```

The existing `temperature`, `top_p` and `max_output_tokens` fields keep their
numeric types and omission rules. New reasoning controls require schema version
3. V1/V2 configurations, omitted-control serialized bytes and historical sealed
requests keep their original identities. Every explicit control enters the
generation digest, logical request context, configuration and exact physical
payload. Changing a control cannot resume or retry the original sealed request.

## Provider controls and evidence

| Provider/route | Typed effort to wire | Mode to wire |
|---|---|---|
| OpenAI Responses, openai 3.42.1 | `reasoning.effort` | `reasoning.mode` |
| Anthropic Messages API 2026-10-21, anthropic 2.3.0 | `output_config.effort` | `thinking.type` |
| Gemini Developer GenerateContent v1beta, google-genai 2.34.0 | `thinking_config.thinking_level` to `generationConfig.thinkingConfig.thinking_level` | Unsupported |

The canonical Gemini REST spelling is `thinkingLevel`. The pinned SDK's typed
`ThinkingConfig` retains the original proto spelling `thinking_level` inside
`thinkingConfig`. The HTTP guard commits the actual SDK bytes, without rewriting
the request or injecting provider JSON. Both names are recorded in control
evidence. [ProtoJSON accepts original and lower-camel field names](https://protobuf.dev/programming-guides/json/#field-names-as-json-keys);
this representation and SDK-byte evidence do not establish serving acceptance.

The implementation records exact documented/fixture-tested control facts for
the six Issue #39 models. Facts bind provider/model/route, pinned SDK/API,
mechanism, declared account and requested tier. They do not authenticate the
account, establish entitlement or promote production native qualification.
Unknown model IDs remain permitted; explicit reasoning with unknown support
fails preflight. OpenAI Chat, Vertex and other routes inherit no reasoning
support from these records.

| Exact model | Documented omitted default | Study contrast |
|---|---|---|
| `gpt-6-luna` | medium / standard | effort `none`, mode omitted |
| `gpt-6.1-terra` | medium / standard | effort `none`, mode omitted |
| `claude-haiku-5-5` | medium / adaptive | effort `low`, mode omitted |
| `claude-sonnet-5-5` | high / adaptive | effort `low`, mode omitted |
| `gemini-3.5-flash-lite` | minimal | effort `high` (SDK `HIGH`) |
| `gemini-3.8-flash` | medium | effort `low` (SDK `LOW`) |

Defaults are dated documentation metadata, never inserted into omitted requests.
The effort labels are not a cross-provider measurement scale. OpenAI Pro mode,
Anthropic disabled thinking and between-tools thinking are separate mode controls.
Between-tools and Gemini minimal/low thinking do not mean full reasoning off.
Haiku disabled and Sonnet between-tools require effort high or below.

On the two OpenAI models, explicit sampling requires effort `none`; omitted
effort uses the documented medium default and cannot enable custom sampling.
Anthropic's current API rejects explicit sampling at every thinking mode. Gemini
retains its numeric bounds; its guidance discourages changing default temperature.
The separate temperature proposal uses only the eligible OpenAI models, explicit
effort `none`, and omitted versus `temperature: 0.2`, with top-p omitted.

References reviewed 2026-11-13:
[OpenAI model defaults](https://developers.openai.com/api/docs/models/gpt-6-luna),
[Terra](https://developers.openai.com/api/docs/models/gpt-6.1-terra),
[reasoning](https://developers.openai.com/api/docs/guides/reasoning),
[sampling restrictions](https://developers.openai.com/api/docs/guides/latest-model),
[Anthropic effort](https://platform.claude.com/docs/en/build-with-claude/effort),
[thinking modes](https://platform.claude.com/docs/en/build-with-claude/thinking),
[Messages](https://platform.claude.com/docs/en/api/messages/create),
[Gemini GenerateContent thinking](https://ai.google.dev/gemini-api/docs/thinking?generate-content=true).

## Commitments, privacy and qualification

An optional `ReasoningPolicyV1` freezes requested intent and exact control facts
in the existing output commitment; its digest is already bound by the physical
transport receipt. Omission serializes without this record. V1 interpretation
and SDK mapping are frozen; a future interpretation needs a new policy version.
Anthropic effort merges with its native schema format. Gemini receives a typed
SDK thinking configuration. Final HTTP bytes must equal the sealed payload.

Production native profiles need a separately reviewed control scope for every
explicit reasoning or sampling override. The scope binds effort/mode or their
omission, exact temperature/top-p values or omission, account, tier and demonstrated
assessment features. A sampling-only scope leaves reasoning absent; it does not
invent an explicit effort. Truly omitted controls and output-cap-only settings
retain default qualification behavior. Historical native profiles authorize no
new explicit effort or sampling combination. This implementation installs no scopes.
Offline source-bound candidate preparation grants no execution authority.

### OpenAI Responses native Batch preparation (#114, #132)

Offline V3 `batch_native` preparation with OpenAI SDK 3.42.1 covers exact
`gpt-6-luna` and `gpt-6.1-terra` Responses requests using the strict
`openai.responses.text.format` projection. Both rubric scoring and comparative
judgment have verified wire coverage for omitted effort and explicit `none`,
`low`, `medium`, `high`, `xhigh`, and `max`. The shared policy also maps explicit
`standard` and `pro` to `reasoning.mode`. Manifest generation settings and the
reconstructed output commitment record the exact request and its capability
facts. The Batch member seals the exact `/v1/responses` JSONL row, including the
schema and any requested `reasoning.effort` or `reasoning.mode`. Explicit
`medium` has a different request identity from omission even though `medium`
is the documented default.

Comparative preparation retains #39's independent, cache-OFF forced choice
with ties and explanations disabled and sampling omitted. The zero-shot
prompts, task IDs and `essay_01`/`essay_02` presentation mapping stay stable
across efforts. Synthetic response screening preserves reported reasoning
tokens, including zero, as part of output usage, and missing counts stay
unknown. Rubric explanations remain assessment content. Private reasoning
items are excluded from retained response evidence.

Use `validate` for field-level diagnostics for unsupported effort and mode
values. `batch prepare` rejects invalid settings using its safe diagnostic.

The bounded Responses study approval accepts these exact sealed reasoning
controls for direct rubric runs with cache OFF and an explicit
`max_output_tokens`. Sampling stays outside this approval. Installed offline
acceptance exercises approval, one upload and create, and recovery from the
original receipt for both models. Exact Batch serving acceptance remains open.
[Direct rubric study approval](native-batch.md#openai-responses-study-approval)

Comparative approval admits these same sealed reasoning controls with an
explicit output cap and the separate owner consent for charges and retention.
Receipt-backed status refresh, collection and resume require the original
keyring approval. Earlier cap-only approvals retain their original read scope.
Comparative scientific retry and remote cancellation remain disabled.
[Comparative preparation](native-batch.md#openai-responses-native-comparative-preparation) ·
[Comparative admission](native-batch.md#openai-responses-comparative-admission) ·
[Receipt-backed comparative collection](native-batch.md#receipt-backed-comparative-collection)

### Anthropic Messages native Batch preparation (#114, #112)

Offline V3 native-schema Batch preparation on `claude-haiku-5-5` and
`claude-sonnet-5-5` uses the Messages controls above. Each supplied effort
(`low`, `medium`, `high`, `xhigh`, or `max`) is sealed as
`output_config.effort` alongside `output_config.format`. Explicit
`mode: adaptive` seals `thinking.type: adaptive`. Omitted fields stay absent.
The output commitment retains explicit intent in `ReasoningPolicyV1`. The
sealed Batch capabilities list `adaptive` as the sole explicit mode.
The output commitment's context and selection authority must agree on Batch
identity before reasoning evidence is validated.
Seals with omitted reasoning leave reasoning capability evidence absent.
Haiku's documented default is `medium` and Sonnet's is `high`.
The private wire probe and live Messages have separate mode contracts.

The pinned SDK mock POST verifies the reconstructed request bytes for the
rubric layouts and winner-only comparative scope. The ordinary Haiku and
Sonnet rubric and comparative routes send the sealed controls
under their respective bounds. The private carrier approvals still require
omitted reasoning and native output ordered together. Independent serving
evidence is pending for the exact model, SDK/API, account, tier, and output
scope. [Ordinary Haiku Batch](native-batch.md#ordinary-haiku-submission-and-collection) ·
[Ordinary Sonnet Batch](native-batch.md#ordinary-sonnet-submission-and-collection) ·
[Ordinary comparative Batch](native-batch.md#ordinary-comparative-submission-and-collection)

## Shared qualification and retention rules

For ordinary OpenAI Responses live and bulk-live, the pinned SDK's supported
sampling fields can be validated and sealed with an otherwise eligible explicit
cache layout when reasoning is omitted. Known model-specific combinations
still apply. Request-shape validation leaves serving acceptance to the provider.
The pinned Anthropic Messages API version removes sampling controls for all
models, including native Batch with or without a cache marker. An explicit
output cap can still be sealed independently of reasoning.
[Anthropic API version history](https://platform.claude.com/docs/en/api/versioning#version-history)

Documented reasoning syntax may fill unknown generation facts, but cannot widen
reviewed numeric constraints. Capability augmentation intersects output/sampling
bounds, preserves explicit unsupported settings and incompatible combinations,
and leaves the original reviewed capability record unchanged.

Private reasoning text, summaries and signatures are not retained. Reported
reasoning/thought token counters remain usage metadata, with missing values
unknown. Assessment explanations remain ordinary rubric outputs. Normalized
result/CSV/R columns do not change; generation/provenance records retain safe
requested-control metadata. The existing strict R generation gate consumes
separately persisted Python-produced omission/effort/temperature records.

PR2-A uses Standard verification, strict R, historical fixtures and applicable
resource, durability and native platform
functional acceptance are required. Offline fixtures use synthetic keys and
mock HTTP; no live call or qualification is authorized.
