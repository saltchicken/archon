1. Audit the provider contract and reference implementations
  - Inspect `packages/provider-contract/src/agent-provider.ts`, `events.ts`, `result.ts`, and `capabilities.ts`
  - Review `packages/providers/src/claude/` and `packages/providers/src/codex/` for registration and error-mapping conventions
2. Scaffold the OpenAI provider module
  - Create `packages/providers/src/openai/` with `provider.ts`, `capabilities.ts`, `config.ts`, and `registration.ts`
  - Add the `openai` SDK dependency in `packages/providers/package.json`
3. Define capabilities and configuration schema
  - Declare the `ProviderDescriptor`, supported features, and default model catalog in `packages/providers/src/openai/capabilities.ts`
  - Support `apiKey`, custom `baseURL`, model selection, and reasoning/effort options in `packages/providers/src/openai/config.ts`
4. Implement credential checks and auth resolution
  - Implement `checkCredential` and `resolveCredentialModel` using `OPENAI_API_KEY` and Archon's credential store
  - Register OpenAI in `packages/core/src/credentials/catalog.ts` for preflight and `archon doctor` checks
5. Implement `IAgentProvider` streaming and turn lifecycle
  - Implement `sendQuery` in `packages/providers/src/openai/provider.ts` yielding `ProviderEvent` chunks (`agent_message_chunk`, `tool_call`, `tool_call_update`, `session`, `result`, `settled`)
  - Coalesce text deltas at block, tool, and turn boundaries and emit `continuesPreviousBlock: true` after mid-block warnings
  - Assign a unique `toolCallId` per call, truncate outputs via `truncateToolOutput`, and close aborted calls as `cancelled`
  - Map OpenAI SDK errors to contract failure classes and avoid internal retries so the workflow engine owns retry policy
6. Wire provider registration and plugin entrypoint
  - Export `registerOpenaiProvider` in `packages/providers/src/openai/registration.ts` and hook it into `packages/providers/src/registry.ts`
  - Add a `serveProvider` binary entrypoint if shipping as a separate provider plugin
7. Expose OpenAI in CLI and Web UI surfaces
  - Verify `archon setup`, `archon doctor`, and workflow YAML `provider: openai` validation recognize the new provider
  - Add OpenAI to the Web UI provider selector and provider auth settings panel
8. Add unit and conformance tests
  - Add unit tests in `packages/providers/src/openai/` for streaming, tool execution, abort handling, and error classification
  - Run `packages/provider-contract/src/conformance.ts` checks (`checkBackgroundSettle`, `checkCredentialStatuses`) against the OpenAI provider
  - Run `bun test` and `bun run typecheck` and confirm all suites pass
