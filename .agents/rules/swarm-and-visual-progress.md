# Swarm Anti-Stall & Periodic Visual Progress

## 1. Swarm Anti-Stall Guardrails

Whenever running a multi-worker or multi-wave `/swarm` session as coordinator in Vectis:

1. **Always run active stall detection**:
   - For multi-wave or long-running swarms (>5 minutes), either spawn a lightweight `monitor` worker (using the `swarm_monitor` skill on `model: "flash"`) OR arm a 2–3 minute `schedule(DurationSeconds=180, TimerCondition="any")` watchdog before every `swarm_wait`.
   - When the watchdog fires, inspect `swarm(action="status")` and `read_board`, immediately wake any worker stuck in `waiting` without a `[done]` post to `@coordinator`.
2. **Enforce the "no mid-task parking" contract in every worker brief**:
   - Explicitly instruct every worker: after posting an interim handoff/status message to a sibling, **continue working in the same turn** — never end the turn or call `swarm_wait` unless genuinely blocked.
   - Explicitly instruct every worker: **do not stop or park until you have posted `[done]` (or `[blocked]`) to `@coordinator`**.
3. **Lock shared interfaces upfront**:
   - When parallel workers share cross-crate or cross-module contracts, commit or lock the public API signatures first before fanning out implementation workers, minimizing mid-task handoff waits.

## 2. Periodic Visual Progress & Render Showcases

During long-running, multi-wave, or rendering/UI tasks in Vectis:

1. **Report visually at every major milestone** (e.g., wave completion, first runnable render, final verification) instead of leaving long silent stretches or plain-text-only logs.
2. When `ORCA_CHAT_SCRATCH_DIR` is available, use `orca-chat-visuals` inline HTML reports with concise metrics, comparison visuals, and **real rendered/UI screenshots** (copied into `ORCA_CHAT_SCRATCH_DIR` as reasonably sized PNG/JPEG) whenever visual outputs exist.
3. For graphics/UI workers inside `/swarm`, instruct them to capture and flag key before/after screenshots (`Screenshot: <path> | ...` per `swarm_pane`) so both the Swarm Overview and chat updates show tangible visual progress.
