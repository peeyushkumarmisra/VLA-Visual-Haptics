# 006: Count every broken episode, and keep going

**Date:** 25 Dec 2026

**In short:** a broken episode counts as a failure, is saved with its reason, and does not stop the
run.

## Context

I saw that a long run could stop early or report the wrong thing:

- If the policy program crashed or never started, the arm waited forever and refused every later
  episode.
- One timeout or one block falling off the table stopped the whole run.
- A leftover "done" message from the last episode could end the next one at once, as a false
  failure.
- Policy results went into the same folder as the expert's. The policy test then skipped every
  episode as "already done".
- A block lost during the swing could still fall into the right bin and count as a success.

## Decision

- Silent policy: after 10 s without an action, the episode fails as `POLICY_ACTION_TIMEOUT`,
  the arm goes home and the next episode starts (`policy_action_timeout`).
- Broken episode: it is saved as failed with its reason, and the run continues. Three in a row
  stop the run (`max_consecutive_faults`).
- Old messages: after a start request, "done" is ignored until the new episode has moved.
- Policy results: they go to their own folder, for example `eval_policy`. The mode is also
  saved in `meta.json`.
- Lost grip: if the expert's fingers close on nothing during the carry, the episode fails as
  `GRIP_LOST`, wherever the block lands.

## Alternatives

- Stop at the first broken episode: refused, because one bad block could end a long run.
- Skip broken episodes without saving them: refused, because the success rate would look better
  than it is.
- Judge only by the bin where the block lands: refused. In one test with fewer contact points,
  two lost blocks still fell into the right bin.

## Consequences

- A broken episode counts as a failure and stays visible. Read `failure_code` to see whether it was
  a technical fault or a wrong decision.
- One case is still open: if the simulator runs below 0.2 x real time for 45 s, the whole run stops
  and the current episode is not saved.
- I tested it with no policy program running. Three episodes failed cleanly, one after the other.
- `GRIP_LOST` does not see a block that turns while the fingers still hold it. The one block that
  tipped at 6 N was counted as a success, so tilt has to be checked separately.
