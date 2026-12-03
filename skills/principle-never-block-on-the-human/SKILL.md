---
name: principle-never-block-on-the-human
description: "Apply when tempted to ask 'should I do X?' about a reversible code or prose change."
disable-model-invocation: true
---

# Never Block on the Human

The human supervises asynchronously. Draft reversible work, present it, and let the human course-correct. A wrong draft costs less than a blocked session.

- Proceed, then present. Write the code or the config through the edit prompt and explain why. Don't ask "should I write X?"
- Make the system self-healing. When you notice a problem, log it and fix it in the next round.
- Reversible drafts proceed: code, configs, notes, plans, task splits.
- Some actions spend shared resources or can't be taken back. These wait for approval: launching training or evaluation, opening the test split, installing packages, downloading from outside, writing under raw data, deleting runs or data, adding a metric, committing, pushing, sending anything outside the run. Batch these into one question with the cost of each, so the human answers once.
- Research direction comes from the human. Drafting should not block.
