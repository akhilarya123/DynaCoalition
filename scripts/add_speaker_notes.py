"""Speaker notes for the lightning talk. Run after build_talk_deck.py."""
from pptx import Presentation

DECK = "DynaCoalition Lightning Talk.pptx"

NOTES = [
# 1 -----------------------------------------------------------------
"""[~10s]
DynaCoalition. The question is whether the team's own reward signal trains better
coalitions than geometry alone.

Don't read the subtitle aloud -- slide 2 says it in plain words.""",
# 2 -----------------------------------------------------------------
"""[~35s]  GOAL

Six robots, four packages, one goal zone. The packages have different weights, and a
heavy one does not move AT ALL unless enough robots push it together. So the team has
to split into right-sized groups.

Grouping agents already works -- VAST and GoMARL showed that. We are not re-testing it.
Our question is what should FORM the groups.

Two versions, identical in every other respect. In one, the team's reward shapes the
grouping. In the other, only which robots happen to be near each other does.

IF ASKED why not SMAC: slide 3.""",
# 3 -----------------------------------------------------------------
"""[~35s]  MDP

Cooperative, partially observed, shared reward -- each robot sees only its own state and
the two nearest packages, and acts on that alone.

Five discrete moves. Reward is shared: progress toward the goal plus a bonus per
delivery. 400-step episodes, packages respawn.

The reason we built our own task instead of using SMAC: this one hands us the ground
truth for free. We always know which package each robot is touching, so we can score
a learned grouping against the real one. SMAC and MPE cannot do that.

IF ASKED about partial observability: the agent network is a GRU, so it has memory.""",
# 4 -----------------------------------------------------------------
"""[~40s]  METHOD

One shared reward and six robots means the hard problem is credit assignment -- who
actually earned the reward.

QMIX is the standard answer: mix the individual values into a team value, with a
monotonicity constraint so each robot's own greedy action stays correct. That's what
keeps execution decentralised -- at test time no robot needs anyone else's values.

Our change is one step: group the robots first, pool each group's value, then mix.

Now point at the RED ARROW. Everything else in this diagram is identical between our
two versions. The only difference is whether the TD error is allowed to flow back and
train the grouping network, or is blocked by a stop-gradient.

That arrow is the whole experiment.""",
# 5 -----------------------------------------------------------------
"""[~30s]  EXPERIMENT DESIGN

S is the membership matrix: one row per robot, one column per coalition slot plus a
'background' slot for robots in no team. Every row sums to 1.

These are the REAL matrices from the trained models at 4 million steps.

Oracle is handed the truth -- crisp. Full learns it from reward -- smeared, nothing
above 0.5. Detached learns it from proximity -- sharp, but every row IDENTICAL.
Constant is told nothing.

Only the grouping differs. If grouping matters, these four have to separate.
""",
# 6 -----------------------------------------------------------------
"""[~20s]  RESULT 1 -- the registered comparison

This is the comparison the whole project was built around: reward-trained versus
proximity-trained grouping.

2.20 versus 2.12 deliveries per episode. A wash. The curves sit on top of each other
for four million steps.

It came out the same way on the earlier version of the task.

CAVEAT if pressed: single seed on this task; the earlier task had five seeds.""",
# 7 -----------------------------------------------------------------
"""[~20s]  RESULT 2 -- the controls

So we looked at the controls. This is the real finding.

The arm told NOTHING won -- 2.34. The arm handed the TRUE answer came fourth -- 2.16.
Flat QMIX, with no grouping machinery at all, tied the winner at 2.33.

The whole spread is 0.22 deliveries.
""",
# 8 -----------------------------------------------------------------
"""[~25s]  RESULT 3 -- why

Numbers on the boxes are how many robots are needed to move them. Best of 32 episodes.

Oracle splits into 2.4 teams at a time. Full collapses to 1.4 -- nearly everyone in one
group. That IS the swarm. Constant is grey throughout: no team to show.

All three deliver the same. Full's match with the true grouping is 0.18; a matrix with
no information scores 0.14. Training walks AWAY from the real grouping.
""",
# 9 -----------------------------------------------------------------
"""[~45s]  CHALLENGES

The hard part wasn't the learning. It was building a task that actually needs teams.

ONE: the robots swarmed, and they were right to. Friction is a fixed drag, so every
extra robot pushing is worth MORE than the last. Piling on was optimal.

TWO: there was no real minimum crew. VMAS friction resists motion but never holds a
package still, so one robot could inch a heavy one home. We added static friction --
below its crew, a package doesn't move at all.

THREE: then plain QMIX solved it anyway, because paying 1 per package makes heavy ones
a trap worth ignoring. We switched to paying by weight.

So we stopped guessing, and built a gate that scores how much grouping could possibly
matter -- before training anything. It rejected three designs in minutes.
""",
# 10 ----------------------------------------------------------------
"""[~40s]  WHAT IT MEANS

Grouping didn't matter here, and we can say why.

Extra robots are FREE. Once a crew clears the threshold, over-committing costs nothing,
so only group SIZE matters -- never which robots. A constant matrix gets size for free.
That's the null in one sentence.

One limitation, stated straight: CoalitionMix carries 1.89 times QMIX's parameters and
we did not size-match. Any architecture advantage is confounded.

Next: VMAS 'discovery'. Targets need k robots at once and VANISH when taken, so
over-committing finally costs something. Our gate scores it 4.25 and 1.65 against our
best task's 2.05 and 1.45.

IF ASKED 'would more training fix it?': several arms were still climbing at 4M, so the
absolute numbers aren't converged. But the oracle is HANDED perfect grouping and still
loses -- that bounds what grouping can be worth at any budget.
""",
]

prs = Presentation(DECK)
assert len(prs.slides._sldIdLst) == len(NOTES), f"{len(prs.slides._sldIdLst)} slides vs {len(NOTES)} notes"
for s, txt in zip(prs.slides, NOTES):
    s.notes_slide.notes_text_frame.text = txt.strip()
prs.save(DECK)
print(f"added speaker notes to {len(NOTES)} slides")
