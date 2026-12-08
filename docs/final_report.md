# Final Report: MoE as a Multi-Agent System

## 1. Recap of the milestone

A Mixture-of-Experts (MoE) model is made of many small "expert" networks, and for every word a
small **router** picks a few experts to process it. Our idea is to give each of three coding roles
(**Planner**, **Programmer** and **Tester**) its own **team** of experts inside one model, so that
one model behaves like a team of agents.

At the milestone we had done this for one model, **EMO**. We trained a "teams" model, in which each
role may only use its own experts, and a **control** model trained the same way but with no
teams. The main result was that **the Tester got clearly better with its own experts**: 45–48% of
problems got a valid, correct new test, compared with about 35% for the control.

Since then, we have:

1. Let the model **write its own plan** instead of being given the official one.
2. Added a **bug-fixing** benchmark (HumanEvalFix).
3. Tested whether the idea **works on a second, normally trained MoE model, OLMoE**, and tried
   three ways to make it work better there.
4. Trained the EMO **Programmer for longer**, on its own.
5. Looked at **why the Programmer fails**, and fixed a scoring problem this uncovered.

## 2. How we measure results

**Programmer** (writing code):

- **Codeforces:** share of 139 easy held-out Codeforces problems (rated 1200 or below) that the
  Programmer solves, checked against the official tests.
- **HumanEval:** share of 164 standard short Python problems where the Programmer writes a working
  function.
- **HumanEvalFix:** share of 164 small Python functions, each with one bug, that the model fixes.

**Tester** (writing tests):

- **Tester score:** share of the same 139 Codeforces problems where the Tester writes at least one
  new test (not copied from the problem statement) whose input is legal for the problem and whose
  expected output is correct.

**Other details:**

- **Official plan vs own plan:** on Codeforces, the model is either given the official plan (the
  editorial) and writes the code and tests, or it writes its own plan first and then the code and
  tests.
- **Prediction loss:** how well the model predicts held-out plans, code and tests. **Lower is
  better.** Losses can only be compared within one model, not between EMO and OLMoE.
- **"Locked" and "free":** a teams model can be run *locked*, where each role may only use its own
  team, or *free*, where the router may pick any expert. On Codeforces the teams models run locked;
  on HumanEval and HumanEvalFix they run free. Control and original models have no teams, so they
  always run free.
- **Answers that never stop:** some models keep writing after finishing a function, often repeating
  the same comment line until they run out of space, which breaks code that was otherwise finished.
  For HumanEval and HumanEvalFix we trim this run-on text the same way for every model before
  scoring (Section 6 explains why it happens). All HumanEval and HumanEvalFix numbers in this report
  are after this trimming.
- Each model gets **one try per problem.**

## 3. EMO results

### 3.1 Programmer

| Model | Codeforces, official plan | Codeforces, own plan | HumanEval | HumanEvalFix |
|---|---|---|---|---|
| Original EMO | 0.0% | 0.0% | 10.4% | 2.4% |
| Control, 12/12 | 5.0% | 0.0% | 10.4% | 0.0% |
| Teams, 12/12 | 2.9% | 0.7% | 12.8% | 1.2% |
| Control, 6/18 | 5.8% | 1.4% | 10.4% | 0.0% |
| Teams, 6/18 | 4.3% | 1.4% | 11.6% | 4.3% |

- **Teams do not hurt the Programmer, and may help it a little.** The teams models solve 2–3 fewer
  Codeforces problems than their controls, but 2–4 more HumanEval problems and a few more
  HumanEvalFix bugs. All of these gaps are only a few problems.
- **With its own plan, the Programmer almost stops solving Codeforces problems** (0–2 of 139),
  whether or not it has a team.
- **Bug fixing is very hard for every model.** No EMO model fixes more than 7 of 164 bugs. Most of
  the time the model returns the buggy function unchanged. The teams model does this less often than the
  control (113 times vs 139 for 6/18).
- **The original EMO solves no Codeforces problems** because its code always breaks Python's
  indentation rules. Fine-tuning fixes this.

### 3.2 Tester

The Tester is only scored on the 139 Codeforces problems. HumanEval and HumanEvalFix only ask for
code, so they have no Tester step.

| Model | Codeforces, official plan | Codeforces, own plan |
|---|---|---|
| Original EMO | 1.4% | 0.0% |
| Control, 12/12 | 34.5% | 36.0% |
| Teams, 12/12 | **44.6%** | 37.4% |
| Control, 6/18 | 35.3% | 34.5% |
| Teams, 6/18 | **48.2%** | **41.0%** |

- **With the official plan, the Tester is 10–13 points better with its own experts.** This is the
  clearest result of the project, and it holds for both team sizes.
- **With the model's own plan, the gap shrinks.** The 6/18 teams model is still about 6 points ahead
  of its control; the 12/12 teams model is about level. The controls barely change when they write
  their own plan, but the teams models drop, so the teams Tester seems to **lean on a good plan**.
- The model's own plans are much worse than the official ones. Many repeat themselves or run out of
  space (35–47% of plans hit the length limit). **The Planner is the role that most needs
  improving.**

### 3.3 Training the Programmer for longer

The Programmer was trained for 2 passes (epochs) over 1,694 training problems. To see whether more
training helps, we took the 6/18 models and trained them for **2 more epochs on the code only**:

- Only the add-on weights on the **Programmer's 18 private experts** per layer were trained. The
  routers and the Planner's and Tester's experts stayed as they were. The control trained the same
  18 experts.
- The training also taught the model to **end its code** properly (Section 6).

| Model | Programmer, Codeforces | Programmer, HumanEval | Programmer, HumanEvalFix | Tester, Codeforces |
|---|---|---|---|---|
| Control, 6/18 | 5.8% → 5.0% | 10.4% → 10.4% | 0.0% → 1.2% | 35.3% → 34.5% |
| Teams, 6/18 | 4.3% → 4.3% | 11.6% → 11.6% | 4.3% → 4.3% | 48.2% → 44.6% |

(Before → after the 2 extra epochs. Codeforces with the official plan.)

- **The extra training did not help.** The scores barely moved.
- The prediction loss on the **training** code kept falling (from about 1.0–1.1 to 0.9), but the
  loss on **held-out** code stayed the same (0.98). The model memorized the training solutions instead of
  getting better at new problems.
- The model did learn to end its code, and slightly more programs passed some (but not all) of
  their tests.
- **More training on the same problems is not the way to improve the Programmer.** New training data
  (more problems, or several solutions per problem) is more promising.

## 4. Does the idea work on a normally trained MoE? (OLMoE)

EMO was trained from the start in a way that encourages its experts to form separate groups. Most
MoE models are not trained that way. To see whether our idea only works on EMO, we repeated the
experiment on **OLMoE (1B active / 7B total parameters)**, a standard MoE model.

| | EMO | OLMoE |
|---|---|---|
| Experts per layer | 127 + 1 shared | 64 |
| Experts used per word | 7 + 1 shared | 8 |
| Trained to form expert groups? | Yes | No |

We used the same data, the same held-out problems and the same training recipe as for EMO.

### 4.1 First check: can OLMoE's roles be squeezed into teams?

Before training, we measured how much worse the **original** model gets when each role is only
allowed to use the experts it already uses most. The table shows the **increase** in prediction
loss (smaller means the role fits more easily into a team).

| Role | EMO, 25% of experts | OLMoE, 25% of experts | OLMoE, 50% of experts |
|---|---|---|---|
| Planner | +0.03 | +2.43 | +0.34 |
| Programmer | +0.00 | +1.00 | +0.09 |
| Tester | +0.00 | +0.58 | +0.05 |

- **EMO loses almost nothing** when each role is cut down to a quarter of its experts.
- **OLMoE loses a lot.** Even with half of its experts, the Planner gets noticeably worse.
- OLMoE's roles do use different, stable groups of experts, but these groups seem to follow the
  **kind of text** (plain English, code, or lists of numbers) more than the job being done.

So we tried two team sizes on OLMoE: the same small size as EMO, and a larger one that gives each
role half the model.

| Version | Shared experts | Private experts per role | Experts each role can use |
|---|---|---|---|
| 4/12 | 4 | 12 | 16 of 64 (25%) |
| 20/12 | 20 | 12 | 32 of 64 (50%) |

### 4.2 Three attempts to make teams work on OLMoE

When the first OLMoE teams models did worse than their controls (Section 4.3), we kept the larger
20/12 size and changed one thing at a time:

1. **Random teams:** each role gets a random set of experts of the same size, instead of the
   experts it already uses most. This tests whether our way of picking teams matters.
2. **Easing in the teams:** instead of forcing the teams from the first training step, the pull
   toward each role's team grows slowly over the first half of training, and the hard lock is only
   switched on for the last quarter.
3. **Easing in, with add-on weights on every expert:** the add-on weights go on all 64 experts and
   are 4 times larger, so more of the model can adapt. A matching control is trained the same way.

### 4.3 OLMoE results

**Programmer:**

| Model | Codeforces, official plan | Codeforces, own plan | HumanEval | HumanEvalFix |
|---|---|---|---|---|
| Original OLMoE | 0.0% | 0.0% | 13.4% | 3.7% |
| Control, 4/12 | 5.0% | 0.0% | 11.6% | 3.7% |
| Teams, 4/12 | 0.0% | 0.0% | 6.1% | 4.3% |
| Control, 20/12 | 3.6% | 0.0% | 13.4% | 3.0% |
| Teams, 20/12 | 4.3% | 0.7% | 11.6% | 4.9% |
| Random teams, 20/12 | 1.4% | 0.0% | 0.0% | 0.0% |
| Eased-in teams, 20/12 | 2.9% | 0.0% | 12.8% | 5.5% |
| Control, all experts | 3.6% | 0.7% | 12.8% | 1.8% |
| Eased-in teams, all experts | 3.6% | 0.7% | 12.2% | 3.7% |

**Tester (Codeforces only):**

| Model | Codeforces, official plan | Codeforces, own plan |
|---|---|---|
| Original OLMoE | 2.9% | 2.9% |
| Control, 4/12 | 43.9% | 40.3% |
| Teams, 4/12 | 32.4% | 28.1% |
| Control, 20/12 | 49.6% | 37.4% |
| Teams, 20/12 | 40.3% | 35.3% |
| Random teams, 20/12 | 18.0% | 23.0% |
| Eased-in teams, 20/12 | 50.4% | 42.4% |
| Control, all experts | 46.0% | 43.2% |
| Eased-in teams, all experts | 47.5% | 48.2% |

**Prediction loss on held-out problems:**

| Model | Prediction loss |
|---|---|
| Control, 4/12 / 20/12 | 1.204 / 1.205 |
| Teams, 4/12 | 1.431 |
| Teams, 20/12 | 1.278 |
| Random teams | 1.496 |
| Eased-in teams | 1.261 |
| Control, all experts | 1.217 |
| Eased-in teams, all experts | 1.262 |

What this shows:

- **On OLMoE, teams do not help.** With teams from the start, the Tester is 9–12 points worse than
  the control, and the Programmer is worse on HumanEval. The small 4/12 teams hurt most: the
  Programmer solves no Codeforces problems, and its HumanEval score halves.
- **How the teams are picked matters a lot.** Random teams break the model almost completely
  (Tester 18%, HumanEval 0%).
- **Easing in the teams removes most of the damage.** The eased-in Tester matches the control with
  the official plan (50.4% vs 49.6%) and is ahead with its own plan (42.4% vs 37.4%). The
  Programmer is close to the control on HumanEval and slightly ahead on HumanEvalFix. But it does
  not beat the control clearly, as the teams did on EMO.
- **Training more of the model does not change the picture.** With add-on weights on every expert,
  the teams model and its control score about the same on everything. The teams stay well
  separated (each role sends 93–98% of its routing to its own team), but the separation does not
  improve the results.
- **With its own plan,** OLMoE's Tester score drops by up to 12 points. Unlike on EMO, the teams
  models drop about as much as or less than their controls. The Programmer, as on EMO, solves
  almost nothing (0–1 of 139).

This matches the first check: OLMoE's experts are not organized in a way that can be split by
role, so forcing teams onto it hurts, and easing them in at best matches normal training.

## 5. Summary across all results

| | EMO | OLMoE |
|---|---|---|
| Tester, Codeforces, official plan | **Teams 10–13 points better** | Teams worse, or equal when eased in |
| Tester, Codeforces, own plan | Teams 1–7 points better | Teams worse, or about 5 points better when eased in |
| Programmer, Codeforces | Teams 1–3 problems behind | About the same (worse for small teams) |
| Programmer, HumanEval | Teams 2–4 problems ahead | Teams slightly behind |
| HumanEvalFix | Teams a few bugs ahead | Teams a few bugs ahead |

On EMO, the teams models are ahead or level on almost every measure except the Programmer on
Codeforces, and the Tester gain is large. On OLMoE, the teams at best match the control.

## 6. Why the Programmer fails

We looked at every failed Codeforces program to see whether the models get the problem wrong or
have trouble with formatting or with ending the answer.

| Model | Solved | Never stopped (cut off or repeating) | Crashed | Ran but gave a wrong answer |
|---|---|---|---|---|
| EMO controls and teams | 4–8 | 12–20 | 18–25 | 92–98 |
| OLMoE controls and teams | 0–7 | 93–114 | 2–7 | 16–40 |

(Number of problems out of 139. Invalid Python that did finish is rare: 0–2 per model.)

- **EMO mostly gets the algorithm wrong.** About 70% of problems end in a program that reads the
  input correctly and prints in the right format, but uses the wrong method. Formatting mistakes
  (such as "Yes" instead of "YES") almost never happen.
- **OLMoE mostly does not know when to stop.** For 67–82% of problems it keeps writing after the
  program is done, repeating lines of code or comments until it runs out of space. So OLMoE's
  Codeforces Programmer scores mostly measure whether it stops, not whether it can solve the
  problem.
- **The cause is in our training setup.** In each training document, the heading that comes after
  the code ("Test cases:") was not part of what the model learned to predict. Nothing taught the
  model to finish its code and move on. EMO stops anyway, out of habit from its original training;
  OLMoE does not.
- **This also affected HumanEval.** The EMO controls often kept writing comments inside the
  function until they ran out of space (55–83 times, compared with 9 times for the original EMO).
  Before trimming, this made the controls look worse than the original EMO (8–9% vs 10.4%), and it
  made the teams' HumanEval lead over the controls look larger than it is. The milestone reported
  that lead; after trimming it is 2–4 problems. With the run-on text trimmed, every EMO control
  scores exactly the same as the original EMO (10.4%).

## 7. Takeaways

1. **Role teams help the Tester on EMO.** With its own experts, the Tester writes a valid, correct
   test for 10–13 points more problems than the control.
2. **Teams do not hurt the Programmer on EMO.** It is slightly behind on Codeforces and slightly
   ahead on HumanEval and HumanEvalFix.
3. **Teams do not help on OLMoE.** The reason seems to be how the base model was trained: EMO's
   experts already form groups that can be split by role at almost no cost, while OLMoE's do not,
   and fine-tuning does not create that structure.
4. **How the teams are picked matters.** Teams picked from the model's own routing work far better
   than random teams, and **easing them in** removes most of the damage on OLMoE.
5. **Planning is the weakest link.** When the model writes its own plan, the Programmer solves
   almost nothing and the Tester's gain shrinks.
6. **More training on the same problems does not help the Programmer.** It memorizes the training
   solutions instead of improving on new problems.
7. **Models need to be taught to stop.** Not training the model to end its answer caused most of
   OLMoE's Programmer failures and distorted the HumanEval comparison.

## 8. Limitations and next steps

- **One try per problem.** Many differences above are a few problems either way. Running about 10
  tries per problem would show which of them hold up.
- **Only two base models.** We can say teams work on EMO and not on OLMoE, but not yet which
  property of the base model matters most.
- **The Tester is only scored on writing correct tests,** not on finding bugs in wrong code. A
  better test would give it known wrong solutions (CodeContests+ has many) and check whether its
  tests catch them.
- **The Planner is not scored directly.** We only see its effect on the code and tests that follow.
- **OLMoE's Codeforces Programmer scores** are still affected by answers that never stop. Training
  every role to end its answer, and then re-running OLMoE, would give a fairer picture.
- **Small base models.** All scores are low in absolute terms. The results compare models with each
  other; they are not strong scores on their own.
