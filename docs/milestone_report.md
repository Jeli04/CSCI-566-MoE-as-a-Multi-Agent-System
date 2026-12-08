# Milestone Report: MoE as a Multi-Agent System

## 1. Goal

A Mixture-of-Experts (MoE) model is made of many small "expert" networks. For every word, a small
**router** picks a few experts to process it. We want to find out whether we can give different
**agent roles** their own groups of experts inside one model, so that one model acts like a team
of agents.

We use three coding roles:

- **Planner:** writes a plan for how to solve the problem.
- **Programmer:** writes the code.
- **Tester:** reads the code and writes test cases for it.

Our main question: **if each role gets its own experts, does the model do better at each role than
the same model trained normally?**

## 2. Setup

- **Model:** EMO (`allenai/Emo_1b14b_1T`). Each layer has 127 experts plus 1 shared expert, and
  each word uses 7 of them.
- **Data:** competitive programming problems from Codeforces. Each problem has an official
  editorial (used as the **plan**), a correct Python solution (the **code**) and official test cases
  (the **tests**). We trained on 1,694 problems and kept 400 other problems held out for
  evaluation. The model never saw the held-out problems during training.
- **Format:** each training example is one document in the order
  `problem → plan → code → tests`, so each role can see everything written before it.

## 3. First check: do the roles already use different experts?

Before training anything, we ran the original model over the problems and recorded which experts
each role uses most.

- The **Planner** mostly uses different experts from the other two. Plans are written in plain
  English, while code and tests are not.
- The **Programmer and Tester use mostly the same experts.** Their top 32 experts overlap about
  80%. The model treats "writing code" and "writing tests" as almost the same job.

So the model does not naturally give the Tester its own experts. To get that, we have to train it.

## 4. Method: giving each role its own team of experts

1. **Pick teams.** Using the expert usage from Section 3, we give each layer:
   - a **shared team** that every role can use, and
   - a **private team** for each role that no other role can use.

   The teams are picked separately in each layer, from the original model's average routing
   probability for each role over 300 problems. None of these problems are used in training.
   - **Shared team:** the experts with the highest *minimum* use across the three roles, meaning
     the experts that every role relies on.
   - **Private teams:** the roles take turns choosing, in the order Tester, Programmer, Planner.
     Each turn, a role takes the remaining expert it uses most *compared with the other role that
     uses that expert most*. This continues until every role has its full private team. The
     Tester picks first because it overlaps most with the Programmer and has the fewest experts
     of its own.
2. **Lock the teams in during training.** When the model processes the plan, the router can only
   choose from the Planner's experts. The same goes for the code and the Programmer, and for the
   tests and the Tester.
3. **Train.** We train the routers and small add-on weights (LoRA) on the experts. The original
   expert weights stay frozen.

**Control model:** we also train a second model in exactly the same way, with the same data, same
steps and same add-on weights, but **without the teams**. Any role can use any expert. This lets us
tell apart the effect of the teams from the effect of simply training more.

We tried two team sizes:

| Version | Shared experts | Private experts per role | Experts each role can use |
|---|---|---|---|
| 12/12 | 12 | 12 | 24 |
| 6/18 | 6 | 18 | 24 |

The 6/18 version gives each role more experts of its own.

### Training setup

- **What trains:** the routers in all 16 layers, plus rank-16 LoRA add-ons (alpha 32) on every
  expert that is in some role's team (48 experts per layer for 12/12, 60 for 6/18). Experts,
  attention and embeddings stay frozen. The control trains exactly the same weights.
- **Loss:** next-token loss on the plan, code and tests only (not on the problem statement),
  plus a small load-balancing loss (weight 0.01). The teams model also gets a **pool loss**
  (weight 1.0) that pulls the router's probability toward each role's own team. This is why the
  teams stay separate even after the lock is removed.
- **Optimization:** AdamW, 2 epochs over the 1,694 problems (423 steps). Batch size is 8 problems
  (gradient accumulation), and each problem is cut to 3,072 tokens. Learning rate is 5e-4 for the
  routers and 2e-4 for LoRA, with 20 warmup steps and then cosine decay. Gradients are clipped at
  1.0. A separate set of 88 problems is used to check the loss during training.
- **Compute:** one NVIDIA RTX A6000 GPU, about 4 hours per run.

## 5. Results

We evaluated on the 139 easiest held-out Codeforces problems (rated 1200 or below). For each
problem, the model is given the official plan, then writes the code and then the tests. We also used
**HumanEval**, a standard set of 164 Python problems. Each model gets one try per problem.
P-values come from a paired test over the same problems. A p-value below 0.05 means the difference
is unlikely to be luck.

### 5.1 The teams stay separate

After training, each role sends about **99%** of its routing to its own team, even when we remove
the lock. With the 6/18 version, forcing a role to use another role's experts makes it noticeably
worse. This means the roles really depend on their own experts.

### 5.2 The Tester gets clearly better (main result)

Pass rate = share of the 139 problems where the Tester wrote at least one valid, correct new test.

| Model | Pass rate |
|---|---|
| Original model | 1.4% |
| Control, 12/12 | 34.5% |
| **Teams, 12/12** | **44.6%** (p = 0.02 vs control) |
| Control, 6/18 | 35.3% |
| **Teams, 6/18** | **48.2%** (p = 0.01 vs control) |

A test counts only if it is new (not copied from the problem statement), its input is legal for
the problem, and its expected output is correct.

**With its own experts, the Tester's pass rate is 10–13 percentage points higher than the
control's.** This holds for both team sizes. The 6/18 teams model also gets the expected output
right more often (48% of valid inputs vs 38% for its control).

### 5.3 The Programmer is about the same

| Model | Codeforces pass rate | HumanEval pass rate |
|---|---|---|
| Original model | 0.0% | 10.4% |
| Control, 12/12 | 5.0% | 8.5% |
| Teams, 12/12 | 2.9% | **12.8%** |
| Control, 6/18 | 5.8% | 7.9% |
| Teams, 6/18 | 4.3% | 11.0% |

- **Codeforces:** the teams and control models solve about the same number of problems. None of
  the differences are significant (p ≥ 0.25). The original model solved none, because it always
  broke Python's indentation rules.
- **HumanEval:** the teams models score higher than their controls (12.8% vs 8.5%, p = 0.02 for
  12/12; 11.0% vs 7.9%, p = 0.18 for 6/18). Part of the reason is that the control models often keep writing
  after the function is done and run out of space. This happened 55 times for the 6/18 control and
  13 times for the 6/18 teams model.

So giving the Tester its own experts did **not** hurt the Programmer.

### 5.4 Something that did not work

We tried letting the Programmer use **any** expert except the other roles' private ones, thinking
more experts would help it. It got **worse**: its prediction loss on held-out code went from 0.981
to 1.023, which is worse than the control's. A likely reason is that, when free, it sends more work
to experts that have no trainable add-on weights and so cannot learn. Keeping every role inside its
own team works better.

## 6. Takeaways

1. The original model does not separate code writing from test writing. Training with role teams
   does separate them.
2. Giving the Tester its own experts makes it **significantly better** at writing correct tests, at
   both team sizes.
3. This does not hurt the Programmer. Problem solving stays about the same, and HumanEval goes up a
   little.
4. Fewer shared experts (6/18) separates the roles more, with almost no loss in quality.

## 7. Limitations

- **One try per problem.** Small differences, such as 6 vs 8 problems solved, could be luck. We
  plan to run about 10 tries per problem.
- **The Planner has not been tested on its own yet.** In these evaluations the model was given the
  official plan, so we have not yet measured how good the model's own plans are.
- **Small, base model.** Overall scores are low for every model. The results compare models with
  each other; they are not strong absolute scores.
- **The Tester is trained on official test lists,** not on finding bugs in wrong code, which is
  closer to what we want a Tester to do.

## 8. Next steps

1. Run about 10 tries per problem on Codeforces to make the comparisons more reliable.
2. Evaluate the full pipeline, where the model writes its own plan.
3. Train the Tester on catching bugs, using the wrong solutions in CodeContests+ (buggy code → a
   test that makes it fail).
4. Measure efficiency (speed and memory) of one model with role teams compared with separate agent
   calls.
