# RL Mental Model — Quick Reference

## 1. Normal Deep Learning / Q-Learning: Matrix → Target State

### Core flow

```text
State S1
   ↓
choose action
   ↓
State S2 + reward
   ↓
continue exploring
   ↓
eventually reach TARGET (+reward)
   ↓
back up the future reward
   ↓
update values for earlier states
```

The important idea:

- The environment provides the **reward signal**.
- The agent does **not** initially know which state is good.
- It starts with bad/random estimates.
- Once it experiences rewards, those rewards become targets.
- With discounting:

```text
target = reward + γ × future_value
```

`γ` = discount factor [how much future rewards matter].

If the target state gives `+100`, information can propagate backward:

```text
TARGET = +100
   ↑
S3 = good
   ↑
S2 = good
   ↑
S1 = good
```

So your old "backtracking" intuition was correct for this kind of problem.

---

# 2. CNN / DQN: How Does the Network Know Which State Is Better?

## The broken mental model

Do **not** think:

```text
CNN looks at image
→ somehow knows this state is good
→ calculates the correct value
```

It doesn't.

Initially:

```text
Q(S, action) = random/bad guess
```

The environment supplies the actual experience:

```text
S1 --action--> S2
                 ↓
               reward
```

DQN creates a learning target:

```text
target = reward + γ × future_Q
```

Then:

```text
prediction = Q(S1, action)
target     = calculated target

loss = difference(prediction, target)
```

The network updates its weights.

### Does it need a terminal state?

**No.**

A terminal state is useful because it gives a clean known endpoint:

```text
death → future value = 0
```

But learning can happen without reaching one.

For a continuing game:

```text
S1 → S2 → S3 → S4 → S5 → ...
```

the network can use its current estimate:

```text
V(S5)
```

as a bootstrap [use a current prediction as part of a new target].

So:

```text
real rewards observed
        +
current estimate of future
        ↓
better target
        ↓
better network
        ↓
better future estimates
        ↓
better targets
        ↓
...
```

### Infinite survival game

Suppose:

```text
every step alive = +1
wall = -100
```

The agent does NOT need to know beforehand that:

```text
S9999 is bad
```

It discovers consequences through experience.

If it eventually hits the wall:

```text
... → S9999 → WALL
             ↓
           -100
```

that strong signal can propagate backward.

If it has not reached the wall yet, it can still learn from the `+1` rewards and from the critic/value estimate.

### Key sentence

> **The network never magically knows that a state is good. It learns a prediction from reward consequences produced by the environment.**

A terminal state is an anchor of known future value, **not a requirement for learning**.

---

# 3. A3C — Actor, Critic, Returns, Advantage, Losses

## Network structure

Standard A3C has two outputs:

```text
                    State
                      ↓
                Shared CNN/NN
                 /          \
                ↓            ↓
             ACTOR         CRITIC
                ↓            ↓
             π(a|S)         V(S)
```

### Actor

```text
π(a|S)
```

Policy [probability distribution over actions]:

```text
LEFT  = 0.2
RIGHT = 0.7
JUMP  = 0.1
```

It answers:

> "Which action should I take?"

### Critic

```text
V(S)
```

Value estimate:

> "How much future reward do I expect from this state?"

It is **not** an average of worker values.

There is a shared model whose parameters are updated from worker experience.

---

## What if the worker has NOT reached a terminal state?

This is the crucial A3C idea.

Suppose a worker collects:

```text
S1 → S2 → S3 → S4 → S5 → S6
+1   +1   +1   +1   +1
```

It has not died.

The critic currently estimates:

```text
V(S6) = 20
```

A3C uses that estimate to bootstrap:

```text
R5 = r5 + γV(S6)

R4 = r4 + γR5

R3 = r3 + γR4

...
```

More generally, for `n` steps:

```text
R_t =
r_t
+ γr_(t+1)
+ γ²r_(t+2)
+ ...
+ γ^n V(S_(t+n))
```

So **no terminal state is required**.

The critic's current estimate fills in the unknown future.

---

## What happens when the worker DOES reach a terminal state?

Suppose:

```text
S9999 → WALL → death
              ↓
            -100
```

After termination:

```text
V(terminal) = 0
```

So the return becomes anchored by the actual terminal reward instead of another bootstrap estimate.

This makes the terminal experience a particularly strong correction signal.

---

# Actor-Critic Learning

For each visited state:

```text
return = observed rewards + bootstrap estimate
```

The critic compares:

```text
V(S)          vs          Return
prediction                target
```

### Critic loss

A simple form:

```text
L_critic = (Return - V(S))²
```

Meaning:

> "My value prediction was wrong. Adjust it toward the experienced return."

---

## Advantage

The actor needs to know:

> "Was the action I just took better or worse than expected?"

That is:

```text
Advantage = Return - V(S)
```

So:

```text
Advantage > 0
→ action was better than expected
→ increase its probability

Advantage < 0
→ action was worse than expected
→ decrease its probability
```

Example:

```text
Return = 20
V(S)   = 12

Advantage = 20 - 12 = +8
```

The action performed better than expected.

---

## Actor loss

A common policy-gradient form:

```text
L_actor = -log π(a|S) × Advantage
```

The minus sign is because the optimizer minimizes loss, while we want to increase the probability of good actions.

Conceptually:

```text
good action
    ↓
positive advantage
    ↓
increase probability


bad action
    ↓
negative advantage
    ↓
decrease probability
```

---

## One update — NOT two separate gradient descents

Actor and critic have separate losses:

```text
L_actor
L_critic
```

They are usually combined:

```text
L_total =
    L_actor
    + β × L_critic
    - entropy_bonus
```

`β` = critic-loss weight.

`entropy` = measure of how spread-out the action probabilities are; an entropy bonus encourages exploration.

Then:

```text
L_total
   ↓
backpropagation
   ↓
gradients
   ↓
update shared network
```

So you generally do **one optimizer update using the combined loss**, not one independent gradient descent for actor and another for critic.

---

# A3C Worker Flow

```text
             GLOBAL / SHARED NETWORK
                       ↑
                 workers update it
                       │
       ┌───────────────┼───────────────┐
       ↓               ↓               ↓
   Worker 1        Worker 2        Worker 3
       ↓               ↓               ↓
    interact         interact         interact
    with env         with env         with env
       ↓               ↓               ↓
   trajectory        trajectory        trajectory
       ↓               ↓               ↓
    rewards           rewards          rewards
       ↓               ↓               ↓
 return + V(last)  return + V(last)  return + V(last)
       ↓               ↓               ↓
 actor + critic    actor + critic    actor + critic
     losses            losses            losses
       └───────────────┼───────────────┘
                       ↓
                 update shared model
```

A3C therefore does **not** need:

```text
target network
replay memory
terminal state for every update
```

It learns from:

```text
fresh worker experience
+
observed rewards
+
current critic estimate
```

---

# The Entire Mental Model in One Flow

```text
                RANDOM INITIAL NETWORK
                         ↓
                  "I don't know."
                         ↓
                  ACT IN ENVIRONMENT
                         ↓
               environment gives reward
                         ↓
                    experience
                         ↓
             ┌───────────┴───────────┐
             ↓                       ↓
       observed rewards        critic's estimate
             │                       │
             └───────────┬───────────┘
                         ↓
                    RETURN TARGET
                         ↓
              ┌──────────┴──────────┐
              ↓                     ↓
         Critic loss            Advantage
              ↓                     ↓
       improve V(S)            improve policy
              └──────────┬──────────┘
                         ↓
                    total loss
                         ↓
                    backprop
                         ↓
                  update weights
                         ↓
                  act again
                         ↓
                       ...
```

## The 5 things to remember

1. **The environment provides the reward signal.**
2. **The network starts with bad guesses and improves through experience.**
3. **Terminal states help, but are NOT required for every learning update.**
4. **A3C's actor learns actions; the critic learns state values.**
5. **A3C combines actor + critic losses and performs a shared network update.**

> **RL is not "know the correct value first, then train."  
> RL is "make a guess → experience consequences → use those consequences to correct the guess → repeat."**
