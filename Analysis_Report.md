# Analysis Report — Hangman HMM + Q-Learning Hybrid

## 1) Key Observations
- Training improved steadily: reward and win-rate curves rose over 25k episodes; epsilon decayed to drive exploitation.
- HMM generalized well: validation perplexity ≈ training perplexity with additive smoothing (α=0.01).
- Hybrid helped exploration: HMM-guided action selection reduced wrong guesses vs. unguided RL.
- Failure modes: short words and rare patterns were harder; performance improved with length (higher win rate for longer words).

## 2) Strategies
### HMM Design Choices
- First-order HMM over characters with additive smoothing (α=0.01) to avoid zero-probabilities.
- Position-based letter statistics plus bigram/trigram boosts and bidirectional context when scoring masked words.
- Perplexity used for validation and overfitting checks.

### RL State/Reward Design and Rationale
- State: `masked_word:word_length:sorted_guessed_letters:lives_left` — captures revealed structure, progress, and constraints.
- Actions: remaining letters a–z; invalid/repeated guesses penalized.
- Rewards: +2 correct, −1.5 wrong, −1 repeated, +25 win, −8 lose — shaped to encourage information gain and finish games.
- Online TD learning: update after every guess; epsilon-greedy with decay; HMM probabilities used for exploration bias and optimistic Q-init.

## 3) Exploration vs. Exploitation
- Epsilon-greedy policy with decay (ε: 1.0 → 0.01) balances early exploration and late exploitation.
- Exploration draws from top HMM letters; exploitation combines Q-values and HMM probabilities.
- Noise injected into HMM (≈10% of time) to avoid over-reliance and encourage policy diversity.

## 4) Results Summary (from notebook)
- Success Rate: ≈34%
- Avg. Wrong Guesses/Game: ≈4.49
- Avg. Repeated Guesses/Game: 0.00
- Final Score: negative per provided scoring formula (driven by wrong-guess penalty vs. success weight).
- By length: win rate increases with word length; wrong guesses decrease moderately for longer words.

## 5) Most Challenging Parts & Insights
- Sparse Q-table early in training; HMM fallback critical until sufficient coverage.
- Short and irregular words lack informative structure; HMM features (bigrams/trigrams) help but remain limited.
- Reward shaping strongly influences behavior; mild tweaks changed stability and convergence.

## 6) Future Improvements
- Model: try character-level n-gram language models or small neural LMs for richer priors; consider higher-order HMM.
- RL: experiment with function approximation (e.g., DQN) with compact state encoding; prioritized replay for rare states.
- Curriculum: length-based curriculum to reduce variance and bootstrap policy.
- Data: enlarge corpus, augment with synthetic masked variants; stratified validation by length and pattern rarity.
- Inference: smarter tie-breaking and lookahead (simulate a few guesses with HMM prior).

## 7) Reproducibility Notes
- Train/val/test split with leakage checks; fixed seeds.
- Bucketing by length for balanced sampling; periodic word shuffling.
- Plots: reward/win-rate/wrong-guesses/epsilon over episodes; evaluation prints Success Rate, Avg Wrong, Avg Repeated, Final Score.


