# Machine Learning for Trading
## Overview
### 1. What is Machine Learning for Trading?
Traditional machine learning **focuses on predicting future stock prices or returns**.

For example:
- Will Apple's stock price increase tomorrow?
- What will the stock return be?
- Is the market bullish or bearish?
However, trading involves more than making predictions. **We also need to decide what action to take**.

For example, even if a model predicts that a stock price will increase, should we buy it? That depends on our current holdings, available cash, risk, and trading costs.

This is where Reinforcement Learning (RL) becomes useful.

### 2. Why is trading a sequential decision problem?
Trading decisions happen one after another. Each decision can affect future decisions.

Example:
1. Day 1: Buy 50 shares of Apple at $200.
2. Day 2: The stock price increases to $210.
3. Day 3: Decide whether to buy more, sell, or hold.
4. Day 4: Make another decision based on the updated portfolio and market conditions.
Your previous actions affect your current portfolio, which influences your next decision.

Key idea: Trading is a sequence of decisions over time, not just one prediction.

### 3. What is Reinforcement Learning?
Reinforcement Learning is a machine learning approach where an agent learns by interacting with an environment and receiving rewards or penalties.

Think about training a dog: when it performs a desired action, it receives a reward. Over time, it learns which actions produce better results.

In trading, an agent learns which actions can maximize long-term trading performance.
<img width="755" height="261" alt="image" src="https://github.com/user-attachments/assets/2d7ee641-8e41-4943-878e-45679a7344b5" />

### 4. How does RL work?

<img width="790" height="457" alt="image" src="https://github.com/user-attachments/assets/9c78d6aa-c41c-4672-ad81-861a9fc42379" />

### 5. Supervised Learning vs. Reinforcement Learning
<img width="732" height="188" alt="image" src="https://github.com/user-attachments/assets/cdbd8002-7dd9-40b7-9cf5-452a48734bdb" />

Remember:
- Supervised Learning: What will happen?
- Reinforcement Learning: What should I do?

### 6. Challenges in real-world trading
A strategy that works in simulation may fail in real markets.

Important factors include:
- Transaction costs: Fees associated with trading.
- Slippage: Difference between expected and actual execution prices.
- Overfitting: Memorizing historical data instead of learning general patterns.
- Changing markets: A strategy that works in a bull market may fail in a bear market.

Always evaluate strategies using out-of-sample data and realistic trading costs.

In trading, an agent learns which actions can maximize long-term trading performance.

## 2. Framing a Sequential Learning Problem
### 2.1 What does it mean to frame an RL problem?
Problem framing means translating a real-world problem into a structure that an RL algorithm can learn.

Before developing an algorithm, we need to answer:
- What decisions need to be made?
- What information is available when making decisions?
- What outcomes should the agent optimize?
- How do current decisions affect future outcomes?

### 2.2 Important Concepts
<img width="779" height="511" alt="image" src="https://github.com/user-attachments/assets/e78bf7d1-cdb7-4109-92c2-4c8cc736e17b" />

### 2.3 When Is RL Appropriate?
RL is particularly useful when:
- Decisions influence future opportunities.
- Actions have consequences over time.
- Rewards may be delayed.
- The goal is to optimize a sequence of decisions.
  
If the goal is simply to predict tomorrow's stock return, supervised learning may be sufficient.

## 3. Representing Decisions, Consequences, and Value
### 3.1 What is a Markov Decision Process (MDP)?
A Markov Decision Process (MDP) is a mathematical framework used to describe sequential decision-making problems.

It helps us understand how an agent makes decisions, how the environment responds, and how decisions affect future outcomes.

An MDP consists of five main components:
<img width="571" height="105" alt="image" src="https://github.com/user-attachments/assets/f4032b1a-8ee6-4450-9a8e-71ca971d81c8" />

### 3.2 Important Concepts

<img width="577" height="263" alt="image" src="https://github.com/user-attachments/assets/a34740af-d3a3-490f-a448-76eb54908578" />

### 3.3 Understanding the Markov Property
The Markov property is an important assumption in RL.

It means that the current state contains enough information to predict the future without needing the entire history.

Example:

Suppose a trading agent only observes today's stock price. It may not have enough information about:
- Previous price movements
- Current holdings
- Available cash
- Market trends

A better state representation may include these variables.
<img width="786" height="471" alt="image" src="https://github.com/user-attachments/assets/aab9492e-5fda-46ab-b87f-4be2ca36a4ee" />

Key point: The current state should contain enough relevant information to help the agent make decisions and reason about future outcomes, rather than relying on only the current stock price.

### 3.4 Understanding Value Functions

Value functions help an agent evaluate how good a situation or action is.
<img width="642" height="111" alt="image" src="https://github.com/user-attachments/assets/e083cb31-bc31-431f-b509-de525086593a" />

For example:
- V(s): How valuable is my current portfolio situation?
- Q(s, buy): How valuable would buying shares be in this situation?

The agent uses these values to compare possible decisions.

### 3.5 Bellman Reasoning

The Bellman equation connects immediate rewards with future values.

The basic idea is:

Current Value = Immediate Reward + Discounted Future Value

This means an agent should not evaluate an action only by its immediate outcome. It should also consider what may happen next.

## 4. Learning Action Values from Experience
### 4.1 What is Q-Learning?
Q-Learning is a Reinforcement Learning algorithm that helps an agent learn which actions are best in different states.

Instead of being given the correct action, the agent learns through trial and error by interacting with the environment and receiving rewards.

Trading example:

An agent observes the current market and decides whether to:
- Buy
- Sell
- Hold
Over time, it learns which actions produce better long-term rewards.

### 4.2 Important Concepts

<img width="582" height="308" alt="image" src="https://github.com/user-attachments/assets/9002d633-ed6b-485d-8f96-e6c27d0d3880" />

### 4.3 Understanding the Q-Learning Update

The central idea of Q-Learning is to update the current Q-value using new experience.
<img width="569" height="197" alt="image" src="https://github.com/user-attachments/assets/e297b326-d8b0-4891-98f9-c73eb804e74e" />
<img width="654" height="282" alt="image" src="https://github.com/user-attachments/assets/f1857b29-c867-4558-bae2-8eb5071a24da" />

New Q-value = Old Q-value + Learning adjustment.

The learning adjustment depends on how different the new experience is from the agent's previous expectation.

### 4.4 Learning Rate vs. Discount Factor

<img width="786" height="153" alt="image" src="https://github.com/user-attachments/assets/82fa1113-0a40-402f-a663-1ebf473e73be" />

Remember:
- α = How quickly do I update what I know?
- γ = How much do I care about future rewards?

### 4.5 How Q-Learning Works
1. Observe the current state.
2. Choose an action (buy, sell, or hold).
3. Receive a reward from the environment.
4. Observe the next state.
5. Update the Q-value using the Q-Learning equation.
6. Repeat until the estimates become sufficiently stable.

## 5. Exploration, Exploitation, and Learning Dynamics
### 5.1 What Are Exploration and Exploitation?
In Reinforcement Learning, an agent must balance two choices:
- Exploration: Trying different actions to discover potentially better strategies.
- Exploitation: Choosing the action currently believed to be the best.

Trading example:
Suppose an agent believes buying Apple shares is the best action.
- Exploitation: Buy Apple because it has the highest estimated Q-value.
- Exploration: Occasionally try holding or selling to learn whether those actions might produce better results.
<img width="792" height="176" alt="image" src="https://github.com/user-attachments/assets/57eb3c5d-83b0-4536-92e1-3058a9cbef3b" />
### 5.2 Important Concepts

<img width="579" height="250" alt="image" src="https://github.com/user-attachments/assets/352c58c2-3317-45f3-bb1a-93ff70586401" />

### 5.3 Understanding Epsilon-Greedy

Epsilon-greedy is a common strategy for balancing exploration and exploitation.

The parameter ε (epsilon) determines the probability of exploration.

For example, if ε = 0.1:
- 10% probability: Choose a random action (exploration).
- 90% probability: Choose the action with the highest Q-value (exploitation).

Exploration Decay:  As training progresses, epsilon can gradually decrease.
<img width="779" height="540" alt="image" src="https://github.com/user-attachments/assets/b8ce954c-7568-4fe2-90cd-abf4ea452e9b" />
The idea is to explore more when the agent knows little and gradually exploit more as it learns.

### 5.4 Stochastic vs. Nonstationary Environments
<img width="768" height="194" alt="image" src="https://github.com/user-attachments/assets/c70e6892-3e53-4a99-806c-0d7ee8653356" />
**Key difference**: Stochastic means uncertainty exists; nonstationary means the environment itself changes over time. Both can occur together.

## 6. Extending Learning Through Models and Better Design
### 6.1 What is Dyna?

So far, we have learned that an RL agent improves by interacting with its environment, taking actions, and receiving rewards. <ins>But real-world interaction can be expensive or limited<ins>.

<ins>Dyna addresses this problem by allowing an agent to learn from both real experience and simulated experience<ins>.

Instead of relying only on actual interactions, the agent builds a model of the environment and uses that model to simulate additional experiences.

<img width="787" height="402" alt="image" src="https://github.com/user-attachments/assets/c7201a4c-25e7-4931-9088-d130f3d11451" />

**Trading example**: An agent learns how stock prices and portfolio values respond to trading actions. It can then use its learned model to simulate additional trading scenarios without executing every trade in the real market.

### 6.2 Important Concepts

<img width="586" height="286" alt="image" src="https://github.com/user-attachments/assets/33f07cb2-a152-4f40-8225-f5bc48cf4d34" />

### 6.3 Why Does Model Accuracy Matter?

Dyna can improve learning efficiency, but there is an important limitation: <ins>the agent can only learn as reliably as its model represents the environment<ins>.

For example:
- A model predicts that buying a stock always produces a profit.
- The agent repeatedly simulates this outcome.
- It learns that buying is always the best action.
- In reality, the stock price can also decrease.

The agent may develop a poor strategy because it learned from an inaccurate model.

**Key takeaway**: More simulated experience does not necessarily mean better learning. Model accuracy matters.

## 7. State Representation, Discretization, and Reward Design
### 7.1 State Representation

State representation means <ins>deciding what information the agent should observe<ins> when making decisions.

For example, a trading agent might use:
- Stock price
- Moving average
- RSI indicator
- Trading volume
- Available cash
- Current stock holdings

Choosing the right features is important because missing information can lead to poor decisions.

**Continuous vs. Discrete States**
Many financial variables are continuous. For example, a stock price might be $198.50, $198.75, or $199.20. However, traditional tabular Q-learning works with a finite number of states.

The solution is **discretization**, <ins>which converts continuous values into categories or bins<ins>.

Example:
<img width="500" height="149" alt="image" src="https://github.com/user-attachments/assets/66b8f4c8-de64-44e7-93d5-ccad69fb6aa3" />

### 7.2 Important Concepts
<img width="582" height="267" alt="image" src="https://github.com/user-attachments/assets/cd80e819-9e94-4241-b855-dea5c6740361" />

### 7.3 The Tradeoff in State Granularity
How many categories should we create?
<img width="801" height="140" alt="image" src="https://github.com/user-attachments/assets/01955539-51b9-4037-b9c8-73f97164d257" />
The goal is to find a balance between representing enough information and keeping the problem manageable.

### 7.4 Why Does Reward Design Matter?
The reward function determines what the agent learns to optimize.

Consider three possible reward definitions:

<img width="632" height="156" alt="image" src="https://github.com/user-attachments/assets/a5f25484-a9a4-4543-94d1-79ac8f4351b9" />

These reward definitions can produce **different trading behaviors**.

Example: If an agent only maximizes stock price increases, it may ignore transaction costs and portfolio risk. A better reward design should reflect the actual trading objective.

**Important**: The agent optimizes the reward function we give it, not necessarily what we intended it to achieve.

## 8. Building and Evaluating Reinforcement-Learning Trading Systems
### 8.1 How Does RL Work in a Trading System?

The previous domains introduced RL algorithms and learning mechanisms. Now we apply them to an actual trading problem.

A trading agent needs to answer three questions:
<ins>1. What is happening in the market? (State)<ins>

<ins>2. What should I do? (Action)<ins>

<ins>3. How good was my decision? (Reward)<ins>

<img width="789" height="616" alt="image" src="https://github.com/user-attachments/assets/2880b456-1280-440b-92eb-b5735d2a87a3" />

### 8.2 Important Concepts
<img width="573" height="280" alt="image" src="https://github.com/user-attachments/assets/ccfebdc1-1fea-4190-b07e-cd8762aafe97" />

### 8.3 Why Are Transaction Costs Important?
A strategy may appear profitable before accounting for trading costs but lose money after execution expenses.
<img width="787" height="227" alt="image" src="https://github.com/user-attachments/assets/62198100-94a2-4d7c-b730-1ab90fe4691f" />
This is why we should evaluate actual portfolio performance rather than simply counting successful trades.

### 8.4 Training vs. Testing
A trading strategy must be evaluated on data it has never seen before.
<img width="670" height="163" alt="image" src="https://github.com/user-attachments/assets/9362d38b-2cf5-4b6a-899b-32d202333c64" />

**Important**: Repeatedly adjusting a strategy based on test results can cause overfitting. Testing data should remain separate from the learning 
process.

## 9. Comparative Strategy Learning and Evaluation
### 9.1 Different Approaches to Trading
There are several ways to build a trading strategy.

<ins>A. Supervised Learning: Predict-Then-Trade<ins>

First, train a model to predict future stock returns. Then use a separate trading rule to convert predictions into actions.

Example:
1. Predict that Apple's return tomorrow will be +2%.
2. Apply a trading rule.
3. Buy Apple shares.

<ins>B. Reinforcement Learning: Direct Policy Learning<ins>

The RL agent learns which actions are valuable based on rewards and future outcomes.

Example:
1. Observe current market conditions.
2. Evaluate possible actions.
3. Choose buy, sell, or hold.
4. Learn from the resulting reward.

<img width="803" height="612" alt="image" src="https://github.com/user-attachments/assets/5e9620fb-2ba6-47aa-9d87-60afb2302b6d" />

### 9.2 Important Concepts
<img width="584" height="251" alt="image" src="https://github.com/user-attachments/assets/af979074-7c8b-4f4c-a33a-63e2217045bd" />

### 9.3 How Do We Compare Trading Strategies Fairly?

Imagine comparing three strategies:
- Manual Strategy: Uses predefined trading rules.
- Supervised Learning: Predicts future returns.
- Reinforcement Learning: Learns trading actions from rewards.

To make the comparison fair, all three should use:
1. The same market data and available information.
2. The same training and testing periods where applicable.
3. The same starting capital.
4. The same transaction-cost assumptions.
5. The same performance metrics and benchmarks.

Common evaluation metrics include:
- Cumulative return
- Sharpe ratio
- Maximum drawdown
- Number of trades
- Transaction costs

**Important**: A strategy should not be considered better simply because it achieves a higher return under more favorable testing conditions.

## 10. Deep Learning and Neural-Network Foundations
### 10.1 What Is a Neural Network?

A Neural Network is a machine learning model inspired by how biological neurons process information. It consists of interconnected layers of artificial neurons that learn patterns from data. For example, a neural network can learn relationships between stock prices, trading volume, and technical indicators to predict future returns.

<img width="720" height="434" alt="image" src="https://github.com/user-attachments/assets/7c729529-8daf-4275-96e8-27de288f047c" />

### 10.2 Important Concepts
<img width="580" height="335" alt="image" src="https://github.com/user-attachments/assets/e11930c4-ef2a-49f6-8c03-2ca08533bc87" />

### 10.3 How Does a Neural Network Learn?
Neural network training generally follows four steps:
<img width="799" height="469" alt="image" src="https://github.com/user-attachments/assets/ed70f4ee-d9fc-4caf-8b63-6695928b94a7" />

Important distinction:
- Forward propagation generates predictions.
- Backpropagation calculates gradients.
- Gradient descent updates the model parameters.

### 10.4 Model Capacity and Overfitting
A neural network with more layers and neurons can learn more complicated patterns. However, greater complexity also increases the risk of overfitting.
<img width="667" height="161" alt="image" src="https://github.com/user-attachments/assets/6b9aee63-3439-4c20-aa80-47bf4dabe8a1" />
Common ways to reduce overfitting include:
- Dropout
- Weight regularization
- Early stopping
- Using appropriate model complexity

## 11. Sequential, Generative, and Responsible AI

### 11.1 What Are Sequential Models?

Financial data is naturally sequential because observations occur over time. For example, today's stock price is related to previous prices, trading volume, and historical market conditions.

Different neural network architectures are designed to identify different types of patterns in sequential data.

### 11.2 Important Concepts

<img width="587" height="340" alt="image" src="https://github.com/user-attachments/assets/765791c1-9308-4934-af1f-c9fae6356edd" />

### 11.3 Comparing Neural Network Architectures

<img width="865" height="217" alt="image" src="https://github.com/user-attachments/assets/7a8b335f-4e8d-440e-89f9-316562a14cbf" />

### 11.4 Generative AI and Responsible AI
Generative AI and LLMs expand machine learning beyond numerical predictions.

They can help with:
- Summarizing financial reports.
- Extracting information from documents.
- Analyzing financial news.
- Supporting investment research.

However, AI-generated information is not always correct.

For example, an LLM might generate a convincing explanation containing an incorrect stock price or fabricated financial source.

Therefore, responsible AI requires:
1. Verification: Check generated information against reliable sources.
2. Human Oversight: Have qualified people review important decisions.
3. Explainability: Understand how and why a model produces its outputs.
4. Bias Monitoring: Identify unfair or systematically distorted outcomes.
5. Governance: Establish accountability, monitoring, and appropriate controls.
