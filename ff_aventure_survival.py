import numpy as np

def sigmoid(x):
    """
    Activation function: converts any value to 0-1 range
    Think of it as a 'decision smoother'
    """
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    """
    Sigmoid derivative: needed for backpropagation
    Measures how 'sensitive' the neuron is to change
    """
    return x * (1 - x)

# ═══════════════════════════════════════════════════════
# DATASET: Adventurers and their fates
# ═══════════════════════════════════════════════════════
X = np.array([
    [2, 0, 0],  # Newbie without gear → DEATH
    [2, 3, 1],  # Equipped newbie → SURVIVES
    [5, 1, 0],  # Mid-level without armor → DEATH
    [5, 2, 1],  # Equipped mid-level → SURVIVES
    [8, 0, 0],  # Reckless veteran → SURVIVES (experience compensates)
    [8, 2, 1],  # Prepared veteran → SURVIVES
    [10, 4, 1], # Legendary hero → SURVIVES
    [1, 0, 0],  # Cannon fodder → DEATH
])

y = np.array([[0], [1], [0], [1], [1], [1], [1], [0]])

# Normalization: scales all values to 0-1 so the network learns better
X = X / np.array([10, 5, 1])

# ═══════════════════════════════════════════════════════
# NETWORK ARCHITECTURE
# ═══════════════════════════════════════════════════════
#
#     INPUT (3)        HIDDEN (4)       OUTPUT (1)
#
#   ┌─────────┐                       ┌─────────┐
#   │  Level  │──┐                    │         │
#   └─────────┘  │    ┌─────────┐    │Survives │
#                ├───→│Neuron 1 │──┐ │  (0/1)  │
#   ┌─────────┐  │    └─────────┘  │ │         │
#   │ Potions │──┤                  ├→│         │
#   └─────────┘  │    ┌─────────┐  │ └─────────┘
#                ├───→│Neuron 2 │──┤
#   ┌─────────┐  │    └─────────┘  │
#   │  Armor  │──┤                  │
#   └─────────┘  │    ┌─────────┐  │
#                ├───→│Neuron 3 │──┤
#                │    └─────────┘  │
#                │                  │
#                │    ┌─────────┐  │
#                └───→│Neuron 4 │──┘
#                     └─────────┘
#
# ═══════════════════════════════════════════════════════

np.random.seed(42)
# Weights: random values between -1 and 1
# w1: connects INPUT → HIDDEN (3x4 = 12 connections)
# w2: connects HIDDEN → OUTPUT (4x1 = 4 connections)
w1 = np.random.uniform(-1, 1, (3, 4))
w2 = np.random.uniform(-1, 1, (4, 1))
lr = 0.8  # Learning rate: how 'aggressive' the learning is

print(">>> STARTING MACHINE-SPIRIT TRAINING <<<")
print(">>> INITIAL RANDOM WEIGHTS ESTABLISHED <<<\n")

# ═══════════════════════════════════════════════════════
# TRAINING LOOP
# ═══════════════════════════════════════════════════════
for epoch in range(5000):

    # ───────────────────────────────────────────────────
    # PHASE 1: FORWARD PASS (Forward propagation)
    # ───────────────────────────────────────────────────
    # Data flows from input to output

    # Step 1: INPUT → HIDDEN
    # Multiply inputs by weights and apply sigmoid
    hidden = sigmoid(np.dot(X, w1))
    # hidden.shape = (8, 4) → 8 adventurers, 4 hidden neurons

    # Step 2: HIDDEN → OUTPUT
    # Hidden neurons combine to give the final result
    output = sigmoid(np.dot(hidden, w2))
    # output.shape = (8, 1) → 8 predictions (one per adventurer)


    # ───────────────────────────────────────────────────
    # PHASE 2: ERROR CALCULATION
    # ───────────────────────────────────────────────────
    # How far are we from the correct answer?

    error = y - output
    # If we predicted 0.3 and the answer was 1 → error = 0.7 (bad!)
    # If we predicted 0.9 and the answer was 1 → error = 0.1 (good!)


    # ───────────────────────────────────────────────────
    # PHASE 3: BACKPROPAGATION (Backward propagation)
    # ───────────────────────────────────────────────────
    # Error travels back, adjusting weights according to their blame
    #
    #   ERROR AT OUTPUT
    #        ↓
    #   ┌─────────┐
    #   │ Output  │ ← Adjust w2
    #   └─────────┘
    #        ↑
    #   PROPAGATED ERROR
    #        ↓
    #   ┌─────────┐
    #   │ Hidden  │ ← Adjust w1
    #   └─────────┘
    #

    # Step 1: How much should output weights (w2) change?
    d_output = error * sigmoid_derivative(output)
    # sigmoid_derivative says: "if the neuron is saturated (very close to 0 or 1),
    # change little; if it's in the middle (0.5), change more"

    # Step 2: Propagate error to hidden layer
    error_hidden = d_output.dot(w2.T)
    # Distribute blame: each hidden neuron receives error proportional
    # to how much it contributed to the output error

    d_hidden = error_hidden * sigmoid_derivative(hidden)
    # Apply the same sensitivity logic to hidden neurons


    # ───────────────────────────────────────────────────
    # PHASE 4: WEIGHT UPDATE
    # ───────────────────────────────────────────────────
    # Adjust weights in the direction that reduces error

    # Update w2 (HIDDEN → OUTPUT)
    w2 += hidden.T.dot(d_output) * lr
    # hidden.T.dot(d_output) calculates how much each weight should change
    # lr controls step size (0.8 = large steps)

    # Update w1 (INPUT → HIDDEN)
    w1 += X.T.dot(d_hidden) * lr
    # Same process, but for the first layer


    # ───────────────────────────────────────────────────
    # PROGRESS MONITORING
    # ───────────────────────────────────────────────────
    if epoch % 1000 == 0:
        loss = np.mean(np.abs(error))
        print(f"Epoch {epoch:4d} | Average error: {loss:.4f}")
        print(f"            | Example: pred={output[0][0]:.3f} real={y[0][0]} (Newbie without gear)")

print("\n>>> TRAINING COMPLETE <<<")
print(">>> WEIGHTS OPTIMIZED VIA GRADIENT DESCENT <<<\n")

# ═══════════════════════════════════════════════════════
# FINAL RESULTS
# ═══════════════════════════════════════════════════════
print("--- PREDICTIONS ON TRAINING DATASET ---")
for i, pred in enumerate(output):
    real = y[i][0]
    status = "⚔️ SURVIVES" if pred > 0.5 else "💀 DIES"
    real_status = "⚔️ SURVIVES" if real == 1 else "💀 DIES"
    match = "✓" if (pred > 0.5) == real else "✗"
    print(f"Adventurer {i+1}: {status} (conf: {pred[0]:.1%}) | Real: {real_status} {match}")

# ═══════════════════════════════════════════════════════
# TEST CASES (data the network NEVER saw)
# ═══════════════════════════════════════════════════════
print("\n--- GENERALIZING TO NEW CASES ---")
test_cases = np.array([
    [3, 0, 0],   # Low level, no resources
    [7, 3, 1],   # High level, well equipped
    [6, 1, 0],   # Mid level, basic gear
]) / np.array([10, 5, 1])

test_descriptions = [
    "Unarmed apprentice",
    "Equipped veteran warrior",
    "Soldier with basic gear"
]

for i, (case, desc) in enumerate(zip(test_cases, test_descriptions)):
    h = sigmoid(np.dot(case, w1))
    result = sigmoid(np.dot(h, w2))
    status = "⚔️ SURVIVES" if result > 0.5 else "💀 DIES"
    print(f"{desc:30s}: {status} (confidence: {result[0]:.1%})")
