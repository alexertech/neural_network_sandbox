import torch
import torch.nn as nn
import torch.optim as optim

# Seed for reproducibility (The Overmind's will is absolute)
torch.manual_seed(42)

# ==========================================
# 1. ORGANISM DEFINITION (The Network)
# ==========================================


class CerebradoZerg(nn.Module):
    def __init__(self):
        super(CerebradoZerg, self).__init__()

        # --- ARCHITECTURE ---
        # Layer 1: From 3 Inputs (Zerglings, Upgrades, Tanks) -> to 5 Hidden Neurons
        # nn.Linear automatically does: (Inputs * Weights) + Bias
        self.capa_oculta = nn.Linear(3, 5)

        # Layer 2: From 5 Hidden Neurons -> to 1 Output (Victory?)
        self.capa_salida = nn.Linear(5, 1)

        # Activation functions
        self.sigmoid = nn.Sigmoid()
        self.relu = (
            nn.ReLU()
        )  # ReLU is popular in hidden layers (converts negatives to 0)

    def forward(self, x):
        """
        The equivalent of our 'think' function.
        PyTorch requires it to be called 'forward'.
        """
        # Pass through hidden layer and apply ReLU (Aggression evolution)
        x = self.relu(self.capa_oculta(x))

        # Pass to output and apply Sigmoid to get probability 0-1
        x = self.sigmoid(self.capa_salida(x))
        return x


# ==========================================
# 2. TRAINING DATA (Battle Experience)
# ==========================================

# Note the capital 'T'. PyTorch uses Tensors (FloatTensors).
# [Zerglings, Upgrades, Tanks]
datos_batalla = torch.tensor(
    [
        [0.1, 0.0, 1.0],  # A: Few lings, no upgrades, against Tanks -> Suicide
        [
            0.8,
            1.0,
            0.0,
        ],  # B: The swarm arrives, full upgrades, no tanks -> Sure victory
        [
            0.5,
            0.5,
            0.0,
        ],  # C: Medium group, medium upgrades, infantry marines -> Likely victory
        [
            0.9,
            0.0,
            1.0,
        ],  # D: Many lings, but no upgrades and against Tanks -> Defeat (area damage)
        [
            0.2,
            1.0,
            0.0,
        ],  # E: Few lings, but very strong, no tanks -> Close victory
    ],
    dtype=torch.float32,
)

# Real results [Victory 0/1]
# Note that D is defeat: Large numbers don't work against area damage (Tanks) without armor upgrades.
resultados_reales = torch.tensor(
    [
        [0],  # A (Lost)
        [1],  # B (Won)
        [1],  # C (Won)
        [0],  # D (Lost - Interesting for the AI)
        [1],  # E (Won)
    ],
    dtype=torch.float32,
)

# ==========================================
# 3. THE EVOLUTION RITE (Training)
# ==========================================

# Instantiate the network
cerebrado = CerebradoZerg()

# Error Criterion (Loss Function)
# BCELoss = Binary Cross Entropy (Standard for Yes/No)
# Measures how far the prediction (0.8) is from reality (1.0)
criterio = nn.BCELoss()

# The Optimizer (Responsible for adjusting weights)
# Adam is a smart algorithm that adjusts learning rate automatically.
# lr = Learning Rate (How fast we change our mind)
optimizador = optim.Adam(cerebrado.parameters(), lr=0.01)

print("--- STARTING GENETIC EVOLUTION ---")

for epoch in range(2000):
    # A. THINK (Forward Pass)
    prediccion = cerebrado(datos_batalla)

    # B. CALCULATE ERROR (Loss)
    loss = criterio(prediccion, resultados_reales)

    # C. RESET BLAME (Zero Gradients)
    # PyTorch accumulates gradients by default. Must clear them before each step.
    optimizador.zero_grad()

    # D. AUTOMATIC BACKPROPAGATION (The magic)
    # PyTorch traverses the graph backwards and calculates partial derivatives
    # for each weight in the entire network. Just one line!
    loss.backward()

    # E. EVOLVE (Update Weights)
    # The optimizer uses the calculated gradients to adjust weights
    optimizador.step()

    if epoch % 500 == 0:
        print(f"Era {epoch}: Psionic Stress (Error) = {loss.item():.4f}")

# ==========================================
# 4. FIELD TEST
# ==========================================

print("\n" + "=" * 30)
print("THE OVERMIND EVALUATES NEW TACTICS:")

# New Case: Many zerglings (0.9), Full upgrades (1.0), Against Tanks (1.0)
# Before (Case D) we lost with many lings against tanks because they had no upgrades.
# Will the network learn that Upgrades + Numbers can defeat Tanks?
caso_nuevo = torch.tensor([0.9, 1.0, 1.0])

# .detach() removes tensor from gradient graph to print cleanly
probabilidad = cerebrado(caso_nuevo).item()

print(f"Situation: {caso_nuevo.tolist()}")
print(f"Victory Probability: {probabilidad:.4f}")

if probabilidad > 0.5:
    print(">> ORDER: ATTACK! For the Swarm.")
else:
    print(">> ORDER: RETREAT. More vespene gas required.")
