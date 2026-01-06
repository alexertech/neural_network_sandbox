import numpy as np

# Random seed so results are reproducible on your machine
np.random.seed(40000)

def sigmoid(x):
    """
    The Activation Function.
    Converts any number (e.g., 453 or -12) to a value between 0 and 1.
    Think of it as the 'Auspex Scanner' normalizing data.
    Formula: 1 / (1 + e^-x)
    """
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    """
    The Sigmoid derivative.
    Used during training to calculate 'how wrong we were'.
    Tells us which direction to adjust the weights.
    """
    return x * (1 - x)

class ServidorCognitivo:
    def __init__(self):
        # --- BRAIN INITIALIZATION ---

        # We have 3 input neurons (Ammo, Armor, Faith)
        # And 1 output neuron (Survival Probability)
        # We initialize weights randomly.

        # 3x1 matrix with values between -1 and 1
        self.synaptic_weights = 2 * np.random.random((3, 1)) - 1

    def think(self, inputs):
        """
        FEED FORWARD process (Thinking).
        Passes inputs through the neural network to get a prediction.
        """

        # Convert inputs to float just in case
        inputs = inputs.astype(float)

        # DOT PRODUCT:
        # Multiply each input by its corresponding weight and sum them.
        # Formula: (Ammo * Weight1) + (Armor * Weight2) + (Faith * Weight3)
        weighted_sum = np.dot(inputs, self.synaptic_weights)

        # Pass that sum through the activation function to get 0-1
        output = sigmoid(weighted_sum)
        return output

    def train(self, training_inputs, training_outputs, training_iterations):
        """
        BACKPROPAGATION process (Training).
        Adjusts weights based on the error made.
        """
        print(f"--- Starting Learning Rite ({training_iterations} iterations) ---")

        for iteration in range(training_iterations):
            # 1. THINK (Make a prediction with current weights)
            output = self.think(training_inputs)

            # 2. CALCULATE ERROR (How far were we from the truth?)
            error = training_outputs - output

            # 3. ADJUSTMENT (The core of learning)
            # Multiply error by input and by derivative (gradient).
            # If error is large, adjustment is large.
            # If input was 0, we don't adjust anything (because that input didn't contribute to the error).
            adjustments = np.dot(training_inputs.T, error * sigmoid_derivative(output))

            # 4. UPDATE WEIGHTS
            self.synaptic_weights += adjustments

# --- TRAINING DATA (LORE) ---

# Inputs: [Ammo, Armor, Faith]
training_inputs = np.array([
    [0, 0, 1], # Case A: No bullets, broken armor, but LOTS of faith.
    [1, 1, 1], # Case B: Full tank. Bullets, armor and faith at maximum.
    [1, 0, 1], # Case C: Has bullets and faith, but broken armor.
    [0, 1, 1]  # Case D: No bullets, but good armor and faith.
])

# Outputs: [Survived?] (1 = Yes, 0 = No)
# In this cruel scenario, we decide you ONLY survive if you have Ammo (the first input).
# Faith and Armor help, but without bullets against Tyranids you're dead.
# Note how output follows the first input exactly. The AI must "discover" this rule on its own.
training_outputs = np.array([[0, 1, 1, 0]]).T

# --- EXECUTION ---

if __name__ == "__main__":
    # 1. Create the neural network
    neural_network = ServidorCognitivo()

    print("Random synaptic weights at start (Ignorance):")
    print(neural_network.synaptic_weights)
    print("\n")

    # 2. Train the network
    # We show it the examples 20,000 times so it adjusts its weights.
    neural_network.train(training_inputs, training_outputs, 20000)

    print("\nSynaptic weights after training (Illumination):")
    print(neural_network.synaptic_weights)
    print("\n" + "="*40 + "\n")

    # 3. PREDICTION WITH NEW DATA
    # New situation: A Marine with 100% Ammo, Broken Armor (0%), No Faith (0%)
    input_new = np.array([1, 0, 0]) 
    

    print(neural_network.think(np.array([0, 1, 1])))
    print(neural_network.think(np.array([1, 0, 1])))
    
    #print(f"Analizando situación nueva: Munición={input_new[0]}, Armadura={input_new[1]}, Fe={input_new[2]}")
    #print(f"Probabilidad de Supervivencia calculada: {prediction[0]:.8f}")
    
    #if prediction > 0.9:
    #    print(">> RESULTADO: El Marine vivirá para purgar otro día.")
    #else:
    #    print(">> RESULTADO: Preparen el sarcófago (o la bolsa para cadáveres).")
