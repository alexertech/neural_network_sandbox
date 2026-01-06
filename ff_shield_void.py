import numpy as np

np.random.seed(40000)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

class CogitatorComplejo:
    def __init__(self, input_nodes, hidden_nodes, output_nodes):
        # --- BRAIN ARCHITECTURE ---
        # Now we need two weight matrices.

        # 1. Weights between Input -> Hidden
        self.weights_input_hidden = 2 * np.random.random((input_nodes, hidden_nodes)) - 1

        # 2. Weights between Hidden -> Output
        self.weights_hidden_output = 2 * np.random.random((hidden_nodes, output_nodes)) - 1

    def think(self, inputs):
        """
        FEED FORWARD in two stages.
        """
        # Step 1: Calculate hidden layer activation
        # (Input * Weights1) -> Sigmoid -> Hidden State
        hidden_inputs = np.dot(inputs, self.weights_input_hidden)
        self.hidden_outputs = sigmoid(hidden_inputs) # We save this, we need it for learning

        # Step 2: Calculate final output activation
        # (Hidden State * Weights2) -> Sigmoid -> Final Output
        final_inputs = np.dot(self.hidden_outputs, self.weights_hidden_output)
        final_output = sigmoid(final_inputs)

        return final_output

    def train(self, training_inputs, training_outputs, training_iterations):
        print(f"--- Starting Deep Calibration Rite ({training_iterations} cycles) ---")

        for iteration in range(training_iterations):
            # 1. THINK (Feed Forward)
            # Get the final prediction
            output = self.think(training_inputs)

            # 2. CALCULATE FINAL ERROR
            output_error = training_outputs - output

            if (iteration % 10000) == 0:
                print(f"Cycle {iteration}: Average error {np.mean(np.abs(output_error)):.6f}")

            # 3. BACKPROPAGATION (Here's where the hidden layer magic happens)

            # A. Calculate Output 'Delta'
            # How much should we adjust the final output? (Error * Gradient)
            output_delta = output_error * sigmoid_derivative(output)

            # B. Calculate Hidden Layer Error
            # How much error did the hidden layer contribute?
            # This is key: We "blame" hidden neurons based on their weights.
            # If weight W2 was high, that hidden neuron bears more blame for the error.
            hidden_error = output_delta.dot(self.weights_hidden_output.T)

            # C. Calculate Hidden Layer 'Delta'
            # We adjust the hidden layer based on its own error and derivative
            hidden_delta = hidden_error * sigmoid_derivative(self.hidden_outputs)

            # 4. UPDATE WEIGHTS (Optimization)
            # Adjust the back weights (Hidden -> Output)
            self.weights_hidden_output += self.hidden_outputs.T.dot(output_delta)

            # Adjust the front weights (Input -> Hidden)
            self.weights_input_hidden += training_inputs.T.dot(hidden_delta)

# --- TRAINING DATA (LORE: VOID SHIELD) ---

# Inputs: [Frequency A, Frequency B]
training_inputs = np.array([
    [0, 0], # Off
    [0, 1], # Only B active
    [1, 0], # Only A active
    [1, 1]  # Overload
])

# Outputs: [Shield Stable?] (1 = Yes, 0 = No)
# This is an XOR (Exclusive OR) problem
training_outputs = np.array([[0], [1], [1], [0]])

# --- EXECUTION ---

if __name__ == "__main__":
    # We create a network with:
    # 2 input neurons
    # 4 neurons in the hidden layer (The machine's subconscious!)
    # 1 output neuron
    cogitator = CogitatorComplejo(input_nodes=2, hidden_nodes=4, output_nodes=1)

    # Train (We need more iterations for non-linear problems)
    cogitator.train(training_inputs, training_outputs, 60000)

    print("\n" + "="*40)
    print("VOID SHIELD FIELD TEST:")

    # Test all 4 cases
    test_cases = np.array(
            [[0, 0], [0, 1], [1, 0], [1, 1], [0.5, 0.8], [0.1, 0.8]]
            )

    for case in test_cases:
        prediction = cogitator.think(case)
        status = "STABLE" if prediction > 0.5 else "CRITICAL FAILURE"
        print(f"Input {case} -> Probability: {prediction[0]:.4f} -> Status: {status}")
