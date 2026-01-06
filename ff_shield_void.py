import numpy as np

np.random.seed(40000)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

class CogitatorComplejo:
    def __init__(self, input_nodes, hidden_nodes, output_nodes):
        # --- ARQUITECTURA DEL CEREBRO ---
        # Ahora necesitamos dos matrices de pesos.
        
        # 1. Pesos entre Entrada -> Oculta
        self.weights_input_hidden = 2 * np.random.random((input_nodes, hidden_nodes)) - 1
        
        # 2. Pesos entre Oculta -> Salida
        self.weights_hidden_output = 2 * np.random.random((hidden_nodes, output_nodes)) - 1

    def think(self, inputs):
        """
        FEED FORWARD en dos etapas.
        """
        # Paso 1: Calcular la activación de la capa oculta
        # (Input * Pesos1) -> Sigmoide -> Estado Oculto
        hidden_inputs = np.dot(inputs, self.weights_input_hidden)
        self.hidden_outputs = sigmoid(hidden_inputs) # Guardamos esto, lo necesitamos para aprender
        
        # Paso 2: Calcular la activación de la salida final
        # (Estado Oculto * Pesos2) -> Sigmoide -> Salida Final
        final_inputs = np.dot(self.hidden_outputs, self.weights_hidden_output)
        final_output = sigmoid(final_inputs)
        
        return final_output

    def train(self, training_inputs, training_outputs, training_iterations):
        print(f"--- Iniciando Rito de Calibración Profunda ({training_iterations} ciclos) ---")
        
        for iteration in range(training_iterations):
            # 1. PENSAR (Feed Forward)
            # Obtenemos la predicción final
            output = self.think(training_inputs)

            # 2. CALCULAR ERROR FINAL
            output_error = training_outputs - output
            
            if (iteration % 10000) == 0:
                print(f"Ciclo {iteration}: Error promedio {np.mean(np.abs(output_error)):.6f}")

            # 3. BACKPROPAGATION (Aquí está la magia de las capas ocultas)
            
            # A. Calcular el 'Delta' de la Salida
            # ¿Cuánto hay que ajustar la salida final? (Error * Gradiente)
            output_delta = output_error * sigmoid_derivative(output)

            # B. Calcular el Error de la Capa Oculta
            # ¿Cuánto error contribuyó la capa oculta?
            # Esto es clave: "Culpamos" a las neuronas ocultas basándonos en sus pesos.
            # Si el peso W2 era alto, esa neurona oculta tiene más culpa del error.
            hidden_error = output_delta.dot(self.weights_hidden_output.T)
            
            # C. Calcular el 'Delta' de la Capa Oculta
            # Ajustamos la capa oculta basándonos en su propio error y su derivada
            hidden_delta = hidden_error * sigmoid_derivative(self.hidden_outputs)

            # 4. ACTUALIZAR PESOS (Optimización)
            # Ajustamos los pesos traseros (Hidden -> Output)
            self.weights_hidden_output += self.hidden_outputs.T.dot(output_delta)
            
            # Ajustamos los pesos delanteros (Input -> Hidden)
            self.weights_input_hidden += training_inputs.T.dot(hidden_delta)

# --- DATOS DE ENTRENAMIENTO (LORE: ESCUDO DE VACÍO) ---

# Inputs: [Frecuencia A, Frecuencia B]
training_inputs = np.array([
    [0, 0], # Apagado
    [0, 1], # Solo B activo
    [1, 0], # Solo A activo
    [1, 1]  # Sobrecarga
])

# Outputs: [¿Escudo Estable?] (1 = Sí, 0 = No)
# Esto es un problema XOR (Exclusive OR)
training_outputs = np.array([[0], [1], [1], [0]])

# --- EJECUCIÓN ---

if __name__ == "__main__":
    # Creamos una red con:
    # 2 neuronas de entrada
    # 4 neuronas en la capa oculta (¡El subconsciente de la máquina!)
    # 1 neurona de salida
    cogitator = CogitatorComplejo(input_nodes=2, hidden_nodes=4, output_nodes=1)

    # Entrenamos (Necesitamos más iteraciones para problemas no lineales)
    cogitator.train(training_inputs, training_outputs, 60000)

    print("\n" + "="*40)
    print("PRUEBA DE CAMPO DEL ESCUDO DE VACÍO:")
    
    # Probamos los 4 casos
    test_cases = np.array(
            [[0, 0], [0, 1], [1, 0], [1, 1], [0.5, 0.8], [0.1, 0.8]]
            )
    
    for case in test_cases:
        prediction = cogitator.think(case)
        status = "ESTABLE" if prediction > 0.5 else "FALLO CRÍTICO"
        print(f"Entrada {case} -> Probabilidad: {prediction[0]:.4f} -> Estado: {status}")
