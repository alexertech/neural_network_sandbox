import numpy as np

# Semilla aleatoria para que los resultados sean reproducibles en tu máquina
np.random.seed(40000) 

def sigmoid(x):
    """
    La Función de Activación.
    Convierte cualquier número (ej: 453 o -12) en un valor entre 0 y 1.
    Imagina esto como el 'Auspex Scanner' normalizando los datos.
    Fórmula: 1 / (1 + e^-x)
    """
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    """
    La derivada de la Sigmoide.
    Se usa durante el entrenamiento para calcular 'cuánto nos equivocamos'.
    Nos dice en qué dirección ajustar los pesos.
    """
    return x * (1 - x)

class ServidorCognitivo:
    def __init__(self):
        # --- INICIALIZACIÓN DEL CEREBRO ---
        
        # Tenemos 3 neuronas de entrada (Munición, Armadura, Fe)
        # Y 1 neurona de salida (Probabilidad de Vida)
        # Inicializamos los pesos aleatoriamente.
        
        # Matriz de 3x1 con valores entre -1 y 1
        self.synaptic_weights = 2 * np.random.random((3, 1)) - 1

    def think(self, inputs):
        """
        Proceso de FEED FORWARD (Pensar).
        Pasa los inputs a través de la red neuronal para obtener una predicción.
        """
        
        # Convertimos inputs a float por si acaso
        inputs = inputs.astype(float)
        
        # PRODUCTO PUNTO (Dot Product):
        # Multiplicamos cada input por su peso correspondiente y los sumamos.
        # Formula: (Munición * Peso1) + (Armadura * Peso2) + (Fe * Peso3)
        weighted_sum = np.dot(inputs, self.synaptic_weights)
        
        # Pasamos esa suma por la función de activación para obtener 0-1
        output = sigmoid(weighted_sum)
        return output

    def train(self, training_inputs, training_outputs, training_iterations):
        """
        Proceso de BACKPROPAGATION (Entrenar).
        Ajusta los pesos basándose en el error cometido.
        """
        print(f"--- Iniciando Rito de Aprendizaje ({training_iterations} iteraciones) ---")
        
        for iteration in range(training_iterations):
            # 1. PENSAR (Hacer una predicción con los pesos actuales)
            output = self.think(training_inputs)

            # 2. CALCULAR ERROR (¿Qué tan lejos estuvimos de la verdad?)
            error = training_outputs - output

            # 3. AJUSTE (El núcleo del aprendizaje)
            # Multiplicamos el error por la entrada y por la derivada (gradiente).
            # Si el error es grande, el ajuste es grande.
            # Si la entrada era 0, no ajustamos nada (porque ese input no contribuyó al error).
            adjustments = np.dot(training_inputs.T, error * sigmoid_derivative(output))

            # 4. ACTUALIZAR PESOS
            self.synaptic_weights += adjustments

# --- DATOS DE ENTRENAMIENTO (LORE) ---

# Inputs: [Munición, Armadura, Fe]
training_inputs = np.array([
    [0, 0, 1], # Caso A: Sin balas, armadura rota, pero MUCHA fe.
    [1, 1, 1], # Caso B: Tanque completo. Balas, armadura y fe al máximo.
    [1, 0, 1], # Caso C: Tiene balas y fe, pero armadura rota.
    [0, 1, 1]  # Caso D: Sin balas, pero buena armadura y fe.
])

# Outputs: [¿Sobrevivió?] (1 = Sí, 0 = No)
# En este escenario cruel, decidimos que SOLO sobrevives si tienes Munición (el primer input).
# La Fe y la Armadura ayudan, pero sin balas contra Tyranidos estás muerto.
# Nota cómo el output sigue exactamente al primer input. La IA debe "descubrir" esta regla sola.
training_outputs = np.array([[0, 1, 1, 0]]).T

# --- EJECUCIÓN ---

if __name__ == "__main__":
    # 1. Crear la red neuronal
    neural_network = ServidorCognitivo()

    print("Pesos sinápticos aleatorios al inicio (Ignorancia):")
    print(neural_network.synaptic_weights)
    print("\n")

    # 2. Entrenar la red
    # Le mostramos los ejemplos 20,000 veces para que ajuste sus pesos.
    neural_network.train(training_inputs, training_outputs, 20000)

    print("\nPesos sinápticos después del entrenamiento (Iluminación):")
    print(neural_network.synaptic_weights)
    print("\n" + "="*40 + "\n")

    # 3. PREDICCIÓN CON NUEVOS DATOS
    # Situación nueva: Un Marine con Munición al 100%, Armadura Rota (0%), Sin Fe (0%)
    input_new = np.array([1, 0, 0]) 
    

    print(neural_network.think(np.array([0, 1, 1])))
    print(neural_network.think(np.array([1, 0, 1])))
    
    #print(f"Analizando situación nueva: Munición={input_new[0]}, Armadura={input_new[1]}, Fe={input_new[2]}")
    #print(f"Probabilidad de Supervivencia calculada: {prediction[0]:.8f}")
    
    #if prediction > 0.9:
    #    print(">> RESULTADO: El Marine vivirá para purgar otro día.")
    #else:
    #    print(">> RESULTADO: Preparen el sarcófago (o la bolsa para cadáveres).")
