import numpy as np

def sigmoid(x):
    """
    Función de activación: convierte cualquier valor a rango 0-1
    Piénsalo como un 'suavizador' de decisiones
    """
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    """
    Derivada de sigmoid: necesaria para backpropagation
    Mide qué tan 'sensible' es la neurona al cambio
    """
    return x * (1 - x)

# ═══════════════════════════════════════════════════════
# DATASET: Aventureros y sus destinos
# ═══════════════════════════════════════════════════════
X = np.array([
    [2, 0, 0],  # Novato sin equipo → MUERTE
    [2, 3, 1],  # Novato equipado → SOBREVIVE
    [5, 1, 0],  # Medio sin armadura → MUERTE
    [5, 2, 1],  # Medio equipado → SOBREVIVE
    [8, 0, 0],  # Veterano temerario → SOBREVIVE (experiencia compensa)
    [8, 2, 1],  # Veterano preparado → SOBREVIVE
    [10, 4, 1], # Héroe legendario → SOBREVIVE
    [1, 0, 0],  # Carne de cañón → MUERTE
])

y = np.array([[0], [1], [0], [1], [1], [1], [1], [0]])

# Normalización: escala todos los valores a 0-1 para que la red aprenda mejor
X = X / np.array([10, 5, 1])

# ═══════════════════════════════════════════════════════
# ARQUITECTURA DE LA RED
# ═══════════════════════════════════════════════════════
#
#     INPUT (3)        HIDDEN (4)       OUTPUT (1)
#                                    
#   ┌─────────┐                       ┌─────────┐
#   │ Nivel   │──┐                    │         │
#   └─────────┘  │    ┌─────────┐    │Sobrevive│
#                ├───→│Neurona 1│──┐ │  (0/1)  │
#   ┌─────────┐  │    └─────────┘  │ │         │
#   │Pociones │──┤                  ├→│         │
#   └─────────┘  │    ┌─────────┐  │ └─────────┘
#                ├───→│Neurona 2│──┤
#   ┌─────────┐  │    └─────────┘  │
#   │ Armadura│──┤                  │
#   └─────────┘  │    ┌─────────┐  │
#                ├───→│Neurona 3│──┤
#                │    └─────────┘  │
#                │                  │
#                │    ┌─────────┐  │
#                └───→│Neurona 4│──┘
#                     └─────────┘
#
# ═══════════════════════════════════════════════════════

np.random.seed(42)
# Pesos: valores aleatorios entre -1 y 1
# w1: conecta INPUT → HIDDEN (3x4 = 12 conexiones)
# w2: conecta HIDDEN → OUTPUT (4x1 = 4 conexiones)
w1 = np.random.uniform(-1, 1, (3, 4))
w2 = np.random.uniform(-1, 1, (4, 1))
lr = 0.8  # Learning rate: qué tan 'agresivo' es el aprendizaje

print(">>> INICIANDO ENTRENAMIENTO DEL MACHINE-SPIRIT <<<")
print(">>> PESOS INICIALES ALEATORIOS ESTABLECIDOS <<<\n")

# ═══════════════════════════════════════════════════════
# CICLO DE ENTRENAMIENTO
# ═══════════════════════════════════════════════════════
for epoch in range(5000):
    
    # ───────────────────────────────────────────────────
    # FASE 1: FORWARD PASS (Propagación hacia adelante)
    # ───────────────────────────────────────────────────
    # Los datos fluyen desde la entrada hasta la salida
    
    # Paso 1: INPUT → HIDDEN
    # Multiplica entradas por pesos y aplica sigmoid
    hidden = sigmoid(np.dot(X, w1))
    # hidden.shape = (8, 4) → 8 aventureros, 4 neuronas ocultas
    
    # Paso 2: HIDDEN → OUTPUT
    # Las neuronas ocultas se combinan para dar el resultado final
    output = sigmoid(np.dot(hidden, w2))
    # output.shape = (8, 1) → 8 predicciones (una por aventurero)
    
    
    # ───────────────────────────────────────────────────
    # FASE 2: CÁLCULO DEL ERROR
    # ───────────────────────────────────────────────────
    # ¿Qué tan lejos estamos de la respuesta correcta?
    
    error = y - output
    # Si predijimos 0.3 y la respuesta era 1 → error = 0.7 (¡mal!)
    # Si predijimos 0.9 y la respuesta era 1 → error = 0.1 (¡bien!)
    
    
    # ───────────────────────────────────────────────────
    # FASE 3: BACKPROPAGATION (Propagación hacia atrás)
    # ───────────────────────────────────────────────────
    # El error viaja de regreso, ajustando pesos según su culpa
    #
    #   ERROR EN OUTPUT
    #        ↓
    #   ┌─────────┐
    #   │ Output  │ ← Ajusta w2
    #   └─────────┘
    #        ↑
    #   ERROR PROPAGADO
    #        ↓
    #   ┌─────────┐
    #   │ Hidden  │ ← Ajusta w1
    #   └─────────┘
    #
    
    # Paso 1: ¿Cuánto deben cambiar los pesos de salida (w2)?
    d_output = error * sigmoid_derivative(output)
    # sigmoid_derivative dice: "si la neurona está saturada (muy cerca de 0 o 1),
    # cambiar poco; si está en el medio (0.5), cambiar más"
    
    # Paso 2: Propagar el error hacia la capa oculta
    error_hidden = d_output.dot(w2.T)
    # Distribuye la culpa: cada neurona oculta recibe error proporcional
    # a cuánto contribuyó al error de salida
    
    d_hidden = error_hidden * sigmoid_derivative(hidden)
    # Aplica la misma lógica de sensibilidad a las neuronas ocultas
    
    
    # ───────────────────────────────────────────────────
    # FASE 4: ACTUALIZACIÓN DE PESOS
    # ───────────────────────────────────────────────────
    # Ajusta los pesos en la dirección que reduce el error
    
    # Actualiza w2 (HIDDEN → OUTPUT)
    w2 += hidden.T.dot(d_output) * lr
    # hidden.T.dot(d_output) calcula cuánto debe cambiar cada peso
    # lr controla el tamaño del paso (0.8 = pasos grandes)
    
    # Actualiza w1 (INPUT → HIDDEN)
    w1 += X.T.dot(d_hidden) * lr
    # Mismo proceso, pero para la primera capa
    
    
    # ───────────────────────────────────────────────────
    # MONITOREO DEL PROGRESO
    # ───────────────────────────────────────────────────
    if epoch % 1000 == 0:
        loss = np.mean(np.abs(error))
        print(f"Epoch {epoch:4d} | Error promedio: {loss:.4f}")
        print(f"            | Ejemplo: pred={output[0][0]:.3f} real={y[0][0]} (Novato sin equipo)")

print("\n>>> ENTRENAMIENTO COMPLETO <<<")
print(">>> PESOS OPTIMIZADOS MEDIANTE DESCENSO DE GRADIENTE <<<\n")

# ═══════════════════════════════════════════════════════
# RESULTADOS FINALES
# ═══════════════════════════════════════════════════════
print("--- PREDICCIONES EN DATASET DE ENTRENAMIENTO ---")
for i, pred in enumerate(output):
    real = y[i][0]
    status = "⚔️ SOBREVIVE" if pred > 0.5 else "💀 MUERE"
    real_status = "⚔️ SOBREVIVE" if real == 1 else "💀 MUERE"
    match = "✓" if (pred > 0.5) == real else "✗"
    print(f"Aventurero {i+1}: {status} (conf: {pred[0]:.1%}) | Real: {real_status} {match}")

# ═══════════════════════════════════════════════════════
# CASOS DE PRUEBA (datos que la red NUNCA vio)
# ═══════════════════════════════════════════════════════
print("\n--- GENERALIZANDO A CASOS NUEVOS ---")
test_cases = np.array([
    [3, 0, 0],   # Nivel bajo, sin recursos
    [7, 3, 1],   # Nivel alto, bien equipado
    [6, 1, 0],   # Nivel medio, equipo básico
]) / np.array([10, 5, 1])

test_descriptions = [
    "Aprendiz desarmado",
    "Guerrero veterano equipado",
    "Soldado con equipo básico"
]

for i, (case, desc) in enumerate(zip(test_cases, test_descriptions)):
    h = sigmoid(np.dot(case, w1))
    result = sigmoid(np.dot(h, w2))
    status = "⚔️ SOBREVIVE" if result > 0.5 else "💀 MUERE"
    print(f"{desc:30s}: {status} (confianza: {result[0]:.1%})")
