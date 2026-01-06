import torch
import torch.nn as nn
import torch.optim as optim

# Semilla para reproducibilidad (La voluntad de la Supermente es absoluta)
torch.manual_seed(42)

# ==========================================
# 1. DEFINICIÓN DEL ORGANISMO (La Red)
# ==========================================


class CerebradoZerg(nn.Module):
    def __init__(self):
        super(CerebradoZerg, self).__init__()

        # --- ARQUITECTURA ---
        # Capa 1: De 3 Inputs (Zerglings, Mejoras, Tanques) -> a 5 Neuronas Ocultas
        # nn.Linear hace automáticamente: (Inputs * Pesos) + Bias
        self.capa_oculta = nn.Linear(3, 5)

        # Capa 2: De 5 Neuronas Ocultas -> a 1 Output (Victoria?)
        self.capa_salida = nn.Linear(5, 1)

        # Funciones de activación
        self.sigmoid = nn.Sigmoid()
        self.relu = (
            nn.ReLU()
        )  # ReLU es popular en capas ocultas (convierte negativos a 0)

    def forward(self, x):
        """
        El equivalente a nuestra función 'think'.
        PyTorch requiere que se llame 'forward'.
        """
        # Pasa por la capa oculta y aplica ReLU (Evolución de agresividad)
        x = self.relu(self.capa_oculta(x))

        # Pasa a la salida y aplica Sigmoide para obtener probabilidad 0-1
        x = self.sigmoid(self.capa_salida(x))
        return x


# ==========================================
# 2. DATOS DE ENTRENAMIENTO (Experiencia de Batalla)
# ==========================================

# Notar la 'T' mayúscula. PyTorch usa Tensores (FloatTensors).
# [Zerglings, Mejoras, Tanques]
datos_batalla = torch.tensor(
    [
        [0.1, 0.0, 1.0],  # A: Pocos lings, sin mejoras, contra Tanques -> Suicidio
        [
            0.8,
            1.0,
            0.0,
        ],  # B: El enjambre llega, full mejoras, sin tanques -> Victoria segura
        [
            0.5,
            0.5,
            0.0,
        ],  # C: Grupo medio, mejoras medias, marines a pie -> Victoria probable
        [
            0.9,
            0.0,
            1.0,
        ],  # D: Muchos lings, pero sin mejoras y contra Tanques -> Derrota (daño de área)
        [
            0.2,
            1.0,
            0.0,
        ],  # E: Pocos lings, pero muy fuertes, sin tanques -> Victoria ajustada
    ],
    dtype=torch.float32,
)

# Resultados reales [Victoria 0/1]
# Notar que D es derrota: Muchos números no sirven contra daño de área (Tanques) sin mejoras de armadura.
resultados_reales = torch.tensor(
    [
        [0],  # A (Perdió)
        [1],  # B (Ganó)
        [1],  # C (Ganó)
        [0],  # D (Perdió - Interesante para la IA)
        [1],  # E (Ganó)
    ],
    dtype=torch.float32,
)

# ==========================================
# 3. EL RITO DE EVOLUCIÓN (Entrenamiento)
# ==========================================

# Instanciamos la red
cerebrado = CerebradoZerg()

# Criterio de Error (Loss Function)
# BCELoss = Binary Cross Entropy (Estándar para Sí/No)
# Mide qué tan lejos está la predicción (0.8) de la realidad (1.0)
criterio = nn.BCELoss()

# El Optimizador (El encargado de ajustar los pesos)
# Adam es un algoritmo inteligente que ajusta la velocidad de aprendizaje solo.
# lr = Learning Rate (Qué tan rápido cambiamos de opinión)
optimizador = optim.Adam(cerebrado.parameters(), lr=0.01)

print("--- INICIANDO EVOLUCIÓN GENÉTICA ---")

for epoch in range(2000):
    # A. PENSAR (Forward Pass)
    prediccion = cerebrado(datos_batalla)

    # B. CALCULAR ERROR (Loss)
    loss = criterio(prediccion, resultados_reales)

    # C. REINICIAR CULPAS (Zero Gradients)
    # PyTorch acumula gradientes por defecto. Hay que limpiarlos antes de cada paso.
    optimizador.zero_grad()

    # D. BACKPROPAGATION AUTOMÁTICO (La magia)
    # PyTorch recorre el grafo hacia atrás y calcula las derivadas parciales
    # para cada peso en toda la red. ¡Una sola línea!
    loss.backward()

    # E. EVOLUCIONAR (Update Weights)
    # El optimizador usa los gradientes calculados para ajustar los pesos
    optimizador.step()

    if epoch % 500 == 0:
        print(f"Era {epoch}: Estrés Psiónico (Error) = {loss.item():.4f}")

# ==========================================
# 4. PRUEBA DE CAMPO
# ==========================================

print("\n" + "=" * 30)
print("LA SUPERMENTE EVALÚA NUEVAS TÁCTICAS:")

# Caso Nuevo: Muchos zerglings (0.9), Full mejoras (1.0), Contra Tanques (1.0)
# Antes (Caso D) perdimos con muchos lings contra tanques porque no tenían mejoras.
# ¿Aprenderá la red que las Mejoras + Números pueden vencer a los Tanques?
caso_nuevo = torch.tensor([0.9, 1.0, 1.0])

# .detach() saca el tensor del grafo de gradientes para poder imprimirlo limpio
probabilidad = cerebrado(caso_nuevo).item()

print(f"Situación: {caso_nuevo.tolist()}")
print(f"Probabilidad de Victoria: {probabilidad:.4f}")

if probabilidad > 0.5:
    print(">> ORDEN: ¡ATACAR! Por el Enjambre.")
else:
    print(">> ORDEN: RETIRADA. Se requiere más gas vespeno.")
