import torch
import torch.nn as nn
import torch.optim as optim

torch.manual_seed(41)

# [Power, Time in Hell, Allies?] -> Corrupted?
datos = torch.tensor([
    # --- Casos predecibles ---
    [0.5, 0.1, 1],   # Half power, little time, allies -> SANE
    [0.3, 0.2, 1],   # Low power, little time, allies -> SANE
    [1.0, 1.0, 0],   # Full power, long time, alone -> CORRUPT
    [0.8, 0.8, 0],   # High power, long time, alone -> CORRUPT

    # --- Casos CONTRAINTUITIVOS (el poder corrompe) ---
    [1.0, 0.1, 1],   # Full power, little time, allies -> CORRUPT * (Leoric)
    [0.9, 0.2, 1],   # High power, little time, allies -> CORRUPT * (arrastra aliados)
    [0.2, 0.9, 0],   # Low power, long time, alone -> SANE * (no atrae demonios)
    [0.3, 0.7, 0],   # Low power, some time, alone -> SANE * (demasiado debil)

    # --- Mas casos para balance ---
    [0.6, 0.4, 1],   # Medium power, medium time, allies -> SANE
    [0.7, 0.6, 0],   # Good power, some time, alone -> CORRUPT
], dtype=torch.float32)

resultado = torch.tensor([
    [1], [1], [0], [0],  # Predecibles
    [0], [0], [1], [1],  # Contraintuitivos *
    [1], [0],            # Balance
], dtype=torch.float32)

# Layers
layer_hidden = nn.Linear(3, 5)
layer_out    = nn.Linear(5, 1)

# Setup
criterio = nn.BCELoss()
optimizador = optim.Adam(list(layer_hidden.parameters()) + list(layer_out.parameters()))


# Train
for epoch in range(1000):
    # Forward
    h = torch.relu(layer_hidden(datos))
    out = torch.sigmoid(layer_out(h))  # sigmoid for BCELoss

    # Loss
    loss = criterio(out, resultado)

    # Backward
    optimizador.zero_grad()
    loss.backward()
    optimizador.step()

    # Check Accruacy
    if epoch % 200 == 0:
        pred = (out > 0.5).float()
        acc = (pred == resultado).float().mean() * 100
        print(f"Epoch {epoch:4d} | Loss: {loss.item():.4f} | Acc: {acc:.0f}%")



# --- TEST ---
test = torch.tensor([[0.7, 0, 1]], dtype=torch.float32)  # OK Power, zero time, with allies

# Forward (same as training)
with torch.no_grad():  # With no grads
    h_test = torch.relu(layer_hidden(test))
    resultado_test = torch.sigmoid(layer_out(h_test))

# Result 
prob = resultado_test.item()
estado = "Sane" if prob > 0.5 else "Corrupt"
print(f"Hero with power=0.7, time=0, allies=YES -> {estado} ({prob:.1%})")


