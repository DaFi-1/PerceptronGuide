import matplotlib.pyplot as plt
import numpy as np

# --- Logic gate data ---
logic_gates = {
    'AND': {'x': [0, 0, 1, 1], 'y': [0, 1, 0, 1], 'z': [0, 0, 0, 1]},
    'OR':  {'x': [0, 0, 1, 1], 'y': [0, 1, 0, 1], 'z': [0, 1, 1, 1]},
    'XOR': {'x': [0, 0, 1, 1], 'y': [0, 1, 0, 1], 'z': [0, 1, 1, 0]},
    'XNOR':{'x': [0, 0, 1, 1], 'y': [0, 1, 0, 1], 'z': [1, 0, 0, 1]},
}

# --- Perceptron class ---
class Perceptron:
    def __init__(self, n=0.003):
        self.w1 = 1.0
        self.w2 = 1.0
        self.b  = 1.0
        self.n  = n
    def predict(self, x1, x2):
        return 1 if (x1*self.w1 + x2*self.w2 + self.b) >= 0 else 0
    def train_step(self, X1, X2, Y):
        for x1, x2, y_true in zip(X1, X2, Y):
            y_pred = self.predict(x1, x2)
            self.w1 += self.n * (y_true - y_pred) * x1
            self.w2 += self.n * (y_true - y_pred) * x2
            self.b  += self.n * (y_true - y_pred)
    def accuracy(self, X1, X2, Y):
        preds = [self.predict(x1, x2) for x1, x2 in zip(X1, X2)]
        return sum(p == y for p, y in zip(preds, Y)) / len(Y) * 100

# Create 4 perceptrons (one for each logic gate)
perceptrons = {gate: Perceptron(n=0.02) for gate in logic_gates}

# Create subplots
fig, axes = plt.subplots(2, 2, figsize=(10, 9))  # mais altura para a explicação
axes = axes.flatten()

# Adjust spacing (avoids overlapping titles)
plt.subplots_adjust(hspace=0.5, wspace=0.4)

# Explanations for each gate
explanations = {
    'AND': "AND gate outputs 1 only if both inputs are 1.",
    'OR': "OR gate outputs 1 if at least one input is 1.",
    'XOR': "XOR gate outputs 1 only if inputs are different.",
    'XNOR': "XNOR gate outputs 1 only if inputs are equal.",
}

# Training animation
epochs = 100
for epoch in range(epochs):
    for idx, (gate_name, data) in enumerate(logic_gates.items()):
        ax = axes[idx]
        ax.clear()

        # Train 1 epoch
        perceptrons[gate_name].train_step(data['x'], data['y'], data['z'])

        # Get weights and accuracy
        w1, w2, b = perceptrons[gate_name].w1, perceptrons[gate_name].w2, perceptrons[gate_name].b
        acc = perceptrons[gate_name].accuracy(data['x'], data['y'], data['z'])

        # Decision boundary line
        x_vals = np.linspace(-0.2, 1.2, 10)
        if w2 != 0:
            y_vals = [(-w1 * x - b) / w2 for x in x_vals]
            ax.plot(x_vals, y_vals, color='black')
            ax.fill_between(x_vals, y_vals, 1.5, color='red', alpha=0.05)
            ax.fill_between(x_vals, y_vals, -0.5, color='blue', alpha=0.05)

        # Points
        for x, y, label in zip(data['x'], data['y'], data['z']):
            if label == 1:
                ax.scatter(x, y, color='red', edgecolor='black', s=100, marker='o')
            else:
                ax.scatter(x, y, color='blue', edgecolor='black', s=100, marker='s')

        # Title with info
        ax.set_title(
            f"{gate_name} - Epoch {epoch+1}\n"
            f"Accuracy: {acc:.1f}% | w1={w1:.2f}, w2={w2:.2f}, b={b:.2f}",
            fontsize=10
        )

        ax.set_xlim(-0.2, 1.2)
        ax.set_ylim(-0.2, 1.2)

    # Add explanation text below the plots, centered horizontally
    explanation_text = "\n".join([f"{name}: {txt}" for name, txt in explanations.items()])
    fig.text(0.5, 0.05, explanation_text, ha='center', fontsize=11, wrap=True)

    plt.pause(0.2)

plt.show()

