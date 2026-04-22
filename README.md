
# Classic Perceptron: The Definitive Guide

## 📝 Overview

This repository presents a classic implementation of the Perceptron — one of the most fundamental models in the history of neural networks. The goal is to provide a comprehensive, accessible, and straightforward guide, ideal for beginners or those wishing to review core concepts.

---

## 🔍 What is the Perceptron?

The **Perceptron** is an artificial neuron model proposed by Frank Rosenblatt in 1958. It forms the basis of modern neural networks and functions as a linear classifier, capable of separating data into two distinct categories with a line (or hyperplane).

---

## 🎞️ Images and Demonstrations

### Algorithm in action:
![Main project image](./resources/projectperceptronvideo.gif)

---

## 🧠 Mini Tutorial: How the Perceptron Works

### Perceptron Structure:
![Visual summary of perceptron structure](./resources/2025-08-08-152022_944x413_scrot.png)

1. **Initialization**:  
   - Start with small random weights (including bias `b`).  
   - Set a learning rate.

2. **For each training example `(x, y)`**:  
   - Compute weighted sum:  
     `z = w · x + b`  
   - Apply activation function (step):  
     `output = 1 if z > 0 else 0`  
   - Update weights if output is wrong:  
     ```
     error = y_expected - output
     w = w + (learning_rate * error * x)
     b = b + (learning_rate * error)
     ```

3. **Repeat**:  
   - Run for multiple epochs until all examples are classified correctly (or max epochs reached).

---

## 🧪 Tutorial: `Perceptron` Class in Python

![Perceptron Python code snippet](./resources/2025-08-08-152251_537x393_scrot.png)

Step-by-step commented explanation of the `Perceptron` class:

---

### 📦 Constructor

```python
def __init__(self, x1=None, x2=None, Yreal=None):
    self.x1      = x1
    self.x2      = x2
    self.w1      = 1.0
    self.w2      = 1.0
    self.b       = 1.0
    self.n       = 0.005  # Learning rate
    self.Yreal   = Yreal
    self.Ypredic = None
```

- `x1`, `x2`: inputs (features)  
- `w1`, `w2`: initialized weights (1.0)  
- `b`: bias, initialized to 1.0  
- `n`: learning rate  
- `Yreal`: true label  
- `Ypredic`: predicted output (calculated later)  

---

### ⚙️ Sum Function

```python
def sum_function(self):
    return ((self.x1 * self.w1) + (self.x2 * self.w2)) + self.b
```

Computes weighted sum of inputs plus bias:  
`z = x1 * w1 + x2 * w2 + b`

---

### 🔘 Activation Function (Step)

```python
def step_function(self):
    if self.sum_function() >= 0:
        self.Ypredic = 1
    else:
        self.Ypredic = 0
```

Outputs 1 if sum is ≥ 0, else 0.

---

### 🧠 Update Weights and Bias

```python
def update_weight_and_bias(self):
    self.w1 = self.w1 + self.n * (self.Yreal - self.Ypredic) * self.x1
    self.w2 = self.w2 + self.n * (self.Yreal - self.Ypredic) * self.x2
    self.b  = self.b  + self.n * (self.Yreal - self.Ypredic)
```

Updates weights and bias based on error:  
```
error = Yreal - Ypredic

w1 = w1 + learning_rate * error * x1  
w2 = w2 + learning_rate * error * x2  
b  = b  + learning_rate * error
```

---

### 📊 Basic Usage Example

```python
p = Perceptron(x1=1, x2=0, Yreal=1)
p.step_function()           # Calculate predicted output
p.update_weight_and_bias()  # Update weights if error exists
print(p.w1, p.w2, p.b)      # Print updated weights and bias
```

---

# Tutorial: Perceptron for Logic Gates (AND, OR, XOR, XNOR)

![Perceptron training animation](./resources/perceptron_training-and-xor-or-xnor.gif)

## Logic Gates and Linearly Separable Problems

- **AND** and **OR** gates are linearly separable problems, so the perceptron can learn them easily.  
- **XOR** and **XNOR** are **not** linearly separable, so a single-layer perceptron cannot perfectly solve them, but it still tries to minimize errors.

---

## 📘 Flashcards: Quick Questions

Use this section as flashcards to review important concepts:

- **Who created the Perceptron?**  
  Frank Rosenblatt.

- **When was the Perceptron created?**  
  1958.

- **Main characteristics of the Perceptron?**  
  Linear classifier, step activation function, supervised learning, updates weights based on error.

- **Who implemented the first physical Perceptron?**  
  Frank Rosenblatt and his team.

- **What was the first Perceptron's name?**  
  Mark I Perceptron.

- **Purpose of Mark I Perceptron?**  
  To recognize simple visual patterns like letters and geometric shapes.

- **Formula for sum function?**  
  `z = w · x + b` (dot product plus bias)

- **Formula for activation function?**  
  `f(z) = 1 if z > 0 else 0` (step function)

- **Formula for bias update?**  
  `b = b + (learning_rate * error)`

- **Formula for weight update?**  
  `w = w + (learning_rate * error * x)`

- **Formula for error?**  
  `error = y_expected - y_predicted`

- **Purpose of learning rate?**  
  Controls how much weights and bias are adjusted per update. Smaller values slow learning; larger can cause instability.

- **Purpose of bias?**  
  Allows shifting the decision boundary so the model can learn patterns not passing through the origin.

- **Purpose of sum function?**  
  Calculates the total input to the neuron by combining weighted inputs and bias.

- **Purpose of activation function?**  
  Determines whether the neuron "fires" (outputs 1) or not (outputs 0) based on the weighted sum.

- **What variables move the decision boundary line?**  
  Weights (`w`) control slope, bias (`b`) controls vertical shift.

- **Does the weight measure the importance of each input feature?**  
  Yes, larger weights mean greater influence on the final decision.

---
