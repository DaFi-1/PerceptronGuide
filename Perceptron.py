import matplotlib.pyplot as plt
import os

dataset = {
    'x': [0, 0, 1, 1, 0.5,0.8],
    'y': [0, 1, 0, 1, 0.5,0.1],
    'z': [1, 1, 0, 0, 0,1],
}


def print_perceptron_ascii(epoch, corrects, wrongs, w1, w2, b):
    RESET = "\033[0m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    print(YELLOW + "════════════════════════════════════════════════════════════" + RESET)
    print(YELLOW + "║" + RESET, "           " + BLUE + "EPOCH", f"{epoch:^5}", RESET, " - " + CYAN + "PERCEPTRON STATUS" + RESET, "           " + YELLOW + " ║")
    print(YELLOW + "════════════════════════════════════════════════════════════" + RESET)
    print(YELLOW + "║" + RESET, GREEN + "CORRECTS:" + RESET, f"{corrects:<3}", " |", RED + "WRONGS:" + RESET, f"{wrongs:<3}", " " * 28 + YELLOW + "║")
    print("╟──────────────────────────────────────────────────────────╢")
    print(YELLOW + "║" + RESET, "           " + MAGENTA + "STRUCTURE OF A 2-INPUT PERCEPTRON" + RESET, "         " + YELLOW + "   ║")
    print(YELLOW + "║" + RESET, " " * 57 + YELLOW + "║")
    print(YELLOW + "║" + RESET, "     x1  ──▶── ( " + BLUE + "w1 =" + RESET, f"{w1:>6.3f}", ") " + " " * 26 + YELLOW + "║")
    print(YELLOW + "║" + RESET, "                   \\                                    " + YELLOW + " ║")
    print(YELLOW + "║" + RESET, "                    \\                                   " + YELLOW + " ║")
    print(YELLOW + "║" + RESET, "                     ╔══► " + CYAN + "SUM + BIAS =" + RESET, f"{b:>6.3f}", CYAN + " ◄══╗" + RESET + "      " + YELLOW + "║")
    print(YELLOW + "║" + RESET, "                    /                                    " + YELLOW + "║")
    print(YELLOW + "║" + RESET, "                   /                                     " + YELLOW + "║")
    print(YELLOW + "║" + RESET, "     x2  ──▶── ( " + BLUE + "w2 =" + RESET, f"{w2:>6.3f}", ")" + " " * 27 + YELLOW + "║")
    print(YELLOW + "║" + RESET, " " * 57 + YELLOW + "║")
    print(YELLOW + "║" + RESET, "     " + MAGENTA + "ACTIVATION FUNCTION" + RESET, "  ➜  " + GREEN + "OUTPUT" + RESET, " " * 15 + YELLOW + "     ║")
    print(YELLOW + "════════════════════════════════════════════════════════════" + RESET)
    print(f'######################### EPOCH {epoch} #########################')
    print(f'# CORRECTS: {corrects}')
    print(f'# WORONGS:  {wrongs}')
    print(f'# W1:       {w1}')
    print(f'# W2:       {w2}')
    print(f'# BIAS:     {b}')
    print(f'#############################################################')




class Perceptron:
    def __init__(self, x1=None, x2=None, Yreal=None):
        self.x1      = x1
        self.x2      = x2
        self.w1      = 1.0
        self.w2      = 1.0
        self.b       = 1.0
        self.n       = 0.005  #Learning rate 
        self.Yreal   = Yreal
        self.Ypredic = None

    def sum_function(self):
        return ((self.x1 * self.w1)  +
                (self.x2 * self.w2)) + self.b

    def step_function(self):
        if self.sum_function() >= 0:
            self.Ypredic = 1
        else:
            self.Ypredic = 0

    def update_weight_and_bias(self):
        self.w1 = self.w1 + self.n * (self.Yreal - self.Ypredic) * self.x1
        self.w2 = self.w2 + self.n * (self.Yreal - self.Ypredic) * self.x2
        self.b  = self.b  + self.n * (self.Yreal - self.Ypredic) 

    def winner(self):
        if self.Yreal == self.Ypredic:
            return 1
        return 0

    def worong(self):
        if self.Yreal != self.Ypredic:
            return 1
        return 0


perceptron = Perceptron()
corrects = 0
wrongs = 0


for epoch in range(1000):
    os.system('clear')
    corrects = 0
    wrongs = 0
    for i in range(len(dataset['x'])):
        perceptron.x1 = dataset['x'][i]
        perceptron.x2 = dataset['y'][i]
        perceptron.Yreal = dataset['z'][i]
        perceptron.step_function()
        perceptron.update_weight_and_bias()
        corrects += perceptron.winner()
        wrongs += perceptron.worong()
    w1 = perceptron.w1
    w2 = perceptron.w2
    b = perceptron.b
    print_perceptron_ascii(epoch, corrects, wrongs, w1, w2, b)

 
    if w2 != 0:
        x_vals = [0, 1]
        y_vals = [(-w1 * x - b) / w2 for x in x_vals]
        plt.plot(x_vals, y_vals, color='green', linestyle='-', linewidth=2, label='Decision Boundary')


        # Coloração de fundo por lado da reta
        x_fill = [0, 1]
        y_fill = [(-w1 * x - b) / w2 for x in x_vals]
        plt.fill_between(x_fill, y_fill, 1.2, color='blue', alpha=0.05)
        plt.fill_between(x_fill, y_fill, -0.2, color='red', alpha=0.05)

    # Pontos de dados
    for x, y, label in zip(dataset['x'], dataset['y'], dataset['z']):
        if label == 1:
            plt.scatter(x, y, color='red', edgecolor='black', s=100, marker='o')
            plt.text(x + 0.02, y + 0.02, 'Dog', color='red', fontsize=9)
        else:
            plt.scatter(x, y, color='blue', edgecolor='black', s=100, marker='s')
            plt.text(x + 0.02, y + 0.02, 'Cat', color='blue', fontsize=9)

    plt.pause(0.01)
    plt.clf()

plt.legend()
plt.show()



















