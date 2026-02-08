import numpy as np
import matplotlib.pyplot as plt

def generate_training_data():
    X = np.random.randint(1, 11, size=(20, 2))
    y = np.array([0 if x[0] + x[1] < 10 else 1 for x in X])
    return X, y

def plot_data(X, y):
    for i in range(len(X)):
        color = 'blue' if y[i] == 0 else 'red'
        plt.scatter(X[i,0], X[i,1], color=color)
    plt.show()

if __name__ == "__main__":
    X, y = generate_training_data()
    plot_data(X, y)
