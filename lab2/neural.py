import numpy as np

class Perceptron:
    def __init__(self, inputSize, hiddenSizes, outputSize):
        # hiddenSizes теперь СПИСОК: число нейронов в каждом скрытом слое,
        # например [10, 8] - два скрытых слоя, [12, 8, 6] - три.
        # Для совместимости: если передали одно число - скрытый слой один.
        if np.isscalar(hiddenSizes):
            hiddenSizes = [hiddenSizes]
        self.hiddenSizes = list(hiddenSizes)

        # создаем матрицы весов ВСЕХ скрытых слоев и храним их в списке
        # размеры соседних слоев: вход -> скр.1 -> скр.2 -> ...
        sizes = [inputSize] + self.hiddenSizes
        self.Wh = []
        for i in range(len(self.hiddenSizes)):
            n_in, n_out = sizes[i], sizes[i+1]
            W = np.zeros((1+n_in, n_out))
            # пороги w0 задаем случайными числами
            W[0,:] = np.random.randint(0, 3, size=(n_out))
            # остальные веса задаем случайно -1, 0 или 1
            W[1:,:] = np.random.randint(-1, 2, size=(n_in, n_out))
            self.Wh.append(W)

        # случайно инициализируем веса выходного слоя
        # его вход - выходы ПОСЛЕДНЕГО скрытого слоя
        self.Wout = np.random.randint(0, 2, size=(1+self.hiddenSizes[-1], outputSize)).astype(np.float64)

    def predict(self, Xp):
        # прямой проход последовательно через все скрытые слои
        hidden_predict = []  # выходы каждого скрытого слоя
        a = Xp
        for W in self.Wh:
            a = np.where((np.dot(a, W[1:,:]) + W[0,:]) >= 0.0, 1, -1).astype(np.float64)
            hidden_predict.append(a)
        # выходной слой: вход - выходы последнего скрытого слоя
        out = np.where((np.dot(a, self.Wout[1:,:]) + self.Wout[0,:]) >= 0.0, 1, -1).astype(np.float64)
        return out, hidden_predict

    def train(self, X, y, n_iter=5, eta=0.01):
        # обучаются по-прежнему только веса выходного слоя,
        # скрытые слои остаются со случайными фиксированными весами
        for i in range(n_iter):
            print(self.Wout.reshape(1, -1))
            for xi, target in zip(X, y):
                pr, hidden = self.predict(xi)
                h = hidden[-1]  # выходы последнего скрытого слоя
                self.Wout[1:] += ((eta * (target - pr)) * h).reshape(-1, 1)
                self.Wout[0] += eta * (target - pr)
        return self