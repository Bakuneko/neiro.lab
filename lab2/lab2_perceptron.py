# -*- coding: utf-8 -*-
"""
Created on Fri Feb 26 20:24:56 2021

@author: AM4
"""
# Лабораторная работа 2: перцептрон Розенблатта
# Задание 1: класс Perceptron (файл neural.py) содержит более одного скрытого слоя

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from neural import Perceptron  # наш класс из файла neural.py (лежит рядом)

# загружаем и подготавливаем данные
df = pd.read_csv('data.csv')

# перемешиваем строки, чтобы классы шли вперемешку
df = df.iloc[np.random.permutation(len(df))]

# первые 100 примеров - обучающая выборка
y = df.iloc[0:100, 4].values
y = np.where(y == "Iris-setosa", 1, -1)
X = df.iloc[0:100, [0, 2]].values

inputSize = X.shape[1]  # количество входных сигналов равно количеству признаков задачи

# ИЗМЕНЕНИЕ: hiddenSizes теперь СПИСОК - два скрытых слоя (10 и 8 нейронов).
# Можно задать и больше слоев, например [12, 8, 6]
hiddenSizes = [20, 15]

outputSize = 1 if len(y.shape) else y.shape[1]  # количество выходных сигналов равно количеству классов задачи

# создаем сеть: вход -> скрытый слой 1 (10) -> скрытый слой 2 (8) -> выход (1)
# веса скрытых слоев случайные и фиксированные, создается внутри класса
nn = Perceptron(inputSize, hiddenSizes, outputSize)

# обучение: у перцептрона Розенблатта обучаются только веса выходного слоя
# (внутри train на каждой эпохе печатаются текущие веса Wout)
nn.train(X, y, n_iter=5, eta=0.01)

# посчитаем сколько ошибок делаем на всей выборке
y = df.iloc[:, 4].values
y = np.where(y == "Iris-setosa", 1, -1)
X = df.iloc[:, [0, 2]].values
pr, hidden = nn.predict(X)  # hidden - список выходов всех скрытых слоев

# посмотрим на архитектуру сети (размеры матриц весов)
print("Матрицы весов:", [W.shape for W in nn.Wh] + [nn.Wout.shape])

# считаем ошибки надежно: сравниваем предсказания с ответами
# (исходное sum(pr - y) может давать 0 при взаимном погашении +2 и -2)
print("Ошибок на всей выборке:", np.sum(pr != y.reshape(-1, 1)))

# далее оформляем все это в виде отдельного класса neural.py
