# -*- coding: utf-8 -*-
"""
Created on Sun Nov 22 20:40:48 2026

@author: Oleg
"""
# %matplotlib qt
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import matplotlib
matplotlib.use('Agg')

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

torch.manual_seed(42)  # для воспроизводимости результатов


n = 14  # номер варианта: нечетный - классификация, четный - регрессия


# 1. Загружаем данные
df = pd.read_csv('dataset_simple.csv')
print(df.head())


# Классификация: Tanh на выходе, ответы -1/+1
class NNet(nn.Module):
    def __init__(self, in_size, hidden_size, out_size):
        nn.Module.__init__(self)
        self.layers = nn.Sequential(nn.Linear(in_size, hidden_size),
                                    nn.Tanh(),
                                    nn.Linear(hidden_size, out_size),
                                    nn.Tanh())
    def forward(self, X):
        return self.layers(X)


# Регрессия: выход - сумматор
class NNet_regression(nn.Module):
    def __init__(self, in_size, hidden_size, out_size):
        nn.Module.__init__(self)
        self.layers = nn.Sequential(nn.Linear(in_size, hidden_size),
                                    nn.ReLU(),
                                    nn.Linear(hidden_size, out_size))
    def forward(self, X):
        return self.layers(X)


if (n % 2) == 1:
    print('Задача классификации: купит / не купит по возрасту и доходу')

    # X - возраст и доход (столбцы 0, 1), y - will_buy (столбец 2)
    X_raw = df.iloc[:, [0, 1]].values.astype(np.float32)
    y_raw = df.iloc[:, 2].values
    # метки 0/1 переводим в -1/+1, т.к. выход сети Tanh лежит в [-1, 1]
    y = torch.Tensor(np.where(y_raw == 1, 1, -1).reshape(-1, 1))

    # Стандартизуем признаки
    X_mean = X_raw.mean(axis=0)
    X_std = X_raw.std(axis=0)
    X = torch.Tensor((X_raw - X_mean) / X_std)

    inputSize = X.shape[1]   # 2 признака: возраст и доход
    hiddenSizes = 5          # число нейронов скрытого слоя
    outputSize = 1           # один нейрон: >=0 купит, <0 не купит

    net = NNet(inputSize, hiddenSizes, outputSize)
    lossFn = nn.MSELoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.05)

    epohs = 300
    for i in range(epohs):
        pred = net.forward(X)      # прямой проход
        loss = lossFn(pred, y)     # ошибка
        optimizer.zero_grad()      # обнуляем градиенты
        loss.backward()
        optimizer.step()
        if i % 50 == 0:
            print('Ошибка на ' + str(i+1) + ' итерации: ', loss.item())

    # считаем количество ошибочно классифицированных примеров
    with torch.no_grad():
        pred = net.forward(X)
    pred = torch.Tensor(np.where(pred >= 0, 1, -1).reshape(-1, 1))
    err = sum(abs(y - pred)) / 2
    print('\nОшибок (количество несовпавших ответов): ', int(err.item()))

    # пример: предсказание для новых покупателей
    new = np.array([[30, 36000], [45, 60000], [28, 50000]], dtype=np.float32)
    with torch.no_grad():
        p = net.forward(torch.Tensor((new - X_mean) / X_std))
    print('Предсказания для новых покупателей:',
          np.where(p.numpy() >= 0, 'купит', 'не купит').ravel())

    # график данных: два класса (сохраняем в файл)
    plt.figure()
    plt.scatter(X_raw[y_raw == 1, 0], X_raw[y_raw == 1, 1],
                color='red', marker='o', label='купит')
    plt.scatter(X_raw[y_raw == 0, 0], X_raw[y_raw == 0, 1],
                color='blue', marker='x', label='не купит')
    plt.xlabel('возраст')
    plt.ylabel('доход')
    plt.legend()

    plt.savefig('graph_classification.png', dpi=150)
    plt.close()

else:
    print('Задача регрессии: предсказание дохода по возрасту')

    # X - возраст (столбец 0), y - доход (столбец 1)
    X_raw = df.iloc[:, [0]].values.astype(np.float32)
    y_raw = df.iloc[:, [1]].values.astype(np.float32)

    # нормализуем и вход, и выход (иначе градиенты будут огромными)
    X_mean, X_std = X_raw.mean(), X_raw.std()
    y_mean, y_std = y_raw.mean(), y_raw.std()
    X = torch.Tensor((X_raw - X_mean) / X_std)
    y = torch.Tensor((y_raw - y_mean) / y_std)

    inputSize = 1
    hiddenSizes = 10
    outputSize = 1

    net = NNet_regression(inputSize, hiddenSizes, outputSize)
    lossFn = nn.MSELoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.05)

    epohs = 1000
    for i in range(epohs):
        pred = net.forward(X)
        loss = lossFn(pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if i % 100 == 0:
            print('Ошибка на ' + str(i+1) + ' итерации: ', loss.item())

    # возвращаем предсказания в реальные рубли
    with torch.no_grad():
        pred = net.forward(X)
    pred_real = pred.numpy() * y_std + y_mean
    err = np.mean(abs(y_raw - pred_real))   # MAE
    print('\nОшибка (MAE), руб.: ', err)

    # пример: доход для возраста 40 лет
    with torch.no_grad():
        p40 = net.forward(torch.Tensor([[(40.0 - X_mean) / X_std]]))
    print('Предсказанный доход в 40 лет:', float(p40.squeeze().numpy() * y_std + y_mean))

    # график: данные и кривая сети
    plt.figure()
    plt.scatter(X_raw, y_raw, marker='o', label='данные')
    
    ages = np.linspace(X_raw.min(), X_raw.max(), 100).reshape(-1, 1).astype(np.float32)
    
    with torch.no_grad():
        line = net.forward(torch.Tensor((ages - X_mean) / X_std)).numpy() * y_std + y_mean
    
    plt.plot(ages, line, 'r', label='предсказание сети')
    plt.xlabel('возраст')
    plt.ylabel('доход')
    plt.legend()
    
    plt.savefig('graph_income_by_age.png', dpi=150)
    plt.close()