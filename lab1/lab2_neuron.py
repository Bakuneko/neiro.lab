# Обучим один нейрон на задачу классификации двух классов с ТРЕМЯ признаками
# %matplotlib qt

import pandas as pd  # библиотека pandas нужна для работы с данными
import matplotlib.pyplot as plt  # matplotlib для построения графиков
import numpy as np  # numpy для работы с векторами и матрицами
from mpl_toolkits.mplot3d import Axes3D  # для трёхмерных графиков

# Считываем данные
df = pd.read_csv('data.csv')

# смотрим что в них
print(df.head())

# выделим целевую переменную в отдельную переменную
y = df.iloc[:, 4].values

# так как ответы у нас строки - нужно перейти к численным значениям
y = np.where(y == "Iris-setosa", 1, -1)

# ИЗМЕНЕНИЕ 1: берем ТРИ признака (столбцы 0, 1, 2)
X = df.iloc[:, [0, 1, 2]].values

# Признаки в X, ответы в y - смотрим на задачу в трёхмерном пространстве
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(X[y==1, 0], X[y==1, 1], X[y==1, 2], color='red', marker='o')
ax.scatter(X[y==-1, 0], X[y==-1, 1], X[y==-1, 2], color='blue', marker='x')
ax.set_xlabel('признак 1')
ax.set_ylabel('признак 2')
ax.set_zlabel('признак 3')

# переходим к созданию нейрона
# функция нейрона:
# значение = w1*признак1 + w2*признак2 + w3*признак3 + w0
# ответ = 1, если значение >= 0, иначе -1

# ИЗМЕНЕНИЕ 2: добавлено слагаемое w[3]*x[2]
def neuron(w, x):
    if((w[1]*x[0] + w[2]*x[1] + w[3]*x[2] + w[0]) >= 0):
        predict = 1
    else:
        predict = -1
    return predict

# проверим как это работает (веса зададим пока произвольно)
# ИЗМЕНЕНИЕ 3: теперь весов 4 (w0 и по одному на каждый из трёх признаков)
w = np.array([0, 0.1, 0.4, 0.2])
print(neuron(w, X[1]))  # вывод ответа нейрона для примера с номером 1

# теперь создадим процедуру обучения
# корректировка веса производится по выражению:
# w_new = w_old + eta*x*y

# зададим начальные значения весов
# ИЗМЕНЕНИЕ 4: 4 случайных веса вместо 3
w = np.random.random(4)
eta = 0.01  # скорость обучения
w_iter = []  # сюда будем добавлять веса, чтобы потом построить график
for xi, target, j in zip(X, y, range(X.shape[0])):
    predict = neuron(w, xi)
    w[1:] += (eta * (target - predict)) * xi  # правило обучения не меняется:
    w[0] += eta * (target - predict)          # w[1:] сам работает с 3 признаками
    # каждую 10ю итерацию будем сохранять набор весов в специальном списке
    if(j % 10 == 0):
        w_iter.append(w.tolist())

# посчитаем ошибки
sum_err = 0
for xi, target in zip(X, y):
    predict = neuron(w, xi)
    sum_err += (target - predict)/2

print("Всего ошибок: ", sum_err)

# визуализируем процесс обучения
# ИЗМЕНЕНИЕ 5: с тремя признаками разделяющая граница - это уже не линия,
# а ПЛОСКОСТЬ: w1*x + w2*y + w3*z + w0 = 0  =>  z = -(w1*x + w2*y + w0)/w3
xl = np.linspace(min(X[:,0]), max(X[:,0]))
yl = np.linspace(min(X[:,1]), max(X[:,1]))
xl, yl = np.meshgrid(xl, yl)  # сетка координат x, y для построения плоскости

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(X[y==1, 0], X[y==1, 1], X[y==1, 2], color='red', marker='o')
ax.scatter(X[y==-1, 0], X[y==-1, 1], X[y==-1, 2], color='blue', marker='x')
ax.set_xlabel('признак 1')
ax.set_ylabel('признак 2')
ax.set_zlabel('признак 3')

# в цикле берём сохранённые веса и рисуем разделяющую плоскость
surf = None
label = None
for i, w in zip(range(len(w_iter)), w_iter):
    zl = -(xl*w[1] + yl*w[2] + w[0]) / w[3]  # уравнение плоскости
    if surf is not None:
        surf.remove()   # убираем предыдущую плоскость, чтобы видеть движение
    if label is not None:
        label.remove()
    surf = ax.plot_surface(xl, yl, zl, alpha=0.3, color='green')
    label = ax.text(xl[0,-1], yl[0,-1], zl[0,-1], str(i), fontsize=10, color='gray')
    plt.pause(1)

ax.text(xl[0,-1], yl[0,-1], zl[0,-1], 'END', fontsize=14, color='red')
plt.show()