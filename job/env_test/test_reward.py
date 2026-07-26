import numpy as np
from matplotlib import pyplot as plt
G = np.linspace(0, 1000, 100)
y = -1 * (3.35506 * (np.log(G) ** 0.8353 - 3.7932)) ** 2

plt.plot(G, y)
plt.show()