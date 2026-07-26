import numpy as np
import matplotlib.pyplot as plt

P_matrix = np.array([[4.6074554, 1.49740096, 5.80266046, 0.99189224],
                     [1.49740096, 0.81703147, 2.61779592, 0.51179642],
                     [5.80266046, 2.61779592, 11.29182733, 1.87117709],
                     [0.99189224, 0.51179642, 1.87117709, 0.37041435]])
max_x = 0.9
max_angle = 0.8
plt.ion()
fig, ax = plt.subplots(figsize=(5, 4))
ax.set_xlim(-max_x, max_x)
ax.set_ylim(-max_angle, max_angle)
ax.set_xlabel('$x$', fontsize=14)
ax.set_ylabel('$\\theta$', fontsize=14)
ax.set_title('Offline Static')

cP = P_matrix

tP = np.zeros((2, 2))

tP[0][0] = cP[0][0]
tP[1][1] = cP[2][2]
tP[0][1] = cP[0][2]
tP[1][0] = cP[0][2]

wp, vp = np.linalg.eig(tP)
theta = np.linspace(-np.pi, np.pi, 1000)

ty1 = (np.cos(theta)) / np.sqrt(wp[0])
ty2 = (np.sin(theta)) / np.sqrt(wp[1])

ty = np.stack((ty1, ty2))
tQ = np.linalg.inv(vp.transpose())
tx = np.matmul(tQ, ty)

tx1 = np.array(tx[0]).flatten()
tx2 = np.array(tx[1]).flatten()

envelope = ax.plot(tx1, tx2, linewidth=1, color='black', label="Safety Envelope")

x_min = -0.9
x_max = 0.9
y_min = -0.85
y_max = 0.85
offset = 0.05

ax.vlines(x=x_min, ymin=y_min-offset, ymax=y_max + offset, color='black', linewidth=1.5)
ax.vlines(x=x_max, ymin=y_min-offset, ymax=y_max + offset, color='black', linewidth=1.5)
ax.hlines(y=y_min, xmin=x_min-offset, xmax=x_max + offset, color='black', linewidth=1.5)
ax.hlines(y=y_max, xmin=x_min-offset, xmax=x_max + offset, color='black', linewidth=1.5)

ax.scatter(0, 0, color='green', s=50, marker='o', label="Equilibrium Point")
plt.xlim(-1.1, 1.1)
plt.ylim(-1.0, 1.0)
plt.tight_layout()
plt.legend(loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.3))
plt.subplots_adjust(bottom=0.2)

plt.show()
# plt.savefig("safety_envelope.png", dpi=300)

