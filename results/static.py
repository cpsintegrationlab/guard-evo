import matplotlib.pyplot as plt
import matplotlib.patches as patches
from shapely.geometry import Polygon, Point
from shapely.affinity import scale, rotate
import numpy as np
import math



x_min = -100
x_max = 100
y_min = -100
y_max = 100

rect = Polygon([(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)])



P_matrix = np.array([[1.046440742874939e-04, -0.096124884222980, -1.421729490801202e-05],
                     [-0.096124884222980, 1.989641531668517e+03, 0.294275285162613],
                     [-1.421729490801202e-05, 0.294275285162613, 1.435246159282921e-04]])



cP = P_matrix

tP = np.zeros((2, 2))

# tP[0][0] = cP[0][0]
# tP[1][1] = cP[2][2]
# tP[0][1] = cP[0][2]
# tP[1][0] = cP[0][2]


tP[0][0] = cP[1][0]
tP[1][1] = cP[2][2]
tP[0][1] = cP[0][2]
tP[1][0] = cP[0][2]

wp, vp = np.linalg.eig(tP)

angle = math.atan2(vp[0][1], vp[0][0])
angle = -1 * math.degrees(angle)

# Create an ellipse:
ellipse = Point(0, 0).buffer(1)
ellipse = scale(ellipse, math.sqrt(1/wp[0]), math.sqrt(1/wp[1]))
ellipse = rotate(ellipse, angle, origin=(0, 0))

intersection = rect.intersection(ellipse)

fig, ax = plt.subplots(figsize=(6, 5))

rect_patch = patches.Rectangle((x_min, y_min), x_max-x_min, y_max-y_min, edgecolor='black', facecolor='none', lw=1.5)
ax.add_patch(rect_patch)

ellipse_patch = patches.Ellipse((0, 0), math.sqrt(1/wp[0]) * 2, math.sqrt(1/wp[1]) * 2, angle=angle, edgecolor='black', facecolor='none', lw=1.5)
ax.add_patch(ellipse_patch)

# If there is an intersection, fill it with blue color
if not intersection.is_empty:
    # Shapely might return a Polygon or MultiPolygon
    if intersection.geom_type == 'Polygon':
        x, y = intersection.exterior.xy
        ax.fill(x, y, color='green', alpha=0.5, label="Safe Region")
    elif intersection.geom_type == 'MultiPolygon':
        for poly in intersection:
            x, y = poly.exterior.xy
            ax.fill(x, y, color='green', alpha=0.5, label="Safe Region")
ax.scatter(0, 0, color='green', s=50, marker='o', label="Equilibrium Point")
plt.legend(loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.2))
# Adjust plot limits and display the result
ax.set_xlim(-150, 150)
ax.set_ylim(-150, 150)
plt.tight_layout()
plt.subplots_adjust(bottom=0.2)
plt.show()
