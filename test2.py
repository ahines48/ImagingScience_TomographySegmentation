import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

x = np.linspace(-1, 1, 128)
y = np.linspace(-1, 1, 128)
X, Y = np.meshgrid(x, y)
objects = np.zeros((500, 128, 128))
labels = np.zeros((500, 128, 128))
params = np.zeros((500, 3))
for j in range(500):
    rng = np.random.default_rng(seed=j)

    # 6(a)(i) Signal Generation
    centers = rng.uniform(low=-0.5, high=0.5, size=22) #Sample centers from -½ to ½ 
    csx = centers[0]
    csy = centers[1]
    sigma_s = rng.uniform(low=0, high=0.5)
        
    in_circle = np.hypot(csx,csy) + sigma_s <= 1
    while not in_circle:
        centers[:2] = rng.uniform(low=-0.5, high=0.5, size=2)
        csx = centers[0]
        csy = centers[1]
        sigma_s = rng.uniform(low=0, high=0.5)
        in_circle = np.hypot(csx,csy) + sigma_s <= 1
    a_sig = 3
    f_sig = a_sig * ((np.hypot(X, Y) <= 1) & (np.hypot(X - csx, Y - csy) <= sigma_s))


    # 6(a)(ii) Background
    N = 10
    sigma_n = sigma_s
    a_noise = 1
    bkgnd_centers = centers[2:]
    rect = ((np.abs(X) <= 0.5) & (np.abs(Y) <=0.5))
    total = np.zeros_like(X)
    for i in range(0, len(bkgnd_centers), 2):
        cxb = bkgnd_centers[i]
        cyb = bkgnd_centers[i+1]
        total += (a_noise/(2*np.pi*sigma_n**2)) * np.exp(-((X - cxb)**2 + (Y - cyb)**2)/(2*sigma_n**2))

    f_bckgnd = total * rect

    objects[j] = f_sig + f_bckgnd
    labels[j] = (f_sig > 0).astype(int) + 1
    params[j] = [csx, csy, sigma_s]

fig, axs = plt.subplots(2, 3, figsize=(15, 5))
axs = axs.ravel()
axs[0].imshow(objects[0], cmap='gray')
axs[0].set_title('Object 0')

axs[3].imshow(labels[0], cmap='gray')
axs[3].set_title('Label 0')

axs[1].imshow(objects[1], cmap='gray')
axs[1].set_title('Object 1')

axs[4].imshow(labels[1], cmap='gray')
axs[4].set_title('Label 1')

axs[2].imshow(objects[2], cmap='gray')
axs[2].set_title('Object 2')

axs[5].imshow(labels[2], cmap='gray')
axs[5].set_title('Label 2')
plt.show()

np.savez("population.npz", objects = objects, labels = labels)

# 6(b)(i)
D = 2
