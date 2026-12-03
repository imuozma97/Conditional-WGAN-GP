import os
import numpy as np

from preprocess_data import Dataset
from config import batch_size, n_bar_128, num_cv, num_classes
from transforms import forward

output = "Results-128/datos_reales_final_c300.npz"
os.makedirs(os.path.dirname(output), exist_ok = True)

datos = Dataset(batch_size, buffer_size = 918)
n_part, red = datos.load_npart("Data3D-128.hdf5")
z_vals = datos.factor_escala(red)


trozos = []
for i in range(num_cv):
    sl = slice(num_classes * i, num_classes * (i + 1))
    delta = datos.delta(n_part[sl], n_bar_128).astype(np.float32)
    trozos.append(forward(delta + 1).numpy().astype(np.float32))
    print(f"Simulación {i + 1}/{num_cv}")

data = np.concatenate(trozos, axis = 0)
np.savez(output, data = data, labels = z_vals)
print("Guardado:", output, "| data:", data.shape, "| labels:", np.shape(z_vals))