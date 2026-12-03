"""
Tiempo de entrenamiento y memoria usada. Se guarda en loss_data.json en cada época, así que si el
trabajo se corta (límite de tiempo, kill, error) el json tiene el tiempo y la memoria hasta la
última época completada. El tiempo se acumula entre reanudaciones desde checkpoint.
"""
import time
import resource
import signal
import atexit
import tensorflow as tf


def _sigterm(signum, frame):
    raise SystemExit(143)


class Monitor:

    def __init__(self, data = None, device = "GPU:0"):
        data = data or {}
        self.device = device if tf.config.list_physical_devices('GPU') else None
        self.tiempo_previo = data.get('tiempo_total_s', 0.0)            # acumulado de sesiones anteriores
        self.t_train = data.get('t_train_epoca_s', [])                  # solo el bucle de batches
        self.t_epoca = data.get('t_epoca_s', [])                        # época completa hasta antes del checkpoint (incluye guardar best/stable)
        self.gpu_pico = data.get('gpu_pico_MB', [])                     # pico de memoria GPU en cada época
        self.ram_pico = data.get('ram_pico_MB', [])                     # pico de RAM del proceso (acumulado)
        self.sesiones = data.get('sesiones', [])
        self.t0_sesion = time.time()

        # SIGTERM (scancel, límite de tiempo de Slurm) -> SystemExit, para que se ejecute atexit
        signal.signal(signal.SIGTERM, _sigterm)
        atexit.register(self.resumen)          # se imprime al acabar, con error, Ctrl+C o SIGTERM (no con kill -9)


    def inicio_sesion(self, start_epoch):
        self.sesiones.append({'inicio': time.strftime("%Y-%m-%d %H:%M:%S"), 'epoca_inicio': int(start_epoch)})


    def inicio_epoca(self):
        if self.device is not None:
            try:
                tf.config.experimental.reset_memory_stats(self.device)
            except Exception:
                pass
        self.t0 = time.perf_counter()


    def fin_batches(self, tensor):
        float(tensor)                                   # sincroniza la GPU antes de parar el reloj
        self.t_train.append(time.perf_counter() - self.t0)


    def fin_epoca(self):
        self.t_epoca.append(time.perf_counter() - self.t0)

        pico = float('nan')
        if self.device is not None:
            try:
                pico = tf.config.experimental.get_memory_info(self.device)['peak'] / 2**20
            except Exception:
                pass
        self.gpu_pico.append(pico)
        self.ram_pico.append(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**10)   # Linux: KB -> MB

        print(f"  t_batches = {self.t_train[-1]:.1f} s, t_epoca = {self.t_epoca[-1]:.1f} s, "
              f"GPU pico = {pico:.0f} MB, RAM pico = {self.ram_pico[-1]:.0f} MB, "
              f"total = {self.tiempo_total() / 3600:.2f} h")


    def tiempo_total(self):
        return self.tiempo_previo + (time.time() - self.t0_sesion)


    def a_dict(self, ultima_epoca):
        if self.sesiones:
            self.sesiones[-1]['fin'] = time.strftime("%Y-%m-%d %H:%M:%S")
            self.sesiones[-1]['epoca_fin'] = int(ultima_epoca)
        return {'tiempo_total_s': self.tiempo_total(), 't_train_epoca_s': self.t_train, 't_epoca_s': self.t_epoca,
                'gpu_pico_MB': self.gpu_pico, 'ram_pico_MB': self.ram_pico, 'sesiones': self.sesiones}


    def resumen(self):
        n = len(self.t_train)
        if n == 0:
            return
        validos = [g for g in self.gpu_pico if g == g]
        print("\n===== Resumen del entrenamiento =====")
        print(f"Épocas registradas: {n}  |  sesiones: {len(self.sesiones)}")
        print(f"Tiempo total: {self.tiempo_total() / 3600:.2f} h")
        print(f"Tiempo medio por época (solo batches, sin la 1ª): {sum(self.t_train[1:]) / max(n - 1, 1):.1f} s")
        print(f"Pico de memoria GPU: {max(validos):.0f} MB" if validos else "Pico de memoria GPU: no disponible")
        print(f"Pico de RAM: {max(self.ram_pico):.0f} MB")