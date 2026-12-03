import os
from PIL import Image

TARGET_SIZE = (720, 520)   # tamaño de cada panel (ancho, alto)
OUT_FOLDER = "gifs"


def cargar_fotogramas(image_folder, size=TARGET_SIZE):
    files = sorted(f for f in os.listdir(image_folder)
                   if f.lower().endswith((".png", ".jpg", ".jpeg")))
    imgs = [Image.open(os.path.join(image_folder, f)).convert("RGB") for f in files]
    fondo = imgs[0].getpixel((0, 0))   # color de fondo: esquina de la primera imagen

    W = max(im.width for im in imgs)
    H = max(im.height for im in imgs)
    tw, th = size
    scale = min(tw / W, th / H)
    new_size = (round(W * scale), round(H * scale))

    frames = []
    for im in imgs:
        big = Image.new("RGB", (W, H), fondo)
        big.paste(im, ((W - im.width) // 2, (H - im.height) // 2))
        big = big.resize(new_size, Image.LANCZOS)
        panel = Image.new("RGB", size, fondo)
        panel.paste(big, ((tw - new_size[0]) // 2, (th - new_size[1]) // 2))
        frames.append(panel)
    return frames


def gif(image_folder, output_name, duration=250, size=TARGET_SIZE):
    guardar(cargar_fotogramas(image_folder, size), output_name, duration)


def guardar(frames, output_name, duration):
    os.makedirs(OUT_FOLDER, exist_ok=True)
    out_path = os.path.join(OUT_FOLDER, output_name)
    frames[0].save(out_path, save_all=True, append_images=frames[1:],
                   duration=duration, loop=0, optimize=True)
    print(f"OK  {out_path}  ({len(frames)} fotogramas, "
          f"{os.path.getsize(out_path) / 1e6:.1f} MB)")



def gif_juntos(psd_folder, histo_folder, output_name, duration=250):
    psd = cargar_fotogramas(psd_folder)
    histo = cargar_fotogramas(histo_folder)
    if len(psd) != len(histo):
        raise ValueError(f"{len(psd)} imágenes de PSD y {len(histo)} de histograma")

    tw, th = TARGET_SIZE
    frames = []
    for fp, fh in zip(psd, histo):
        c = Image.new("RGB", (2 * tw, th), (255, 255, 255))
        c.paste(fp, (0, 0))
        c.paste(fh, (tw, 0))
        frames.append(c)
    guardar(frames, output_name, duration)


if __name__ == "__main__":
    #gif_juntos("Results-64/baseline-images/psd_github_00683",
     #          "Results-64/baseline-images/histo_github_00683",
      #         "gif_psd_histo_683.gif")
    #gif_juntos("Results-64/psd_dyn-images/psd_github_00663",
     #          "Results-64/psd_dyn-images/histo_github_00663",
      #         "gif_psd_histo_663.gif")
    #gif_juntos("Results-128/baseline-images/psd_github_00439",
     #          "Results-128/baseline-images/histo_github_00439",
      #         "gif_psd_histo_439.gif")
    #gif_juntos("Results-128/psd_dyn-images/psd_github_00422",
       #        "Results-128/psd_dyn-images/histo_github_00422",
        #       "gif_psd_histo_422.gif")
    # Modelo con interpolación (epoch 620): pon aquí tus carpetas y descomenta
    # gif_juntos("RUTA/psd", "RUTA/histo", "gif_psd_histo_620.gif")
    gif("figuras_github/Cubo_683_titulo", "gif_cubo_683.gif", size=(600, 600))
    gif("figuras_github/Cubo_663_titulo", "gif_cubo_663.gif", size=(600, 600))


