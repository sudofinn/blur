from PIL import Image
import numpy as np
img = Image.open("pics/alexpoatanpereira.png").convert("L") #dark-white with L
arr = np.asarray(img, dtype=np.float64)
#mach aus dem Bild eine 2D-Matrix, in der jeder Eintrag ein Pixelwert ist
#float64 konvertiert die pixel von 0-255 zu Gleitkommazahlen (höhere Genauigkeit, perfekt für FFT-Berechnungen)
print(arr.shape, arr.dtype) #(900,1200) float64


#Der Kernel, zunächst ein einfacher Box-Filter zum einfachen Blurren
size = 15 #habe bei 5 angefangen , davon gehen die Kommentare hier aus
kernel = np.ones((size, size), dtype=np.float64) #erzeugt eine Matrix der Größe 5x5 voller Einsen
kernel /= kernel.sum() #elementweise Division, kernel.sum() = 5*5 = 25 , kernel/= heißt 1/25 = 0,04 für jedes Element
#dies wird nur getan fürs Normieren, sodass der Filter nicht die Gesamthelligkeit des Bildes ändert ( weil Summe = 25*0,04 =1)


# Jetzt müssen wir Bild und Kernel auf dieselbe Größe bringen ( padding), damit die FFT vom Bild und Kernel
#gleich lang sind und keien Räder sich überlappen

H, W = arr.shape
h, w = kernel.shape

out_shape = (H+h -1, W +w -1) # das ist die Größe für die lineare Faltung ( also keine Überlappung)

F = np.fft.fft2(arr, s=out_shape)
K = np.fft.fft2(kernel,s=out_shape)
#fft2 da ein Bild in 2D ist ( bzw. die Matrix aus Pixeln in die wir das Bild mit np.asarray() konvertiert haben)

print("FFT-Form Bild", F.shape)
print("FFT-Form Kernel", K.shape)
#beide sind (904,1204), d.h. wir haben das Bild und den Kernel auf die gleiche Größe gepadded
#dank fft.fft2 sind beide jetzt im Frequenzraum und wir können sie punktweise multiplizieren


# Wenn man im Ortsraum ( Bild) zwei Signale faltet ist es dasselbe als wenn man
# im Frequenzraum die Fouriertransformierten einfach punktweise miteinander multipliziert
# Faltung = Multiplikation in der Frequenzdomäne

G = F * K

# Jetzt wird die inverse Fourier-Transformation von G bestimmt
blurred_full = np.fft.ifft2(G).real
# .real , weil durch Rundungsfehler kleine komplexe (C) Anteile entstehen

print("Blurred image shape:", blurred_full.shape)
# (904,1204), das originale Bild ist (900,1200) da der Kernel Größe 5 hat und die Ausgabegröße 900+5-1 ist
# bzw 1200+5-1

y0 = (h-1) //2
x0 = (w-1) //2
blurred= blurred_full[y0:y0+H, x0:x0+W] #dies entfernt die zusätzlichen Pixel an den Rändern
print("Zugeschnittene Form:", blurred.shape) #(900,1200)

blurred_img = Image.fromarray(np.clip(blurred, 0, 255).astype(np.uint8))
#np.clip(0,255) schneidet alle Werte außerhalb des Bereichs (0,255) ab
#uint8 wandelt den Datentyp von float64 in 8-Bit-Ganzzahlen um
blurred_img.save("pics/blurredalexpoatanpereira.png")

