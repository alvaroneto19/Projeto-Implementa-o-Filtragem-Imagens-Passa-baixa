import numpy as np
import matplotlib.pyplot as plt

# Imagem 5x5 exemplo
imagem = np.array([
    [10, 10, 10, 10, 10],
    [10, 50, 50, 50, 10],
    [10, 50,100, 50, 10],
    [10, 50, 50, 50, 10],
    [10, 10, 10, 10, 10]
], dtype=np.float32)

# Kernel média 3x3
kernel = np.ones((3,3)) / 9

def conv_manual(im, k):
    hi, wi = im.shape
    hk, wk = k.shape
    pad_h = hk // 2
    pad_w = wk // 2
    
    # Faz o padding com zeros na borda
    im_pad = np.pad(im, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant', constant_values=0)
    
    # Imagem resultado
    result = np.zeros_like(im)
    
    # Percorre a imagem
    for y in range(hi):
        for x in range(wi):
            regiao = im_pad[y:y+hk, x:x+wk]
            result[y, x] = np.sum(regiao * k)
    return result

# Aplica a convolução manual
imagem_borrada = conv_manual(imagem, kernel)

# Mostra os resultados
plt.subplot(1,2,1)
plt.title("Imagem Original")
plt.imshow(imagem, cmap='gray', vmin=0, vmax=120)
plt.colorbar()

plt.subplot(1,2,2)
plt.title("Imagem após convolução (média 3x3)")
plt.imshow(imagem_borrada, cmap='gray', vmin=0, vmax=120)
plt.colorbar()

plt.show()
