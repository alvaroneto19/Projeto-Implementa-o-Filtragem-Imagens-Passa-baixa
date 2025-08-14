import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

def convolucao_manual(imagem, mascara):
    altura_imagem, largura_imagem = imagem.shape
    altura_mascara, largura_mascara = mascara.shape
    tamanho_borda = altura_mascara // 2
    imagem_com_borda = np.pad(imagem, tamanho_borda, mode='constant')
    imagem_resultado = np.zeros_like(imagem, dtype=np.float32)

    for linha in range(altura_imagem):
        for coluna in range(largura_imagem):
            regiao = imagem_com_borda[linha:linha+altura_mascara, coluna:coluna+largura_mascara]
            imagem_resultado[linha, coluna] = np.sum(regiao * mascara)

    return np.clip(imagem_resultado, 0, 255).astype(np.uint8)

def criar_mascara_gaussiano(tamanho, desvio_padrao):
    eixo = np.arange(-(tamanho // 2), tamanho // 2 + 1)
    xx, yy = np.meshgrid(eixo, eixo)
    mascara = np.exp(-(xx**2 + yy**2) / (2 * desvio_padrao**2))
    mascara /= mascara.sum()
    return mascara

def aplicar_e_salvar(imagem, mascara, titulo, pasta):
    os.makedirs(pasta, exist_ok=True)

    manual = convolucao_manual(imagem, mascara)
    cv2.imwrite(os.path.join(pasta, f"{titulo}_manual.jpg"), manual)

    opencv = cv2.filter2D(imagem, -1, mascara)
    cv2.imwrite(os.path.join(pasta, f"{titulo}_opencv.jpg"), opencv)

    plt.figure()
    plt.imshow(mascara, cmap='gray')
    plt.title(titulo)
    plt.colorbar()
    plt.savefig(os.path.join(pasta, f"{titulo}_mascara.jpg"))
    plt.close()

def filtro_gaussiano_3x3(imagem, pasta):
    mascara = criar_mascara_gaussiano(3, 1)
    aplicar_e_salvar(imagem, mascara, "Gaussiano_3x3", pasta)

def filtro_gaussiano_7x7(imagem, pasta):
    mascara = criar_mascara_gaussiano(7, 1)
    aplicar_e_salvar(imagem, mascara, "Gaussiano_7x7", pasta)

def filtro_gaussiano_7x7_sigma2(imagem, pasta):
    mascara = criar_mascara_gaussiano(7, 2)
    aplicar_e_salvar(imagem, mascara, "Gaussiano_7x7_sigma2", pasta)

def filtro_gaussiano_11x11(imagem, pasta):
    mascara = criar_mascara_gaussiano(11, 2)
    aplicar_e_salvar(imagem, mascara, "Gaussiano_11x11", pasta)


imagem_lenna = cv2.imread("./image/Lenna.png", cv2.IMREAD_GRAYSCALE)
imagem_estatua = cv2.imread("./image/estatua.png", cv2.IMREAD_GRAYSCALE)

filtro_gaussiano_3x3(imagem_lenna, "resultados/Lenna")
filtro_gaussiano_3x3(imagem_estatua, "resultados/Estatua")

filtro_gaussiano_7x7(imagem_lenna, "resultados/Lenna")
filtro_gaussiano_7x7(imagem_estatua, "resultados/Estatua")

filtro_gaussiano_7x7_sigma2(imagem_lenna, "resultados/Lenna")
filtro_gaussiano_7x7_sigma2(imagem_estatua, "resultados/Estatua")

filtro_gaussiano_11x11(imagem_lenna, "resultados/Lenna")
filtro_gaussiano_11x11(imagem_estatua, "resultados/Estatua")
