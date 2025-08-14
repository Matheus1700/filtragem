import cv2
import os
from filtros import gaussian_filter, conv
import matplotlib.pyplot as plt

def carregar_imagem(caminho):
    img = cv2.imread(caminho)
    if img is None:
        print(f"Erro ao carregar imagem: {caminho}")
        exit()

    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img_gray

def salvar_imagem(caminho_pasta, nome_arquivo, imagem):
    if not os.path.exists(caminho_pasta):
        os.makedirs(caminho_pasta)
    caminho_completo = os.path.join(caminho_pasta, nome_arquivo)
    cv2.imwrite(caminho_completo, imagem.astype('uint8'))

def plot_filter(filtro, tamanho_filtro, sigma):
    plt.imshow(filtro, cmap='gray')
    plt.title(f'Filtro Gaussiano {tamanho_filtro}x{tamanho_filtro} (σ={sigma})')
    plt.colorbar()
    plt.show()



def main():
    image1 = carregar_imagem('img/lena_noisy.png')
    image2 = carregar_imagem('img/sta2noi2.png')

    filtro_3x3 = gaussian_filter(3, 1.0)
    filtro_7x7 = gaussian_filter(7, 1.0)
    filtro_7x7_2 = gaussian_filter(7, 2.0)
    filtro_11x11 = gaussian_filter(11, 1.0)

    plot_filter(filtro_3x3, 3, 1.0)
    plot_filter(filtro_7x7, 7, 1.0)
    plot_filter(filtro_7x7_2, 7, 2.0)
    plot_filter(filtro_11x11, 11, 1.0)

    resultados = {
        'Lena filtrada (3x3)': conv(image1, filtro_3x3),
        'Lena filtrada (7x7)': conv(image1, filtro_7x7),
        'Lena filtrada (7x7, σ=2.0)': conv(image1, filtro_7x7_2),
        'Lena filtrada (11x11)': conv(image1, filtro_11x11),

        'Sta2noi2 filtrada (3x3)': conv(image2, filtro_3x3),
        'Sta2noi2 filtrada (7x7)': conv(image2, filtro_7x7),
        'Sta2noi2 filtrada (7x7, σ=2.0)': conv(image2, filtro_7x7_2),
        'Sta2noi2 filtrada (11x11)': conv(image2, filtro_11x11),
    }

    lena_opencv_3x3 = cv2.GaussianBlur(image1, (3, 3), 1.0)
    lena_opencv_7x7 = cv2.GaussianBlur(image1, (7, 7), 1.0)
    lena_opencv_7x7_2 = cv2.GaussianBlur(image1, (7, 7), 2.0)
    lena_opencv_11x11 = cv2.GaussianBlur(image1, (11, 11), 1.0)

    sta2noi2_opencv_3x3 = cv2.GaussianBlur(image2, (3, 3), 1.0)
    sta2noi2_opencv_7x7 = cv2.GaussianBlur(image2, (7, 7), 1.0)
    sta2noi2_opencv_7x7_2 = cv2.GaussianBlur(image2, (7, 7), 2.0)
    sta2noi2_opencv_11x11 = cv2.GaussianBlur(image2, (11, 11), 1.0)

    resultados.update({
        'Lena OpenCV (3x3)': lena_opencv_3x3,
        'Lena OpenCV (7x7)': lena_opencv_7x7,
        'Lena OpenCV (7x7, σ=2.0)': lena_opencv_7x7_2,
        'Lena OpenCV (11x11)': lena_opencv_11x11,

        'Sta2noi2 OpenCV (3x3)': sta2noi2_opencv_3x3,
        'Sta2noi2 OpenCV (7x7)': sta2noi2_opencv_7x7,
        'Sta2noi2 OpenCV (7x7, σ=2.0)': sta2noi2_opencv_7x7_2,
        'Sta2noi2 OpenCV (11x11)': sta2noi2_opencv_11x11,
    })


    pasta_saida = 'saida'
    salvar_imagem(pasta_saida, 'lena_filtrada_3x3.png', resultados['Lena filtrada (3x3)'])
    salvar_imagem(pasta_saida, 'lena_filtrada_7x7.png', resultados['Lena filtrada (7x7)'])
    salvar_imagem(pasta_saida, 'lena_filtrada_7x7_sigma2.png', resultados['Lena filtrada (7x7, σ=2.0)'])
    salvar_imagem(pasta_saida, 'lena_filtrada_11x11.png', resultados['Lena filtrada (11x11)'])
    salvar_imagem(pasta_saida, 'sta2noi2_filtrada_3x3.png', resultados['Sta2noi2 filtrada (3x3)'])
    salvar_imagem(pasta_saida, 'sta2noi2_filtrada_7x7.png', resultados['Sta2noi2 filtrada (7x7)'])
    salvar_imagem(pasta_saida, 'sta2noi2_filtrada_7x7_sigma2.png', resultados['Sta2noi2 filtrada (7x7, σ=2.0)'])
    salvar_imagem(pasta_saida, 'sta2noi2_filtrada_11x11.png', resultados['Sta2noi2 filtrada (11x11)'])
    salvar_imagem(pasta_saida, 'lena_opencv_3x3.png', resultados['Lena OpenCV (3x3)'])
    salvar_imagem(pasta_saida, 'lena_opencv_7x7.png', resultados['Lena OpenCV (7x7)'])
    salvar_imagem(pasta_saida, 'lena_opencv_7x7_sigma2.png', resultados['Lena OpenCV (7x7, σ=2.0)'])
    salvar_imagem(pasta_saida, 'lena_opencv_11x11.png', resultados['Lena OpenCV (11x11)'])
    salvar_imagem(pasta_saida, 'sta2noi2_opencv_3x3.png', resultados['Sta2noi2 OpenCV (3x3)'])
    salvar_imagem(pasta_saida, 'sta2noi2_opencv_7x7.png', resultados['Sta2noi2 OpenCV (7x7)'])
    salvar_imagem(pasta_saida, 'sta2noi2_opencv_7x7_sigma2.png', resultados['Sta2noi2 OpenCV (7x7, σ=2.0)'])
    salvar_imagem(pasta_saida, 'sta2noi2_opencv_11x11.png', resultados['Sta2noi2 OpenCV (11x11)'])

if __name__ == '__main__':
    main()
