<div align="center">

# WorkFlow Create 3D

**Transforme uma imagem em modelos 3D com textura, dentro do Blender, no seu próprio PC.**

Sem conta. Sem créditos. Sem enviar nada para a nuvem. Gratuito e de código aberto.

[![Baixar](https://img.shields.io/badge/Baixar-vers%C3%A3o%20mais%20recente-e87d0d?style=for-the-badge&logo=blender&logoColor=white)](https://github.com/GabrielCanarin/WorkFlow./releases/latest)
[![Blender 5.2 ou mais novo](https://img.shields.io/badge/Blender-5.2%2B-265787?style=for-the-badge)](https://www.blender.org/download/)
[![NVIDIA com 8 GB ou mais](https://img.shields.io/badge/NVIDIA-8%20GB%2B-5a8f00?style=for-the-badge)](#roda-no-meu-pc)
[![Licença GPL-3.0](https://img.shields.io/badge/licen%C3%A7a-GPL--3.0-555?style=for-the-badge)](LICENSE)

[English](README.md) | **Português**

![A imagem de um personagem à esquerda e o mesmo personagem como modelo 3D com textura, girando, à direita](docs/images/hero.gif)

</div>

O WorkFlow Create 3D é uma extensão do Blender. Você entrega uma imagem e recebe na cena uma malha com UVs e texturas PBR. Os modelos de IA rodam na sua placa de vídeo, então as suas imagens nunca saem do computador e você gera quantas vezes quiser.

Se é este tipo de ferramenta que você quer ver existir, **deixe uma estrela**. É assim que outros artistas de Blender encontram o projeto.

## Veja funcionando

Solte uma imagem no canvas e aperte Generate. Esta é uma gravação real, acelerada.

![O canvas do Create 3D no Blender: um cartão de imagem, um de 3D e um de textura rodam em sequência enquanto o modelo aparece na vista 3D](docs/images/canvas.gif)

## Separe um personagem em peças

A imagem de um personagem vestido pode virar malhas separadas: capacete, armadura, espada, escudo. A IA lista as peças que enxerga, desenha cada uma sozinha e completa, depois modela e pinta uma por uma. Você escolhe quais peças quer.

![A imagem de um cavaleiro e os modelos 3D separados feitos a partir dela](docs/images/parts.jpg)

O fluxo não é ajustado para um tipo de imagem. Personagens, criaturas, objetos, veículos e animais passam pelas mesmas etapas.

## O que você ganha

- **Um canvas feito de cartões.** Image, Parts, Part, Views, 3D e Texture. Ligue os fios, aperte Play e veja os resultados aparecerem na cena.
- **Geometria nítida.** O Pixal3D constrói a forma e o Hi3D esculpe o detalhe fino da sua imagem, com até 1.000.000 de faces, pronta para esculpir ou usar em bake.
- **Texturas PBR de verdade.** Cor, metal, rugosidade e oclusão de ambiente em 1K, 2K ou 4K, já ligadas em um material do Blender e salvas em PNG.
- **Até 8 variações por peça.** Fique com a que gostou e refaça só a que não gostou.
- **Vistas extras.** Deixe a IA desenhar as costas e os lados, ou adicione as suas imagens, para o modelo não precisar adivinhar.
- **O controle é seu.** Play, próximo passo, pausar e parar. O Blender continua livre enquanto a engine trabalha.
- **Engine em um clique.** A extensão instala a própria engine de IA. Você não precisa de Python, de terminal nem de saber usar o ComfyUI. Já tem modelos do ComfyUI? Ela encontra e reaproveita.

![Modelos com textura feitos com a extensão, cada um ao lado da imagem de origem](docs/images/gallery.jpg)

## Roda no meu PC?

| | Mínimo | Recomendado |
|---|---|---|
| Placa de vídeo | NVIDIA com **8 GB** de VRAM | NVIDIA com **12 GB** ou mais |
| Memória (RAM) | **16 GB** | **32 GB** |
| Espaço livre em disco | **90 GB** | **100 GB**, em SSD |
| Driver da NVIDIA | 580 ou mais novo | O mais recente |
| Sistema | Windows 10 ou 11, 64 bits | Windows 11 |
| Blender | 5.2 LTS | 5.2 LTS ou mais novo |

O painel confere tudo isso sozinho antes de baixar qualquer coisa.

**Por que tanto disco?** Porque os modelos de IA ficam na sua máquina, e não em um servidor.

| O quê | Tamanho |
|---|---|
| Modelos de IA | 77 GB (73 GB em placas de 8 GB) |
| Engine: Python, PyTorch e ComfyUI | 5 GB |
| **Total depois de instalar** | **cerca de 82 GB** |

É um download só, uma vez. Ele continua de onde parou se você fechar o Blender ou perder a conexão, e pula os modelos do ComfyUI que você já tem. Conte com umas duas horas em uma internet de 100 Mbps. Um botão nas preferências remove tudo.

Placas AMD e Intel e o macOS ainda não são suportados. O Linux não foi testado.

A extensão foi desenvolvida e medida em uma RTX 5070 de 12 GB com 32 GB de RAM. O mínimo de 8 GB é uma estimativa que ainda precisa de quem teste. Se a sua placa tem 8 GB, [conte como foi](https://github.com/GabrielCanarin/WorkFlow./issues).

## Quanto tempo leva?

Medido na RTX 5070 de 12 GB:

| Etapa | Tempo |
|---|---|
| Malha de rascunho | cerca de 25 segundos |
| Malha com detalhe refinado | 3 a 4 minutos |
| Textura 2K, todos os mapas | cerca de 1 minuto |
| Uma peça separada, desenhada e conferida | 1 a 2 minutos |

A primeira geração do dia demora mais, porque os modelos precisam carregar.

## Instalação

1. **[Baixe a versão mais recente](https://github.com/GabrielCanarin/WorkFlow./releases/latest)** (`wf_create-<versão>.zip`) e arraste o zip para a janela do Blender.
2. Em Edit → Preferences → System → Network, ligue **Allow Online Access**.
3. Na vista 3D aperte `N`, abra a aba **WorkFlow** e clique em **Install AI engine**.
4. Quando o painel mostrar Ready, clique em **Create 3D**.

## O seu primeiro modelo

1. Carregue uma imagem no cartão Image, ou copie uma de qualquer lugar e aperte `Ctrl+V` em cima do canvas.
2. Clique em **Generate** no cartão 3D. A malha entra na cena com a altura que você digitou.
3. Clique em **Generate** no cartão Texture.

Para separar a imagem em peças, aperte **Play** no topo do canvas e deixe rodar.

Imagem boa faz modelo bom: um assunto só, inteiro no quadro, com luz uniforme e fundo liso. Para personagens, a pose em T ou em A funciona melhor.

## Bom saber

- As malhas são de alta densidade. Retopologia e rig, por enquanto, são com você.
- Coisas finas como correntes, fios de cabelo soltos e renda são as mais difíceis. Tente outra variação ou gere de novo.
- Vidro sai como superfície sólida.
- A IA inventa o que a imagem não mostra. Use o cartão Views quando as costas importam.

## Posso usar em trabalho pago?

A extensão é software livre (GPL-3.0). Os modelos de IA são dos seus autores, e cada um tem a própria licença:

| Etapa | Modelos | Licença |
|---|---|---|
| Parts e Views | SAM 3.1, Qwen3-VL, Qwen-Image-Edit, BiRefNet | SAM License, Apache-2.0, MIT |
| 3D | Pixal3D, Hi3D, DINOv3, MoGe-2 | MIT, Hi3D Open License 1.0 |
| Texture | FLUX.2 Klein 9B, UltraTex | FLUX Non-Commercial License |

A etapa Texture é a que pede atenção: o modelo dela não pode ser rodado para fins comerciais sem uma [licença da Black Forest Labs](https://bfl.ai/licensing). O Hi3D permite uso comercial e tem condições a mais para empresas grandes. Leia as licenças antes de vender qualquer coisa. Este é um resumo, não uma orientação jurídica.

## Perguntas

**Ele envia as minhas imagens para algum lugar?** Não. A engine roda na sua máquina e só atende o seu próprio computador (`127.0.0.1`). Ela usa a internet para baixar a engine e os modelos, e só.

**Ele mexe no meu ComfyUI?** Não. Ele tem a própria pasta. Lê os modelos que você já tem e nunca altera nem apaga nenhum.

**Posso deixar os modelos em outro disco?** Ainda não. A engine vai para `%LOCALAPPDATA%\WorkFlow\Engine`. Modelos que você já guarda em outro lugar podem ser adicionados nas preferências da extensão.

**Como desinstalo?** Clique em **Remove Engine** nas preferências da extensão e depois remova a extensão.

## Ajude a crescer

- **Dê uma estrela no repositório.** Leva um segundo e ajuda muito.
- **Mostre o que você fez** ou conte o que quebrou nas [issues](https://github.com/GabrielCanarin/WorkFlow./issues).
- **Teste na sua placa de vídeo** e conte o modelo, a VRAM e os tempos.
- **Mande código.** Comece por [getting started](docs/guides/getting-started.md) e pela [arquitetura](docs/architecture.md). Os testes rodam sem Blender e sem placa de vídeo:

```bash
uv sync
uv run pytest
```

## Feito com

[Blender](https://www.blender.org/), [ComfyUI](https://github.com/comfyanonymous/ComfyUI), [Pixal3D](https://github.com/TencentARC/Pixal3D), Hi3D, UltraTex, [Qwen](https://github.com/QwenLM), [SAM 3](https://github.com/facebookresearch/sam3), [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) e [FLUX.2](https://github.com/black-forest-labs/flux2). Obrigado a todos que publicam o próprio trabalho.

## Licença

O código está sob a [GPL-3.0-or-later](LICENSE). Os modelos de IA seguem com as próprias licenças.
