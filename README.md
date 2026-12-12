# WorkFlow.

Coleção de add-ons para o [Blender](https://www.blender.org/) que levam uma **imagem** até um **asset pronto para engine**, com **um plugin por etapa** do processo.

> Status: em fase inicial. A estrutura e os primeiros plugins ainda estão sendo definidos.

## Ideia

Cada etapa do pipeline é um add-on independente. Você pode instalar só os que precisar, ou todos para ter o fluxo completo:

1. **Imagem de entrada** → preparação da referência
2. **Geração / modelagem** → malha base a partir da imagem
3. **Limpeza e retopologia** → malha otimizada
4. **UV e texturas** → mapeamento e materiais
5. **Exportação** → asset pronto para a engine

*(As etapas acima são o plano inicial e podem mudar.)*

## Instalação

Quando os primeiros plugins estiverem prontos:

1. Baixe o `.zip` do add-on desejado.
2. No Blender, vá em **Edit → Preferences → Add-ons → Install...** e selecione o arquivo.
3. Ative o add-on na lista.

## Contribuindo

O projeto é aberto: qualquer pessoa pode fazer fork, modificar e enviar melhorias por pull request. Sugestões e bugs podem ser abertos em *Issues*.

## Licença

Este projeto é distribuído sob a **GNU General Public License v3.0 ou posterior (GPL-3.0-or-later)**. Veja o arquivo [LICENSE](LICENSE).

Em resumo: qualquer pessoa pode usar, copiar, estudar, modificar e redistribuir o código, inclusive em forks, desde que as versões distribuídas continuem abertas sob a mesma licença. A GPL foi escolhida porque add-ons do Blender usam a API `bpy`, que é GPL, e por isso precisam ser compatíveis com ela.
