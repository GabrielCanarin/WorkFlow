# Pilar 2: Núcleo puro, borda fina

## Problema

Lógica escrita direto no `execute` de um operator só pode ser testada abrindo o Blender, depende do contexto e mistura decisão com efeito. Fica difícil saber o que a etapa decide e o que ela apenas aplica.

## Regra

A regra vive em `core/`, em Python puro e sem nenhum import do Blender. O resto é borda: `services/` aplica a regra nos datablocks, `operators/` liga o usuário ao fluxo e `ui/` só desenha.

## Como aplicar

- Pergunte: "dá para calcular isto só com números, textos e caminhos?" Se sim, é `core/`.
- Entrada e saída do núcleo são valores (`dataclass(frozen=True)`, `Enum`, tuplas).
- O service converte datablock em valor (`pixel_size(image)`) e aplica o valor de volta (`create_reference(..., placement, ...)`).
- O operator não calcula: ele lê, chama, seleciona e reporta.

## Exemplo no repositório

`addons/wf_reference/core/framing.py` decide tamanho, posição e rotação; `addons/wf_reference/services/reference.py` só copia esses valores para o empty.

## Erros comuns

- `import mathutils` no `core/` "só para usar Vector".
- Cálculo de aspecto dentro do operator.
- `core/` lendo arquivo do disco.
