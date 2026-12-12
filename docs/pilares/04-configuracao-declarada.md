# Pilar 4: Configuração declarada

## Problema

Número mágico no meio do código (altura padrão, tolerância de merge, resolução de textura) não aparece para o usuário, não é salvo no arquivo e muda de forma diferente em cada lugar.

## Regra

Tudo que o usuário pode querer ajustar é uma propriedade declarada num `PropertyGroup` da etapa (`Scene.wf_<etapa>`), com nome, descrição, padrão, limites e unidade. Opções fixas são `Enum` no `core/`, e a propriedade é gerada a partir dele.

## Como aplicar

- Valor novo de configuração: primeiro a propriedade em `properties.py`, depois o teste que a usa, depois o código.
- Ajuste só daquela execução (aparece no Redo) é propriedade do operator; configuração da etapa é da cena.
- Preferência por usuário (vale para todos os arquivos) vai em `AddonPreferences`, só quando existir.

## Exemplo no repositório

`addons/wf_reference/properties.py` declara `target_height` (unidade de comprimento), `opacity` (fator 0 a 1) e `view` (gerado do `View` de `core/framing.py`). O teste `test_import_image_applies_scene_settings` prova que o operator respeita os três.

## Erros comuns

- `default=2.0` repetido no operator e na propriedade.
- `EnumProperty` com strings que não batem com o `Enum` do núcleo.
- Propriedade sem `description`: vira tooltip vazio.
