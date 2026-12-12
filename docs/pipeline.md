# Pipeline e contrato entre etapas

O objetivo da coleção é levar uma **imagem** até um **asset pronto para engine**. Cada etapa é uma extensão independente; o usuário instala só as que precisa.

## Etapas

| # | Extensão | Recebe | Entrega | Status |
|---|---|---|---|---|
| 1 | `wf_reference` | Arquivo de imagem | Empty de imagem dimensionado, na coleção `WF Reference` | Implementada |
| 2 | Geração / modelagem | Referência da etapa 1 | Malha base | Plano |
| 3 | Limpeza e retopologia | Malha base | Malha otimizada | Plano |
| 4 | UV e texturas | Malha otimizada | Malha com UV e materiais | Plano |
| 5 | Exportação | Malha final | Arquivo para a engine | Plano (engine a definir) |

Nomes, ordem e entregas das etapas 2 a 5 são o plano inicial e podem mudar. Ao implementar uma etapa, atualize esta tabela com o id `wf_<etapa>` e o status.

## Contrato

As etapas não importam umas às outras. Elas se encontram dentro do `.blend` por estas regras:

| Regra | Valor | Onde está no código |
|---|---|---|
| Marca de etapa em todo objeto produzido | `obj["wf_stage"] = "<etapa>"` | `core/contract.py` → `STAGE_KEY`, `STAGE` |
| Imagem de origem, quando existe | `obj["wf_source_image"] = <caminho>` | `core/contract.py` → `SOURCE_IMAGE_KEY` |
| Coleção de saída | `WF <Etapa>` (ex.: `WF Reference`) | `core/contract.py` → `COLLECTION_NAME` |

Como uma etapa encontra a entrada:

1. Procura objetos com `wf_stage` igual ao da etapa anterior.
2. Se o usuário tem objetos selecionados, usa a seleção filtrada pela marca; senão, todos os marcados.
3. Nunca depende do nome do objeto, que o usuário pode renomear.

Uma etapa **pode** aceitar objetos sem marca (modelo feito à mão, por exemplo), desde que trate isso como entrada válida e teste o caso.

## Mudando o contrato

Chave nova ou valor diferente quebra quem já usa o arquivo. Exige:

1. ADR em `docs/decisions/`.
2. Atualização desta página e de `tests/test_contract.py`.
3. Major no `version` de todas as etapas afetadas.
