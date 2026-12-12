---
paths:
  - "addons/*/services/**/*.py"
---

# Regra: Services (API de dados do Blender)

| | |
|---|---|
| **Onde** | `addons/wf_<etapa>/services/` |
| **Nome** | o assunto que manipula: `reference.py`, `mesh_cleanup.py` |
| **Teste** | `tests/wf_<etapa>/test_<caso>.py` com `pytest.mark.blender`, via operator ou chamando o service. **Obrigatório** |
| **Cabeçalho** | obrigatório |

## Responsabilidade

Fazer o trabalho no arquivo `.blend`: criar, ler e alterar datablocks. É o **adapter** entre o núcleo e o Blender: converte datablock em valor para o `core/`, e aplica o resultado do `core/` de volta nos datablocks.

## Padrão obrigatório

- Recebe **tudo por parâmetro**: `scene`, `collection`, `obj`, `mesh`, `image`. Nunca busca em `bpy.context`.
- Usa a API de dados: `bpy.data.*.new/load/remove`, propriedades do datablock, `bmesh`, `foreach_get/foreach_set`.
- **Nunca `bpy.ops`**: depende de contexto, de modo e de área, é lento em loop e quebra em background. Se só existir como operador, isole numa função `_with_override` com comentário de porquê e teste.
- Funções curtas com verbo: `load_image`, `ensure_collection`, `create_reference`.
- `ensure_*` é idempotente: reaproveita o que existe, cria só o que falta.
- Devolve o datablock criado ou alterado, para o operator selecionar e reportar.
- Erro do Blender (`RuntimeError` ao carregar arquivo, por exemplo) sobe para o operator; o service não engole nem reporta.
- Marca o que produziu com as chaves de `core/contract.py`.

## Exemplo canônico

`addons/wf_reference/services/reference.py`:

```python
def ensure_collection(scene: bpy.types.Scene, name: str) -> bpy.types.Collection:
    collection = bpy.data.collections.get(name)
    if collection is None:
        collection = bpy.data.collections.new(name)
    if collection.name not in scene.collection.children:
        scene.collection.children.link(collection)
    return collection
```

## Proibições

- `bpy.context`, `bpy.ops`, `self.report`, `print`.
- Importar `operators/` ou `ui/`.
- Regra de negócio que daria para testar sem Blender (mova para `core/`).
- Guardar datablock em variável de módulo.
- Apagar ou renomear datablock que a etapa não criou.

## Checklist

- [ ] Cabeçalho dizendo o que o service faz
- [ ] Nenhum `bpy.context` nem `bpy.ops`
- [ ] Idempotente onde o nome promete (`ensure_*`)
- [ ] Saída marcada com o contrato da etapa
- [ ] Malha grande: ver `performance.md`
