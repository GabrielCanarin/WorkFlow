---
paths:
  - "addons/*/services/**/*.py"
  - "addons/*/core/**/*.py"
---

# Regra: Performance

O asset de entrada pode ter milhões de polígonos. Código limpo **e** rápido desde o início; otimização além disto só com medição.

## Padrão obrigatório

- Ler e gravar atributos em massa com `foreach_get`/`foreach_set` e buffers `numpy` (o `numpy` já vem no Blender), nunca laço Python sobre `mesh.vertices`.
- Edição topológica com `bmesh`: `bm = bmesh.new()`, `bm.from_mesh(mesh)`, operar, `bm.to_mesh(mesh)`, `bm.free()` num `try/finally`.
- Malha avaliada (com modificadores) via `obj.evaluated_get(depsgraph)` e `to_mesh()`, liberando com `to_mesh_clear()`.
- Busque datablock uma vez e reaproveite a variável; `bpy.data.objects["Nome"]` dentro de laço é busca linear.
- Operação longa (mais de ~1 s) mostra progresso com `context.window_manager.progress_begin/update/end` no operator.
- Depois de alterar a malha por dados, `mesh.update()` uma vez no fim, não a cada passo.
- Meça antes de otimizar: `time.perf_counter` num teste marcado ou `cProfile`; registre o ganho no PR.

## Exemplo canônico

```python
def vertex_positions(mesh: bpy.types.Mesh) -> numpy.ndarray:
    positions = numpy.empty(len(mesh.vertices) * 3, dtype=numpy.float32)
    mesh.vertices.foreach_get("co", positions)
    return positions.reshape(-1, 3)
```

## Proibições

- `bpy.ops` em laço (cada chamada redesenha e grava undo).
- `for vertex in mesh.vertices: vertex.co = ...` em malha de tamanho desconhecido.
- `bmesh` sem `free()`.
- Cache global de malha ou datablock "para ficar rápido".

## Checklist

- [ ] Nenhum laço Python por vértice/face em caminho que recebe malha do usuário
- [ ] `bmesh` e `to_mesh` liberados
- [ ] Teste com malha grande gerada (ex.: grid 500×500) quando a etapa processa geometria
