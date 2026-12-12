---
paths:
  - "addons/*/core/**/*.py"
---

# Regra: Core (núcleo puro)

| | |
|---|---|
| **Onde** | `addons/wf_<etapa>/core/` |
| **Nome** | substantivo do domínio: `framing.py`, `images.py`, `contract.py` |
| **Teste** | `tests/wf_<etapa>/test_<modulo>.py`, sem cena. **Obrigatório** |

## Responsabilidade

A regra da etapa: cálculo, validação, decisão. Tudo que dá para expressar com números, strings, caminhos e dataclasses mora aqui. É a parte que mais muda e a que mais precisa de teste, por isso não pode depender do Blender.

## Padrão obrigatório

- Só biblioteca padrão. **Nunca** `bpy`, `bmesh`, `mathutils`, `gpu`.
- Entradas e saídas são valores: `int`, `float`, `str`, `Path`, tuplas, `Enum`, `@dataclass(frozen=True)`.
- Funções puras: mesmo argumento, mesmo resultado; sem I/O, sem relógio, sem aleatório (se precisar, receba por parâmetro).
- Validação na fronteira do núcleo, com `ValueError` e mensagem que mostra o valor recebido.
- `core/contract.py` existe em toda etapa e declara as chaves do contrato entre etapas (ver `etapas.md`).
- Vetores são `tuple[float, float, float]` com alias de tipo (`Vector3`); o service converte para `mathutils` se precisar.

## Exemplo canônico

`addons/wf_reference/core/framing.py`:

```python
def place(pixels: PixelSize, target_height: float, view: View) -> Placement:
    if target_height <= 0:
        raise ValueError(f"Target height must be positive, got {target_height}.")

    display_size = target_height * max(1.0, pixels.aspect)
    lift = 0.0 if view is View.TOP else target_height / 2
    return Placement(
        display_size=display_size,
        location=(0.0, 0.0, lift),
        rotation=_ROTATIONS[view],
    )
```

## Proibições

- Importar qualquer módulo do Blender ou de `services/`, `operators/`, `ui/`.
- Classe com estado mutável quando uma função resolve.
- Mensagem para o usuário final (isso é do operator).

## Checklist

- [ ] Zero import do Blender
- [ ] Cada função pública com teste do caminho feliz e de cada erro
- [ ] Dataclasses de valor congeladas
