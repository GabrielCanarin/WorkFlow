---
paths:
  - "**/*.py"
---

# Regra: Python (geral)

Vale para todo `.py`. As regras de camada complementam esta.

## Padrão obrigatório

- **Python 3.13** (o que o Blender 5.2 embarca). Use o que a versão oferece: `match`, `dataclass(frozen=True)`, `enum`, `pathlib`, `X | None`, generics nativos (`list[str]`).
- Formatação e lint são do **ruff** (`pyproject.toml`). Não discuta estilo que o ruff resolve; rode `uv run ruff format .`.
- Nomenclatura PEP 8: `snake_case` para funções, variáveis e módulos; `PascalCase` para classes; `UPPER_SNAKE` para constantes. Exceção: classes registradas no Blender seguem `WF_<ETAPA>_<TIPO>_<nome>` (ver `operators.md`, `ui.md`, `properties.md`).
- Nomes inteiros, sem abreviação: `reference`, não `ref`; `collection`, não `col`; `context`, não `ctx`. Exceção aceita: `obj` em loop curto sobre objetos.
- Type hints em toda assinatura de `core/`, `services/` e `scripts/`. Em operators e painéis, tipar `context: bpy.types.Context` e o retorno.
- Funções pequenas, uma responsabilidade, retorno antecipado em vez de `if` aninhado.
- Erro esperado vira exceção específica (`ValueError`, exceção própria do domínio) com mensagem que diz o valor recebido. Nunca `except Exception:` silencioso.
- Imports: biblioteca padrão → terceiros (`bpy`, `bmesh`, `mathutils`, `numpy`) → relativos do add-on. Dentro de `addons/` **sempre relativos** (`from ..core.framing import place`).
- Valores imutáveis de domínio são `@dataclass(frozen=True)`; conjuntos fixos de opções são `Enum`.

## Comentários

- No máximo um cabeçalho de 1 a 3 linhas no topo do arquivo (tabela em `.claude/rules/README.md`).
- Comentário de **porquê** só quando o motivo não é dedutível. Bug do Blender: link do relatório.
- Proibido: comentário linha a linha, docstring que repete o nome, `# TODO` sem issue, código comentado.

## Exemplo canônico

```python
@dataclass(frozen=True)
class PixelSize:
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Image size must be positive, got {self.width}x{self.height}.")

    @property
    def aspect(self) -> float:
        return self.width / self.height
```

## Proibições

- Estado global mutável (lista, dict ou objeto de módulo que muda em runtime).
- `import *`, import absoluto do próprio pacote (`from wf_reference.core ...` dentro de `addons/`).
- `print` como interface com o usuário.
- `os.path` onde `pathlib` resolve.
- Dependência fora da biblioteca padrão e do Blender sem ADR.

## Checklist

- [ ] `ruff check` e `ruff format --check` limpos
- [ ] Tipos nas assinaturas exigidas
- [ ] Nenhum comentário além de cabeçalho e porquê
