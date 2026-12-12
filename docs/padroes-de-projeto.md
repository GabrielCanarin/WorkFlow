# Padrões de projeto

Os padrões abaixo são os que o próprio Blender já impõe ou que resolvem um problema real deste repositório. Padrão fora desta lista precisa de um problema concreto que ele resolva e, se mudar a estrutura, de um ADR.

| Padrão | Onde aparece | Problema que resolve |
|---|---|---|
| Command | `operators/` | Ação do usuário com undo, redo, atalho e busca. Cada operator é um comando com `poll` (pode executar?) e `execute` (executa). |
| Adapter | `services/` | Traduz datablock em valor para o `core/` e aplica o resultado de volta. O núcleo nunca vê o Blender. |
| Value Object | `core/` (`PixelSize`, `Placement`) | Dados imutáveis, validados na criação, comparáveis por valor. Testes ficam simples e sem efeito colateral. |
| Strategy | `core/` com `Enum` + tabela ou funções (`_ROTATIONS[view]`) | Variações do mesmo cálculo (vista frontal, lateral, topo; formato de exportação) sem `if` encadeado. |
| Registry | `classes` + `register_classes_factory` | Registro e desregistro simétricos de tudo que a etapa expõe. |
| Observer (do Blender) | `update=` em propriedades, `bpy.app.handlers`, `msgbus` | Reagir a mudanças. Use pouco: todo observer registrado precisa ser removido no `unregister`. |
| Pipeline / contrato por dados | `docs/pipeline.md`, `core/contract.py` | Etapas independentes que se encadeiam sem conhecer umas às outras. |

## Princípios que valem acima dos padrões

- **SOLID na medida**: uma responsabilidade por função e por arquivo; dependências entram por parâmetro.
- **YAGNI**: nada de classe base, factory ou interface antes do segundo uso concreto.
- **DRY sem exagero**: duplicar três linhas entre etapas é melhor do que acoplar etapas.
- **Composição antes de herança**: herde só das classes do Blender (`Operator`, `Panel`, `PropertyGroup`) e dos helpers do `bpy_extras`.
- **Retorno antecipado** em vez de `if` aninhado; erro esperado é exceção específica.

## O que não usar

| Evite | Por quê | Faça assim |
|---|---|---|
| Singleton ou módulo com estado | Undo, recarregar o arquivo e desabilitar a extensão deixam o estado inválido | Estado no `.blend` (propriedades) ou local à função |
| Classe base genérica "BaseOperator" | Esconde `bl_options` e `poll`, dificulta ler um operator sozinho | Operators explícitos e curtos; regra comum vai para service |
| Service que chama `bpy.ops` | Depende de contexto, área e modo; lento em laço | API de dados e `bmesh` |
| Repository/ORM sobre `bpy.data` | `bpy.data` já é o repositório | Funções de service com nomes do domínio |
